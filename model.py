"""MERT 主干、预训练头和音乐情感下游模型。

输入始终是单声道原始波形，形状为 (B, 1, N)。主干采用标准 MERT/HuBERT 结构：

1. 多层 Conv1D 把波形压缩成约 50 Hz 的特征序列；
2. Linear 把卷积特征投影到 Transformer 隐藏维度；
3. 用可学习的 mask embedding 替换被选中的连续时间片段；
4. 卷积相对位置编码后进入 Pre-LN Transformer；
5. 预训练时分别预测 RVQ 离散 token 与连续 CQT 频谱。

下游情感回归只使用主干和一个小型时间池化 + MLP 头。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Mapping, Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


@dataclass(frozen=True)
class MERTConfig:
    """默认配置约 95M 参数，与论文的 base-size MERT 对齐。

    本项目使用 16 kHz 音频。为了控制单卡训练成本，预训练片段固定为 5 秒，
    因此主干输入约 250 个 token（16,000 * 5 / 320）。
    """

    sample_rate: int = 16_000
    hidden_size: int = 768
    num_hidden_layers: int = 12
    num_attention_heads: int = 12
    intermediate_size: int = 3_072
    hidden_dropout: float = 0.1
    attention_dropout: float = 0.1
    attention_scale: float = 0.1
    conv_dim: int = 512
    conv_kernel_sizes: Tuple[int, ...] = (10, 3, 3, 3, 3, 2, 2)
    conv_strides: Tuple[int, ...] = (5, 2, 2, 2, 2, 2, 2)
    positional_conv_kernel: int = 128
    positional_conv_groups: int = 16

    # 5 秒片段约 250 个 token。每段连续遮蔽 10 个 token，共 2 段，
    # 约遮蔽 8% 的序列。重叠允许存在，与 wav2vec/HuBERT 的 span masking 一致。
    mask_num_spans: int = 2
    mask_span_length: int = 10

    # 84 个对数频率 bin 覆盖 7 个八度（12 bins/octave）。
    cqt_bins: int = 84
    cqt_fmin: float = 32.70
    cqt_bins_per_octave: int = 12
    cqt_n_fft: int = 2_048
    teacher_hop_length: int = 320

    # 本地默认声学教师为 8 层 RVQ（每层 256 个码字）。论文正式模型
    # 使用 EnCodec 的 8 x 1024 码本；这里缩小码本以降低小数据集训练成本。
    acoustic_num_codebooks: int = 8
    acoustic_codebook_size: int = 256
    acoustic_feature_dim: int = 128
    acoustic_loss_weight: float = 1.0
    cqt_loss_weight: float = 1.0

    def to_dict(self) -> dict:
        data = asdict(self)
        data["conv_kernel_sizes"] = list(self.conv_kernel_sizes)
        data["conv_strides"] = list(self.conv_strides)
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "MERTConfig":
        data = dict(data)
        data["conv_kernel_sizes"] = tuple(data["conv_kernel_sizes"])
        data["conv_strides"] = tuple(data["conv_strides"])
        return cls(**data)


class ConvFeatureExtractor(nn.Module):
    """MERT 的 1D 卷积特征提取器。

    strides=(5,2,2,2,2,2,2) 的乘积为 320，即每 320 个 16 kHz 采样点
    产生一个 token，对应 50 Hz 特征序列。
    """

    def __init__(self, config: MERTConfig):
        super().__init__()
        if len(config.conv_kernel_sizes) != len(config.conv_strides):
            raise ValueError("conv_kernel_sizes 与 conv_strides 数量必须相同")

        layers = []
        in_channels = 1
        for kernel_size, stride in zip(config.conv_kernel_sizes, config.conv_strides):
            layers.extend(
                [
                    nn.Conv1d(
                        in_channels,
                        config.conv_dim,
                        kernel_size=kernel_size,
                        stride=stride,
                        bias=False,
                    ),
                    # GroupNorm(1) 同时归一化通道与时间，避免小 batch 下
                    # BatchNorm 的统计量抖动，也适合变长音频。
                    nn.GroupNorm(1, config.conv_dim),
                    nn.GELU(),
                ]
            )
            in_channels = config.conv_dim
        self.layers = nn.Sequential(*layers)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        if waveform.ndim == 2:
            waveform = waveform.unsqueeze(1)
        if waveform.ndim != 3 or waveform.shape[1] != 1:
            raise ValueError(f"waveform 应为 (B, 1, N)，实际为 {tuple(waveform.shape)}")
        # (B, C, T) -> (B, T, C)
        return self.layers(waveform).transpose(1, 2)


def conv_output_length(num_samples: int, config: MERTConfig) -> int:
    """在不执行一次额外前向的情况下计算 Conv1D 输出 token 数。"""

    length = num_samples
    for kernel_size, stride in zip(config.conv_kernel_sizes, config.conv_strides):
        length = (length - kernel_size) // stride + 1
    return max(0, length)


class PositionalConvEmbedding(nn.Module):
    """卷积式相对位置编码。

    Transformer 本身对 token 顺序不敏感；这里用沿时间轴的卷积注入插值式
    相对位置信息，因此比固定位置表更容易泛化到长音频。
    """

    def __init__(self, config: MERTConfig):
        super().__init__()
        kernel_size = config.positional_conv_kernel
        groups = min(config.positional_conv_groups, config.hidden_size)
        self.conv = nn.Conv1d(
            config.hidden_size,
            config.hidden_size,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=groups,
        )
        self.activation = nn.GELU()
        self.layer_norm = nn.LayerNorm(config.hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 偶数 kernel 时手动裁剪，保证卷积前后时间长度严格一致。
        conv_input = x.transpose(1, 2)
        expected_length = x.shape[1]
        conv_output = self.conv(conv_input)
        if conv_output.shape[-1] > expected_length:
            conv_output = conv_output[..., :expected_length]
        position = self.activation(conv_output).transpose(1, 2)
        return self.layer_norm(x + position)


class RelaxedSelfAttention(nn.Module):
    """带 attention relaxation 的多头自注意力。

    MERT 论文在放大模型时发现标准注意力容易发生 loss spike，并采用降低
    注意力 logits 尺度的 relaxation 策略。这里直接实现 QKV 和 SDPA，
    以便显式控制 scale。
    """

    def __init__(self, config: MERTConfig):
        super().__init__()
        if config.hidden_size % config.num_attention_heads != 0:
            raise ValueError("hidden_size 必须能被 num_attention_heads 整除")
        self.num_heads = config.num_attention_heads
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.scale = config.attention_scale * self.head_dim ** -0.5
        self.dropout = config.attention_dropout
        self.qkv = nn.Linear(
            config.hidden_size, 3 * config.hidden_size, bias=True
        )
        self.out_proj = nn.Linear(config.hidden_size, config.hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, sequence_length, hidden_size = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)

        def split_heads(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.view(
                batch_size, sequence_length, self.num_heads, self.head_dim
            ).transpose(1, 2)

        q, k, v = split_heads(q), split_heads(k), split_heads(v)
        attention = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.dropout if self.training else 0.0,
            scale=self.scale,
        )
        attention = attention.transpose(1, 2).contiguous().view(
            batch_size, sequence_length, hidden_size
        )
        return self.out_proj(attention)


class TransformerBlock(nn.Module):
    """Pre-LN Transformer block，包含自注意力和 GELU FFN。"""

    def __init__(self, config: MERTConfig):
        super().__init__()
        self.attention_norm = nn.LayerNorm(config.hidden_size)
        self.attention = RelaxedSelfAttention(config)
        self.attention_dropout = nn.Dropout(config.hidden_dropout)
        self.ffn_norm = nn.LayerNorm(config.hidden_size)
        self.ffn = nn.Sequential(
            nn.Linear(config.hidden_size, config.intermediate_size),
            nn.GELU(),
            nn.Dropout(config.hidden_dropout),
            nn.Linear(config.intermediate_size, config.hidden_size),
        )
        self.ffn_dropout = nn.Dropout(config.hidden_dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention_dropout(self.attention(self.attention_norm(x)))
        x = x + self.ffn_dropout(self.ffn(self.ffn_norm(x)))
        return x


class MERTBackbone(nn.Module):
    """可复用的 MERT 声学音乐编码器。"""

    def __init__(self, config: MERTConfig):
        super().__init__()
        self.config = config
        self.feature_extractor = ConvFeatureExtractor(config)
        self.feature_norm = nn.LayerNorm(config.conv_dim)
        self.feature_projection = nn.Linear(config.conv_dim, config.hidden_size)
        self.mask_embedding = nn.Parameter(torch.zeros(1, 1, config.hidden_size))
        nn.init.normal_(self.mask_embedding, std=0.02)
        self.positional_conv = PositionalConvEmbedding(config)
        self.layers = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.num_hidden_layers)]
        )
        self.gradient_checkpointing = False

    def enable_gradient_checkpointing(self, enabled: bool = True) -> None:
        self.gradient_checkpointing = enabled

    @property
    def hidden_size(self) -> int:
        return self.config.hidden_size

    def forward(
        self,
        waveform: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        features = self.feature_extractor(waveform)
        x = self.feature_projection(self.feature_norm(features))

        if mask is not None:
            if mask.dtype != torch.bool:
                mask = mask.bool()
            if mask.shape != x.shape[:2]:
                raise ValueError(
                    f"mask 应为 {(x.shape[0], x.shape[1])}，实际为 {tuple(mask.shape)}"
                )
            # 不用 0 遮蔽，而是替换为可学习向量。向量在训练中会逐渐表示
            # “此处内容未知”，使模型主动利用左右上下文补齐信息。
            x = torch.where(mask.unsqueeze(-1), self.mask_embedding, x)

        x = self.positional_conv(x)
        for layer in self.layers:
            if self.gradient_checkpointing and self.training:
                x = checkpoint(layer, x, use_reentrant=False)
            else:
                x = layer(x)
        return x


class OfficialMERTBackbone(nn.Module):
    """Hugging Face 官方 MERT 主干的薄封装。

    该类只在选择官方权重时导入 Transformers，因此原有的本地预训练和本地
    推理仍可在不安装 Transformers 的环境中使用。
    """

    def __init__(
        self,
        model_name: str,
        freeze_feature_encoder: bool = False,
        local_files_only: bool = True,
    ):
        super().__init__()
        try:
            from transformers import AutoModel
        except ImportError as exc:
            raise RuntimeError(
                "加载官方 MERT 需要 transformers。请先执行 "
                "`pip install -r requirements.txt`。"
            ) from exc

        self.model_name = model_name
        try:
            self.encoder = AutoModel.from_pretrained(
                model_name,
                trust_remote_code=True,
                local_files_only=local_files_only,
            )
        except Exception as exc:
            raise RuntimeError(
                f"无法从本地缓存加载官方 MERT 权重 `{model_name}`。"
                "如果这是首次运行，请先使用 `--allow-download` 完成一次下载；"
                "若要继续使用本地预训练 MERT，请传入 `--backbone local`。"
            ) from exc

        if freeze_feature_encoder:
            self.encoder.feature_extractor.requires_grad_(False)
        self.gradient_checkpointing = False

    @property
    def hidden_size(self) -> int:
        return int(self.encoder.config.hidden_size)

    @property
    def sample_rate(self) -> int:
        return int(getattr(self.encoder.config, "sample_rate", 24_000))

    def enable_gradient_checkpointing(self, enabled: bool = True) -> None:
        self.gradient_checkpointing = enabled
        if not hasattr(self.encoder, "gradient_checkpointing_enable"):
            return
        try:
            if enabled:
                self.encoder.gradient_checkpointing_enable()
            elif hasattr(self.encoder, "gradient_checkpointing_disable"):
                self.encoder.gradient_checkpointing_disable()
        except ValueError:
            # 部分远程实现没有声明 checkpointing 支持；此时仍可正常训练，
            # 只是 30 秒输入会占用更多显存。
            self.gradient_checkpointing = False

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        # 项目内部统一使用 (B, 1, N)；官方 HuBERT/MERT 接口接收 (B, N)。
        if waveform.ndim == 3 and waveform.shape[1] == 1:
            waveform = waveform.squeeze(1)
        # 显式传入 return_dict=True，避免官方旧代码读取 Transformers 5 中
        # 已弃用的 config.use_return_dict 并输出警告。
        outputs = self.encoder(
            waveform,
            output_hidden_states=True,
            return_dict=True,
        )
        hidden_states = getattr(outputs, "hidden_states", None)
        if hidden_states is None and isinstance(outputs, (tuple, list)):
            # 兼容少数关闭 return_dict 的远程模型实现。
            if len(outputs) > 1 and isinstance(outputs[1], (tuple, list)):
                hidden_states = outputs[1]
            elif outputs and isinstance(outputs[-1], (tuple, list)):
                hidden_states = outputs[-1]
        if hidden_states:
            hidden = hidden_states[-1]
        else:
            hidden = getattr(outputs, "last_hidden_state", None)
        if hidden is None:
            raise RuntimeError(
                "官方 MERT 没有返回 hidden_states 或 last_hidden_state。"
            )
        return hidden


def generate_span_mask(
    batch_size: int,
    sequence_length: int,
    num_spans: int,
    span_length: int,
    device: torch.device,
) -> torch.Tensor:
    """生成随时间连续遮盖的布尔 mask。

    每个样本都会至少遮蔽一个 token，避免某些 batch 出现空损失。span 可以
    重叠；这与原论文的连续片段 masking 行为一致。
    """

    if batch_size <= 0 or sequence_length <= 0:
        raise ValueError("batch_size 和 sequence_length 必须为正数")
    span_length = max(1, min(span_length, sequence_length))
    num_spans = max(1, num_spans)
    mask = torch.zeros(
        (batch_size, sequence_length), dtype=torch.bool, device=device
    )

    for row in range(batch_size):
        starts = torch.randint(
            0, sequence_length - span_length + 1, (num_spans,), device=device
        )
        for start in starts.tolist():
            mask[row, start : start + span_length] = True
        if not mask[row].any():
            mask[row, torch.randint(sequence_length, (1,), device=device)] = True
    return mask


class MERTForPretraining(nn.Module):
    """MERT 双教师掩码建模头。

    acoustic_logits: (B, T, K, C)，K 个 RVQ 码本，每本 C 类；
    cqt_prediction:  (B, T, F)，F 个 CQT 频点。
    """

    def __init__(self, config: MERTConfig):
        super().__init__()
        self.config = config
        self.backbone = MERTBackbone(config)
        self.acoustic_heads = nn.ModuleList(
            [
                nn.Linear(config.hidden_size, config.acoustic_codebook_size)
                for _ in range(config.acoustic_num_codebooks)
            ]
        )
        self.cqt_head = nn.Linear(config.hidden_size, config.cqt_bins)

    def forward(
        self, waveform: torch.Tensor, mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden = self.backbone(waveform, mask=mask)
        acoustic_logits = torch.stack(
            [head(hidden) for head in self.acoustic_heads], dim=2
        )
        cqt_prediction = self.cqt_head(hidden)
        return hidden, acoustic_logits, cqt_prediction


class MERTEmotionModel(nn.Module):
    """MERT 主干 + DEAM 连续 Arousal/Valence 回归头。

    backbone_type="official" 加载官方预训练权重并做 MER 迁移学习；
    backbone_type="local" 保留本项目自监督预训练 MERT 的原有接口。
    """

    def __init__(
        self,
        config: MERTConfig,
        num_outputs: int = 60,
        backbone_type: str = "local",
        official_model_name: str = "m-a-p/MERT-v1-95M",
        freeze_feature_encoder: bool = False,
        allow_download: bool = False,
    ):
        super().__init__()
        if backbone_type not in {"official", "local"}:
            raise ValueError(
                f"backbone_type 必须是 official 或 local，实际为 {backbone_type!r}"
            )
        self.backbone_type = backbone_type
        self.official_model_name = (
            official_model_name if backbone_type == "official" else None
        )
        self.freeze_feature_encoder = freeze_feature_encoder
        if backbone_type == "official":
            self.backbone = OfficialMERTBackbone(
                official_model_name,
                freeze_feature_encoder=freeze_feature_encoder,
                local_files_only=not allow_download,
            )
        else:
            self.backbone = MERTBackbone(config)

        # 330M 等官方模型可能不是 768 维；从实际主干读取维度，便于切换模型。
        self.config = replace(config, hidden_size=self.backbone.hidden_size)
        self.temporal_pool = nn.AdaptiveAvgPool1d(num_outputs)
        self.regression_head = nn.Sequential(
            nn.Dropout(self.config.hidden_dropout),
            nn.Linear(self.config.hidden_size, 512),
            nn.GELU(),
            nn.Dropout(self.config.hidden_dropout),
            nn.Linear(512, 2),
        )
        self.num_outputs = num_outputs

    def enable_gradient_checkpointing(self, enabled: bool = True) -> None:
        self.backbone.enable_gradient_checkpointing(enabled)

    def set_backbone_trainable(self, trainable: bool) -> None:
        """切换主干微调状态，并保留可选的特征提取器冻结。"""

        for name, parameter in self.backbone.named_parameters():
            is_feature_encoder = "feature_extractor." in name
            parameter.requires_grad = trainable and not (
                self.freeze_feature_encoder and is_feature_encoder
            )

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        hidden = self.backbone(waveform)
        pooled = self.temporal_pool(hidden.transpose(1, 2)).transpose(1, 2)
        return self.regression_head(pooled)


def infer_backbone_type(state_dict: Mapping[str, torch.Tensor]) -> str:
    """从下游 checkpoint 的键名推断旧模型使用的本地或官方主干。"""

    keys = tuple(state_dict)
    if any(key.startswith("backbone.encoder.") for key in keys):
        return "official"
    if any(
        key.startswith("backbone.feature_projection.")
        or key == "backbone.mask_embedding"
        for key in keys
    ):
        return "local"
    raise ValueError("无法从 checkpoint 推断 MERT 主干类型")


def load_pretrained_backbone(
    backbone: MERTBackbone,
    checkpoint_path: str,
    map_location: str | torch.device = "cpu",
) -> None:
    """把 pretrain.py 产出的 MERT 主干权重加载到下游模型。"""

    payload = torch.load(checkpoint_path, map_location=map_location, weights_only=True)
    state_dict = payload.get("state_dict", payload)
    if state_dict and all(key.startswith("backbone.") for key in state_dict):
        state_dict = {
            key.removeprefix("backbone."): value
            for key, value in state_dict.items()
        }
    incompatibility = backbone.load_state_dict(state_dict, strict=False)
    missing = [
        key
        for key in incompatibility.missing_keys
        if key != "mask_embedding"
    ]
    unexpected = list(incompatibility.unexpected_keys)
    if missing:
        raise RuntimeError(f"预训练权重缺少主干参数: {missing[:8]}")
    if unexpected:
        raise RuntimeError(f"预训练权重包含无法匹配的键: {unexpected[:8]}")
