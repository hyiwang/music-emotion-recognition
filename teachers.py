"""MERT 预训练使用的声学教师与音乐教师。

音乐教师是固定 CQT 频谱；声学教师使用 8 层残差向量量化（RVQ）。论文正式
模型采用预训练 EnCodec，本项目额外提供可在 DEAM 上直接拟合的 RVQ-KMeans
版本，避免依赖外部模型权重。每个码本独立分类，与 MERT-95M 的 8 个
acoustic prediction heads 对应。
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import torch
from torch import nn

from model import MERTConfig


class EnCodecTeacher(nn.Module):
    """官方 EnCodec RVQ-VAE 的可选适配器。

    `encodec` 与模型权重不随本项目安装。若需要严格复现论文的 RVQ-VAE
    声学教师，可先安装 encodec，然后传入本地模型名或 checkpoint：

        pip install encodec
        python pretrain.py --acoustic-teacher encodec \
            --encodec-model encodec_24khz

    返回值统一为 (B, K, T) 的离散 token。
    """

    def __init__(
        self,
        config: MERTConfig,
        model_name_or_path: str,
        bandwidth: float = 6.0,
    ):
        super().__init__()
        try:
            import encodec
        except ImportError as exc:
            raise RuntimeError(
                "使用 --acoustic-teacher encodec 需要安装 encodec："
                "pip install encodec"
            ) from exc

        self.config = config
        self.model = encodec.EncodecModel.from_pretrained(model_name_or_path)
        self.model.eval()
        if hasattr(self.model, "set_target_bandwidth"):
            self.model.set_target_bandwidth(bandwidth)
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.codec_sample_rate = int(getattr(self.model, "sample_rate", 24_000))

    @torch.no_grad()
    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        if waveform.ndim == 3:
            waveform = waveform.squeeze(1)
        if self.codec_sample_rate != self.config.sample_rate:
            import torchaudio

            waveform = torchaudio.functional.resample(
                waveform,
                orig_freq=self.config.sample_rate,
                new_freq=self.codec_sample_rate,
            )

        encoded, _ = self.model.encode(waveform.unsqueeze(1))
        if isinstance(encoded, (list, tuple)):
            # EnCodec 可能按 chunk 返回多个 (B, K, T) 张量。
            encoded = torch.cat(list(encoded), dim=-1)
        if encoded.ndim == 2:
            encoded = encoded.unsqueeze(1)
        if encoded.ndim != 3:
            raise RuntimeError(
                f"Unsupported EnCodec output shape: {tuple(encoded.shape)}"
            )
        if encoded.shape[0] != waveform.shape[0] and encoded.shape[1] == waveform.shape[0]:
            encoded = encoded.transpose(0, 1)
        return encoded.long()


class CQTTeacher(nn.Module):
    """基于 STFT + 恒定 Q 三角滤波器的 CQT 目标。

    这是一个不依赖 librosa 的实现，在 GPU 上可批量计算。STFT 使用固定窗口，
    三角滤波器中心按 ``f_k = f_min * 2 ** (k / bins_per_octave)`` 排列；
    对本项目的 32.7 Hz 至约 6.8 kHz 音乐频段，它保留了 CQT 的对数频率结构。
    输出经过 log1p 压缩，降低高能量打击乐帧对 MSE 的支配。
    """

    def __init__(self, config: MERTConfig):
        super().__init__()
        self.hop_length = config.teacher_hop_length
        self.n_fft = config.cqt_n_fft
        self.register_buffer(
            "filterbank",
            self._build_filterbank(config),
            persistent=True,
        )

    @staticmethod
    def _build_filterbank(config: MERTConfig) -> torch.Tensor:
        frequencies = torch.fft.rfftfreq(config.cqt_n_fft, d=1.0 / config.sample_rate)
        centers = config.cqt_fmin * 2.0 ** (
            torch.arange(config.cqt_bins, dtype=torch.float32)
            / config.cqt_bins_per_octave
        )
        bandwidth = centers * (2.0 ** (1.0 / config.cqt_bins_per_octave) - 1.0)
        lower = (centers - bandwidth / 2.0).clamp_min(1e-6)
        upper = centers + bandwidth / 2.0

        filters = []
        for low, center, high in zip(lower, centers, upper):
            rising = (frequencies - low) / (center - low).clamp_min(1e-6)
            falling = (high - frequencies) / (high - center).clamp_min(1e-6)
            triangular = torch.minimum(rising, falling).clamp_min(0.0)
            # 每个频点单独归一化，避免低频频带天然拥有过大的能量。
            triangular = triangular / triangular.sum().clamp_min(1e-6)
            filters.append(triangular)
        return torch.stack(filters, dim=0)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        if waveform.ndim == 3:
            waveform = waveform.squeeze(1)
        if waveform.ndim != 2:
            raise ValueError(f"waveform 应为 (B, N)，实际为 {tuple(waveform.shape)}")

        window = torch.hann_window(
            self.n_fft, dtype=waveform.dtype, device=waveform.device
        )
        spectrum = torch.stft(
            waveform,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            window=window,
            center=True,
            return_complex=True,
        ).abs()
        # spectrum: (B, F_STFT, T)；filterbank: (F_CQT, F_STFT)
        cqt = torch.einsum("bft,cf->btc", spectrum, self.filterbank)
        return torch.log1p(cqt)


class RVQKMeansTeacher(nn.Module):
    """可离线拟合、推理阶段冻结的 RVQ 声学教师。

    每个 codebook 都对上一层量化残差做 K-means。与 EnCodec 的 RVQ 输出
    相同，encode() 返回 (B, T, K) 的离散 token id。由于教师和 student
    使用相同的 50 Hz hop，token 与 MERT 特征通常可以直接对齐。
    """

    def __init__(self, config: MERTConfig):
        super().__init__()
        self.config = config
        # 使用 torchaudio 的 MelSpectrogram，但延迟导入可以保证 model.py
        # 的纯 Transformer 部分不依赖音频后端。
        from torchaudio import transforms

        self.mel = nn.Module()
        self.mel.transform = transforms.MelSpectrogram(
            sample_rate=config.sample_rate,
            n_fft=2_048,
            hop_length=config.teacher_hop_length,
            n_mels=config.acoustic_feature_dim,
            power=2.0,
        )
        self.register_buffer(
            "feature_mean",
            torch.zeros(config.acoustic_feature_dim, dtype=torch.float32),
        )
        self.register_buffer(
            "feature_std",
            torch.ones(config.acoustic_feature_dim, dtype=torch.float32),
        )
        self.register_buffer(
            "codebooks",
            torch.zeros(
                config.acoustic_num_codebooks,
                config.acoustic_codebook_size,
                config.acoustic_feature_dim,
                dtype=torch.float32,
            ),
        )
        self.register_buffer("fitted", torch.tensor(False, dtype=torch.bool))

    @torch.no_grad()
    def extract_features(self, waveform: torch.Tensor) -> torch.Tensor:
        if waveform.ndim == 3:
            waveform = waveform.squeeze(1)
        mel = self.mel.transform(waveform)
        # 对数域比原始功率谱更接近人耳感知，也减少不同音量的影响。
        return torch.log(mel.clamp_min(1e-8)).transpose(1, 2)

    def _normalize(self, features: torch.Tensor) -> torch.Tensor:
        return (features - self.feature_mean) / self.feature_std

    @staticmethod
    def _kmeans(
        features: torch.Tensor,
        num_clusters: int,
        iterations: int,
    ) -> torch.Tensor:
        num_frames, feature_dim = features.shape
        if num_frames < num_clusters:
            repeats = (num_clusters + num_frames - 1) // num_frames
            features = features.repeat(repeats, 1)[:num_clusters]
            num_frames = features.shape[0]

        order = torch.randperm(num_frames, device=features.device)
        centers = features[order[:num_clusters]].clone()
        feature_norm = features.square().sum(dim=1, keepdim=True)

        for _ in range(iterations):
            distances = (
                feature_norm
                + centers.square().sum(dim=1).unsqueeze(0)
                - 2.0 * features @ centers.transpose(0, 1)
            )
            assignments = distances.argmin(dim=1)
            counts = torch.bincount(assignments, minlength=num_clusters)
            sums = torch.zeros_like(centers)
            sums.index_add_(0, assignments, features)
            non_empty = counts > 0
            centers[non_empty] = sums[non_empty] / counts[non_empty].unsqueeze(1)
        return centers

    @torch.no_grad()
    def fit(
        self,
        features: torch.Tensor,
        iterations: int = 8,
    ) -> None:
        """在标准化后的对数 Mel 帧上逐层拟合 RVQ 码本。"""

        if features.ndim != 2:
            raise ValueError("features 应为 (N, D)")
        if features.shape[0] == 0:
            raise ValueError("声学教师没有可用于拟合的特征")
        features = features.float()
        self.feature_mean.copy_(features.mean(dim=0))
        self.feature_std.copy_(features.std(dim=0).clamp_min(1e-5))
        residual = self._normalize(features)

        fitted_codebooks = []
        for _ in range(self.config.acoustic_num_codebooks):
            centers = self._kmeans(
                residual,
                self.config.acoustic_codebook_size,
                iterations,
            )
            distances = (
                residual.square().sum(dim=1, keepdim=True)
                + centers.square().sum(dim=1).unsqueeze(0)
                - 2.0 * residual @ centers.transpose(0, 1)
            )
            assignments = distances.argmin(dim=1)
            residual = residual - centers[assignments]
            fitted_codebooks.append(centers)

        self.codebooks.copy_(torch.stack(fitted_codebooks, dim=0))
        self.fitted.fill_(True)

    @torch.no_grad()
    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        if not bool(self.fitted):
            raise RuntimeError("RVQ 教师尚未拟合，请先调用 fit() 或加载教师 checkpoint")
        features = self._normalize(self.extract_features(waveform).float())
        residual = features
        tokens = []
        for codebook in self.codebooks:
            distances = (
                residual.square().sum(dim=-1, keepdim=True)
                + codebook.square().sum(dim=-1).view(1, 1, -1)
                - 2.0 * residual @ codebook.transpose(0, 1)
            )
            token = distances.argmin(dim=-1)
            tokens.append(token)
            residual = residual - codebook[token]
        # (B, K, T)：与 model.acoustic_logits 的码本维保持一致。
        return torch.stack(tokens, dim=1)


def save_teacher(
    teacher: RVQKMeansTeacher,
    path: str | Path,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state_dict = {
        key: value.detach().cpu()
        for key, value in teacher.state_dict().items()
    }
    torch.save(
        {
            "state_dict": state_dict,
            "config": teacher.config.to_dict(),
        },
        path,
    )


def load_teacher(
    config: MERTConfig,
    path: str | Path,
    map_location: str | torch.device = "cpu",
) -> RVQKMeansTeacher:
    teacher = RVQKMeansTeacher(config)
    payload: Dict = torch.load(
        str(path),
        map_location=map_location,
        weights_only=True,
    )
    teacher.load_state_dict(payload["state_dict"])
    return teacher
