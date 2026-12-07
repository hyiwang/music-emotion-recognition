"""MERT 原始波形数据流水线、DEAM 标签读取和绘图工具。"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torchaudio
from torch import nn
from torch.utils.data import Dataset

from config import (
    LABEL_INTERVAL,
    LABEL_START_TIME,
    MERT_SAMPLE_RATE,
    PADTRIM_TIME,
)


class WaveformPreprocessor(nn.Module):
    """单声道、重采样、截取/补齐和峰值归一化。

    MERT 不需要 MelSpectrogram 或 mel_stats。原始波形会直接送入 Conv1D。
    random_crop=True 时用于预训练的固定长度随机片段；否则保留从
    start_time 开始的固定窗口，供情感回归和推理使用。
    """

    def __init__(
        self,
        sample_rate: int = MERT_SAMPLE_RATE,
        start_time: float = LABEL_START_TIME,
        duration: float = PADTRIM_TIME,
        random_crop: bool = False,
        peak_normalize: bool = True,
    ):
        super().__init__()
        self.sample_rate = sample_rate
        self.start_time = start_time
        self.duration = duration
        self.random_crop = random_crop
        self.peak_normalize = peak_normalize

    def forward(
        self,
        waveform: torch.Tensor,
        original_sample_rate: Optional[int] = None,
    ) -> torch.Tensor:
        if original_sample_rate is None:
            original_sample_rate = self.sample_rate
        if waveform.ndim != 2:
            raise ValueError(f"waveform 应为 (C, N)，实际为 {tuple(waveform.shape)}")

        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        waveform = waveform.to(torch.float32)

        if original_sample_rate != self.sample_rate:
            waveform = torchaudio.functional.resample(
                waveform,
                orig_freq=original_sample_rate,
                new_freq=self.sample_rate,
            )

        required_samples = int(round(self.duration * self.sample_rate))
        if waveform.shape[1] < required_samples:
            waveform = torch.nn.functional.pad(
                waveform, (0, required_samples - waveform.shape[1])
            )

        if self.random_crop:
            max_start = waveform.shape[1] - required_samples
            start = int(torch.randint(max_start + 1, (1,)).item())
        else:
            start = int(round(self.start_time * self.sample_rate))
            # 起点超出音频时从末尾开始之前补静音；更常见的情况是音频足够，
            # 这里只做防御性处理。
            if start >= waveform.shape[1]:
                waveform = torch.nn.functional.pad(
                    waveform, (0, start - waveform.shape[1] + required_samples)
                )
            max_start = waveform.shape[1] - required_samples
            start = max(0, min(start, max_start))

        waveform = waveform[:, start : start + required_samples]
        if self.peak_normalize:
            peak = waveform.abs().amax().clamp_min(1e-8)
            waveform = waveform / peak
        return waveform


class DEAMPretrainDataset(Dataset):
    """无标签 DEAM 音频；每次读取时随机裁剪一个固定长度片段。"""

    def __init__(
        self,
        audio_paths,
        sample_rate: int = MERT_SAMPLE_RATE,
        crop_seconds: float = 5.0,
    ):
        self.audio_paths = [Path(path) for path in audio_paths]
        self.preprocessor = WaveformPreprocessor(
            sample_rate=sample_rate,
            duration=crop_seconds,
            random_crop=True,
        )

    def __getitem__(self, index: int) -> torch.Tensor:
        path = self.audio_paths[index]
        waveform, sample_rate = torchaudio.load(path)
        return self.preprocessor(waveform, sample_rate)

    def __len__(self) -> int:
        return len(self.audio_paths)


class DEAMWaveformDataset(Dataset):
    """DEAM 动态情感回归数据集，返回原始波形和 (60, 2) 标签。"""

    def __init__(
        self,
        audio_paths,
        labels: Dict[int, np.ndarray],
        sample_rate: int = MERT_SAMPLE_RATE,
        start_time: float = LABEL_START_TIME,
        duration: float = PADTRIM_TIME,
    ):
        self.audio_paths = [Path(path) for path in audio_paths]
        self.labels = labels
        self.preprocessor = WaveformPreprocessor(
            sample_rate=sample_rate,
            start_time=start_time,
            duration=duration,
            random_crop=False,
        )

    def __getitem__(self, index: int):
        path = self.audio_paths[index]
        waveform, sample_rate = torchaudio.load(path)
        waveform = self.preprocessor(waveform, sample_rate)
        label = torch.as_tensor(self.labels[int(path.stem)], dtype=torch.float32)
        return waveform, label

    def __len__(self) -> int:
        return len(self.audio_paths)


def read_label_csv(arousal_path, valence_path) -> Dict[int, np.ndarray]:
    """读取 DEAM 的 60 个动态标签点，并堆叠为 (60, Arousal/Valence)。"""

    arousal_df = pd.read_csv(arousal_path, index_col="song_id")
    valence_df = pd.read_csv(valence_path, index_col="song_id")
    target_cols = [
        f"sample_{ms}ms"
        for ms in range(15_000, 44_501, int(LABEL_INTERVAL * 1_000))
    ]

    labels: Dict[int, np.ndarray] = {}
    for song_id in valence_df.index:
        arousal = arousal_df.loc[song_id, target_cols].to_numpy(dtype=np.float32)
        valence = valence_df.loc[song_id, target_cols].to_numpy(dtype=np.float32)
        labels[int(song_id)] = np.stack([arousal, valence], axis=1)
    return labels


def to_numpy(value) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def plot_pred_label(x, pred, label=None):
    """绘制 Arousal/Valence 预测曲线，输入去掉 batch 维后使用。"""

    pred = to_numpy(pred)
    if pred.ndim == 3:
        pred = pred[0]
    if label is not None:
        label = to_numpy(label)
        if label.ndim == 3:
            label = label[0]

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    for axis, name, column in zip(
        axes, ("Arousal", "Valence"), (0, 1)
    ):
        axis.plot(x, pred[:, column], label="Prediction")
        if label is not None:
            axis.plot(x, label[:, column], "--", label="Ground Truth")
        axis.set_title(name)
        axis.set_ylabel("Value")
        axis.grid(True, linestyle="--", alpha=0.4)
        axis.legend()
    axes[-1].set_xlabel("Time (seconds)")
    fig.tight_layout()
    return fig


def save_loss_plot(
    train_losses,
    eval_losses,
    eval_epochs,
    path,
) -> None:
    """保存轻量训练曲线；只有实际执行评估的 epoch 才画验证点。"""

    fig, axis = plt.subplots(figsize=(8, 4))
    axis.plot(range(1, len(train_losses) + 1), train_losses, label="Train")
    if eval_losses:
        axis.plot(eval_epochs, eval_losses, marker="o", label="Validation")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("MSE loss")
    axis.grid(True, linestyle="--", alpha=0.4)
    axis.legend()
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)
