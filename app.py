"""Gradio demo：上传音乐，使用 MERT 预测第 15-45 秒情感曲线。"""

from __future__ import annotations

import argparse

import gradio as gr
import matplotlib
import numpy as np
import torch
import torchaudio

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from config import (  # noqa: E402
    LABEL_INTERVAL,
    LABEL_START_TIME,
    MODEL_PATH,
    PADTRIM_TIME,
)
from predict import load_emotion_model  # noqa: E402
from utils import WaveformPreprocessor  # noqa: E402


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL = load_emotion_model(MODEL_PATH, DEVICE)
PREPROCESSOR = WaveformPreprocessor(
    sample_rate=MODEL.config.sample_rate,
    start_time=LABEL_START_TIME,
    duration=PADTRIM_TIME,
)
TIMES = np.arange(
    LABEL_START_TIME,
    LABEL_START_TIME + PADTRIM_TIME - 1e-6,
    LABEL_INTERVAL,
)


def quadrant(arousal: float, valence: float) -> str:
    if arousal >= 0 and valence >= 0:
        return "正唤醒 · 正效价（兴奋、愉快）"
    if arousal >= 0 and valence < 0:
        return "正唤醒 · 负效价（紧张、愤怒）"
    if arousal < 0 and valence >= 0:
        return "负唤醒 · 正效价（平静、放松）"
    return "负唤醒 · 负效价（忧郁、悲伤）"


def infer(audio_path):
    if not audio_path:
        raise gr.Error("请先上传一段音频。")
    try:
        waveform, sample_rate = torchaudio.load(audio_path)
    except Exception as exc:
        raise gr.Error(f"无法解码该音频：{exc}") from exc

    duration = waveform.shape[1] / sample_rate
    if duration < LABEL_START_TIME:
        raise gr.Error(
            f"音频只有 {duration:.1f}s，至少需要 {LABEL_START_TIME:.0f}s。"
        )

    audio = PREPROCESSOR(waveform, sample_rate).unsqueeze(0).to(DEVICE)
    with torch.inference_mode():
        prediction = MODEL(audio).squeeze(0).cpu().numpy()

    arousal = float(prediction[:, 0].mean())
    valence = float(prediction[:, 1].mean())
    fig, axis = plt.subplots(figsize=(8, 3.6))
    axis.plot(TIMES, prediction[:, 0], color="#e4572e", lw=1.8, label="Arousal")
    axis.plot(TIMES, prediction[:, 1], color="#2e86de", lw=1.8, label="Valence")
    axis.axhline(0.0, color="#888888", lw=0.8, ls="--")
    axis.set_xlim(LABEL_START_TIME, LABEL_START_TIME + PADTRIM_TIME)
    axis.set_ylim(-1.0, 1.0)
    axis.set_xlabel("Time (s)")
    axis.set_ylabel("Predicted value")
    axis.grid(alpha=0.3)
    axis.legend(loc="upper right", ncol=2)
    fig.tight_layout()

    summary = (
        f"### 整体情绪估计（第 {LABEL_START_TIME:.1f}-"
        f"{LABEL_START_TIME + PADTRIM_TIME:.1f} 秒）\n\n"
        "| 维度 | 均值 |\n|---|---|\n"
        f"| Arousal 唤醒度 | {arousal:+.2f} |\n"
        f"| Valence 效价 | {valence:+.2f} |\n\n"
        f"**情绪象限**：{quadrant(arousal, valence)}"
    )
    if duration < LABEL_START_TIME + PADTRIM_TIME:
        summary += (
            f"\n\n> 音频仅 {duration:.1f}s，15-45s 窗口的末尾使用静音补齐。"
        )
    return fig, summary


demo = gr.Interface(
    fn=infer,
    inputs=gr.Audio(
        type="filepath",
        label="上传音频（建议至少 45 秒）",
        sources=["upload"],
    ),
    outputs=[gr.Plot(label="预测曲线"), gr.Markdown(label="整体情绪")],
    title="音乐情感识别 · MERT + DEAM",
    description=(
        "原始波形直接进入 MERT 编码器，分析 **第 15-45 秒**，输出 60 个"
        "时间点的 Arousal 与 Valence。"
    ),
    flagging_mode="never",
)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Launch the Gradio demo.")
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()
    demo.queue().launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
    )
