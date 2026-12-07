"""随机抽取 DEAM 歌曲，比较 MERT 预测曲线与人工标签。"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import matplotlib
import numpy as np
import torch
import torchaudio

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from config import (  # noqa: E402
    AROUSAL_PATH,
    AUDIO_DIR,
    LABEL_INTERVAL,
    LABEL_START_TIME,
    MODEL_PATH,
    PADTRIM_TIME,
    RESULT_DIR,
    VALENCE_PATH,
)
from predict import load_emotion_model  # noqa: E402
from utils import WaveformPreprocessor, read_label_csv  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize MERT predictions")
    parser.add_argument("--n", type=int, default=3, help="测试歌曲数量")
    parser.add_argument("--model_path", type=str, default=str(MODEL_PATH))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.n <= 0:
        raise ValueError("--n 必须为正整数")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_emotion_model(args.model_path, device)
    labels = read_label_csv(AROUSAL_PATH, VALENCE_PATH)
    audio_paths = [
        path
        for path in sorted(AUDIO_DIR.glob("*.mp3"))
        if path.stem.isdigit() and int(path.stem) in labels
    ]
    if len(audio_paths) < args.n:
        raise ValueError(f"可用歌曲只有 {len(audio_paths)} 首")

    selected = random.sample(audio_paths, args.n)
    preprocessor = WaveformPreprocessor(
        sample_rate=model.config.sample_rate,
        start_time=LABEL_START_TIME,
        duration=PADTRIM_TIME,
    )
    times = np.arange(
        LABEL_START_TIME,
        LABEL_START_TIME + PADTRIM_TIME - 1e-6,
        LABEL_INTERVAL,
    )

    results = []
    with torch.inference_mode():
        for path in selected:
            waveform, sample_rate = torchaudio.load(path)
            audio = preprocessor(waveform, sample_rate).unsqueeze(0).to(device)
            prediction = model(audio).squeeze(0).cpu().numpy()
            results.append((path.stem, prediction, labels[int(path.stem)]))

    fig, axes = plt.subplots(
        args.n,
        2,
        figsize=(12, 3 * args.n),
        squeeze=False,
        sharex=True,
    )
    for row, (song_id, prediction, target) in enumerate(results):
        for column, name in enumerate(("Arousal", "Valence")):
            axis = axes[row, column]
            axis.plot(times, prediction[:, column], label="Prediction")
            axis.plot(times, target[:, column], "--", label="Ground Truth")
            axis.set_title(f"Song {song_id} - {name}")
            axis.set_ylabel("Value")
            axis.set_ylim(-1.0, 1.0)
            axis.grid(True, linestyle="--", alpha=0.4)
            axis.legend()
            if row == args.n - 1:
                axis.set_xlabel("Time (seconds)")
    fig.tight_layout()

    output_path = RESULT_DIR / f"mert_test_{args.n}_songs.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    print(f"Saved comparison plot: {output_path}")


if __name__ == "__main__":
    main()
