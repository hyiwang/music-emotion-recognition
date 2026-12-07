"""使用已微调的 MERT 模型预测一段音乐的情感曲线。"""

from __future__ import annotations

import argparse
from pathlib import Path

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
    OFFICIAL_MERT_MODEL,
    PADTRIM_TIME,
    RESULT_DIR,
)
from model import (  # noqa: E402
    MERTConfig,
    MERTEmotionModel,
    infer_backbone_type,
)
from utils import WaveformPreprocessor, plot_pred_label  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict with fine-tuned MERT")
    parser.add_argument("--audio_path", type=str, required=True)
    parser.add_argument("--model_path", type=str, default=str(MODEL_PATH))
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument(
        "--allow_random_init",
        action="store_true",
        help="模型不存在时使用随机初始化（仅用于调试，不应作为预测结果）",
    )
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="允许官方 MERT 首次下载；默认只读取本地缓存",
    )
    return parser.parse_args()


def load_emotion_model(
    path: str | Path,
    device: torch.device,
    allow_random_init: bool = False,
    allow_download: bool = False,
) -> MERTEmotionModel:
    path = Path(path)
    if path.exists():
        payload = torch.load(path, map_location=device, weights_only=True)
        config = MERTConfig.from_dict(payload["config"])
        backbone_type = payload.get("backbone_type")
        if backbone_type not in {"official", "local"}:
            backbone_type = infer_backbone_type(payload["state_dict"])
        official_model_name = payload.get(
            "official_model_name",
            OFFICIAL_MERT_MODEL if backbone_type == "official" else None,
        )
        model = MERTEmotionModel(
            config,
            num_outputs=int(payload.get("num_outputs", 60)),
            backbone_type=backbone_type,
            official_model_name=official_model_name or OFFICIAL_MERT_MODEL,
            freeze_feature_encoder=bool(
                payload.get("freeze_feature_encoder", False)
            ),
            allow_download=allow_download,
        )
        model.load_state_dict(payload["state_dict"])
        return model.to(device).eval()

    if not allow_random_init:
        raise FileNotFoundError(
            f"Fine-tuned model not found: {path}. Run train.py first."
        )
    print("[warn] Using randomly initialized MERT weights.")
    return MERTEmotionModel(MERTConfig(), backbone_type="local").to(device).eval()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_emotion_model(
        args.model_path,
        device,
        allow_random_init=args.allow_random_init,
        allow_download=args.allow_download,
    )

    waveform, original_sample_rate = torchaudio.load(args.audio_path)
    duration = waveform.shape[1] / original_sample_rate
    if duration < LABEL_START_TIME + PADTRIM_TIME:
        print(
            f"[warn] Audio is {duration:.1f}s; the 15-45s window will be "
            "right-padded with silence."
        )
    preprocessor = WaveformPreprocessor(
        sample_rate=model.config.sample_rate,
        start_time=LABEL_START_TIME,
        duration=PADTRIM_TIME,
    )
    audio = preprocessor(waveform, original_sample_rate).unsqueeze(0).to(device)

    with torch.inference_mode():
        prediction = model(audio).squeeze(0).cpu().numpy()

    times = np.arange(
        LABEL_START_TIME,
        LABEL_START_TIME + PADTRIM_TIME - 1e-6,
        LABEL_INTERVAL,
    )
    fig = plot_pred_label(times, prediction)
    output_path = Path(args.output) if args.output else (
        RESULT_DIR / "mert_prediction.png"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    print(f"Saved prediction plot: {output_path}")
    print(
        "Mean arousal={:.4f}, mean valence={:.4f}".format(
            prediction[:, 0].mean(),
            prediction[:, 1].mean(),
        )
    )


if __name__ == "__main__":
    main()
