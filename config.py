"""项目路径与 DEAM 数据配置。"""

from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent

AUDIO_DIR = PROJECT_DIR / "data" / "DEAM" / "audio"
ANNOTATION_DIR = (
    PROJECT_DIR
    / "data"
    / "DEAM"
    / "annotations"
    / "annotations_average"
    / "dynamic"
)
MODEL_DIR = PROJECT_DIR / "models"
RESULT_DIR = PROJECT_DIR / "results"

AROUSAL_PATH = ANNOTATION_DIR / "arousal.csv"
VALENCE_PATH = ANNOTATION_DIR / "valence.csv"

# MERT 预训练产物与下游情感模型。
PRETRAINED_PATH = MODEL_DIR / "mert_pretrained.pt"
PRETRAIN_CHECKPOINT_PATH = MODEL_DIR / "mert_pretraining_last.pt"
RVQ_TEACHER_PATH = MODEL_DIR / "rvq_teacher.pt"
MODEL_PATH = MODEL_DIR / "mert_emotion.pth"

# 官方 MERT 主干。官方 v1 权重按 24 kHz 原始波形训练，下游采样率必须一致。
OFFICIAL_MERT_MODEL = "m-a-p/MERT-v1-95M"
OFFICIAL_MERT_SAMPLE_RATE = 24_000

# MERT 直接使用原始波形，不生成 Mel 频谱。
MERT_SAMPLE_RATE = 16_000
SAMPLE_RATE = MERT_SAMPLE_RATE
PRETRAIN_CROP_SECONDS = 5.0

PADTRIM_TIME = 30.0
LABEL_START_TIME = 15.0
LABEL_INTERVAL = 0.5

SEED = 42
