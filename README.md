# 基于 MERT 的音乐情感识别

项目直接从原始波形提取 MERT 表示，再在 DEAM 动态标注上回归 60 个时间点的
Arousal 与 Valence。默认使用官方 `m-a-p/MERT-v1-95M` 预训练权重做 MER
迁移学习；项目原有的本地自监督预训练流程仍作为可选的 `local` 后端保留。

## 快速开始

```powershell
conda activate MER
pip install -r requirements.txt

# 官方 MERT 迁移学习（默认只读取本地缓存）
python train.py --backbone official --epochs 20 --batch-size 2 --eval-every 5

# 命令行预测或启动 Gradio
python predict.py --audio_path data/DEAM/audio/10.mp3
python app.py
```

如果本机尚未缓存官方 MERT，首次运行额外加一次 `--allow-download`；之后
都会离线读取缓存。

官方迁移学习默认在整个训练期间冻结 MERT 主干，只训练 `1e-4` 学习率的
情感回归头。官方 MERT 使用 24 kHz 原始波形，训练和推理的数据预处理会
自动采用 checkpoint 中记录的采样率。

继续使用本地预训练 MERT：

```powershell
python pretrain.py --epochs 50 --batch-size 8
python train.py --backbone local --pretrained models/mert_pretrained.pt
```

迁移学习说明见
[docs/MERT-Transfer-Learning.md](docs/MERT-Transfer-Learning.md)，本地自监督
预训练目标、教师和超参数见
[docs/MERT-Pre-training.md](docs/MERT-Pre-training.md)。

## 主要文件

- `model.py`：官方/本地 MERT 主干适配、本地预训练模型、DEAM 回归头；
- `teachers.py`：CQT 音乐教师、RVQ-KMeans 声学教师；
- `pretrain.py`：自监督预训练、in-batch mixup、AMP、断点恢复；
- `train.py`：加载官方或本地预训练主干，并在 DEAM 上做 MER 微调；
- `predict.py`、`app.py`、`test.py`：推理、演示和可视化。
