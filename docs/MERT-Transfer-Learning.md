# MERT 官方权重迁移学习

## 默认流程

当前 `train.py` 默认使用 Hugging Face 官方
[`m-a-p/MERT-v1-95M`](https://huggingface.co/m-a-p/MERT-v1-95M) 作为主干：

```text
DEAM 原始波形
    -> 官方 MERT 预训练编码器
    -> 时间自适应池化到 60 个位置
    -> MLP 回归头
    -> 60 x (Arousal, Valence)
```

默认只读取 Hugging Face 本地缓存，不检查网络。首次使用且缓存为空时，
显式允许下载一次：

```powershell
pip install -r requirements.txt
python train.py --backbone official --allow-download `
  --epochs 20 --batch-size 2 --eval-every 5

# 下载完成后，正常启动不再访问 Hub
python train.py --backbone official --epochs 20 --batch-size 2 --eval-every 5
```

如果连接 Hugging Face 超时，可以在当前 PowerShell 会话中临时使用镜像：

```powershell
$env:HF_ENDPOINT = "https://hf-mirror.com"
python train.py --backbone official --allow-download
```

官方 MERT v1 在 24 kHz 音频上预训练，因此官方后端会把 DEAM 音频重采样到
24 kHz。这一点与本地 16 kHz 预训练 MERT 不同，不能继续沿用 16 kHz 设置，
否则卷积特征与官方权重不匹配。

官方远程代码可能提示 `feature_extractor_cqt requires nnAudio`。当前流程走
原始波形 Conv1D 特征提取，不调用 CQT teacher，因此该提示不影响训练。

在 Windows 上，训练默认使用 2 个 DataLoader worker，验证默认使用 0 个，
并把 OpenBLAS/OpenMP 限制为单线程，避免首次验证时多个 worker 同时预留
大量内存。如果系统内存仍然紧张，可以进一步运行：

```powershell
python train.py --backbone official --num-workers 0 --batch-size 1
```

## 迁移学习设置

默认训练策略：

- 整个训练期间冻结 MERT 主干，将其作为固定音乐特征提取器；
- 回归头学习率为 `1e-4`；
- 主干参数保留在 checkpoint 中，但不会参与参数更新；
- `AdamW(betas=(0.9, 0.95))`、梯度裁剪和 OneCycle 调度。

常用调参方式：

```powershell
# 第 1 个 epoch 只训练回归头，之后联合微调
python train.py --freeze-backbone-epochs 1

# 从第一个 epoch 就联合微调
python train.py --freeze-backbone-epochs 0 --backbone-lr 1e-5

# 使用官方 MERT-v1-330M，回归头维度会自动读取官方配置
python train.py --official-model m-a-p/MERT-v1-330M
```

## 本地预训练接口

原有的 `pretrain.py -> models/mert_pretrained.pt -> train.py` 流程完整保留。
切换到本地后端即可：

```powershell
python pretrain.py --epochs 50 --batch-size 8
python train.py `
  --backbone local `
  --pretrained models/mert_pretrained.pt `
  --epochs 20
```

本地后端继续保持 16 kHz 采样率，并从本地 checkpoint 的 `config` 读取模型
结构和预处理参数。

## Checkpoint 兼容性

新的情感模型 checkpoint 会记录：

- `backbone_type`：`official` 或 `local`；
- `official_model_name`：官方模型名或本地 Hugging Face 目录；
- `config`：输入采样率、回归头维度等结构信息；
- `num_outputs`、`freeze_feature_encoder` 与主干冻结轮数。

`predict.py`、`test.py` 和 Gradio 应用会按 checkpoint 元数据自动重建对应
主干。旧版只包含本地 MERT 的 `models/mert_emotion.pth` 也能根据 state dict
键名自动识别为 `local`，无需手工转换。

恢复训练时，checkpoint 中记录的官方/本地主干来源优先于命令行
`--backbone`，避免误用权重：

```powershell
python train.py --resume models/mert_emotion_last.pth
```

如果恢复时把 `--epochs` 设置得比原 checkpoint 更大，训练器会从已完成步数
重新生成 OneCycle 学习率计划，而不会沿用旧的固定终点。
