"""使用预训练 MERT 主干在 DEAM 上微调动态情感回归。"""

from __future__ import annotations

import argparse
import math
import os
import random
from pathlib import Path

# Windows 的 DataLoader worker 会分别导入 NumPy/OpenBLAS；默认线程池会按
# CPU 核心数预留大量内存。必须在导入 NumPy 前限制，否则多 worker 验证时
# 容易出现 OpenBLAS allocation failed。
for _thread_env in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_thread_env, "1")

import matplotlib
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

matplotlib.use("Agg")

from config import (  # noqa: E402  (matplotlib backend 必须先设置)
    AROUSAL_PATH,
    AUDIO_DIR,
    LABEL_START_TIME,
    MODEL_PATH,
    OFFICIAL_MERT_MODEL,
    OFFICIAL_MERT_SAMPLE_RATE,
    PADTRIM_TIME,
    PRETRAINED_PATH,
    RESULT_DIR,
    SEED,
    VALENCE_PATH,
)
from model import (
    MERTConfig,
    MERTEmotionModel,
    infer_backbone_type,
    load_pretrained_backbone,
)
from utils import DEAMWaveformDataset, read_label_csv, save_loss_plot


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune MERT on DEAM")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument(
        "--backbone",
        choices=("official", "local"),
        default="official",
        help="official: 官方预训练 MERT；local: 本项目 pretrain.py 产出的权重",
    )
    parser.add_argument(
        "--official-model",
        type=str,
        default=OFFICIAL_MERT_MODEL,
        help="Hugging Face 官方 MERT 模型名或本地目录",
    )
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="允许官方 MERT 首次下载；默认只读取本地缓存",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
        help="情感回归头学习率",
    )
    parser.add_argument(
        "--backbone-lr",
        type=float,
        default=None,
        help="预训练 MERT 主干学习率；官方默认 1e-5，本地默认同 --lr",
    )
    parser.add_argument(
        "--freeze-backbone-epochs",
        type=int,
        default=None,
        help="冻结主干的轮数；官方默认整个训练期，本地默认 0",
    )
    parser.add_argument(
        "--freeze-feature-encoder",
        action="store_true",
        help="恢复主干训练时仍冻结 MERT 的卷积特征提取器",
    )
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument(
        "--num-workers",
        type=int,
        default=2,
        help="训练 DataLoader worker 数；Windows 建议 0-2",
    )
    parser.add_argument(
        "--eval-num-workers",
        type=int,
        default=0,
        help="验证 DataLoader worker 数；默认 0 以避免验证时内存翻倍",
    )
    parser.add_argument("--eval-every", type=int, default=5, help="0 表示不做中间评估")
    parser.add_argument(
        "--pretrained",
        type=str,
        default=str(PRETRAINED_PATH),
        help="仅 backbone=local 时使用的本地预训练主干",
    )
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--model-path", type=str, default=str(MODEL_PATH))
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument(
        "--no-grad-checkpoint",
        action="store_true",
        help="关闭 30 秒长序列的 Transformer 梯度检查点",
    )
    return parser.parse_args()


def choose_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def read_downstream_checkpoint(
    path: str | Path,
) -> tuple[dict, MERTConfig, str, str | None]:
    """读取恢复训练所需的配置和主干来源，不重复加载完整 checkpoint。"""

    payload = torch.load(path, map_location="cpu", weights_only=True)
    config = MERTConfig.from_dict(payload["config"])
    backbone_type = payload.get("backbone_type")
    if backbone_type not in {"official", "local"}:
        backbone_type = infer_backbone_type(payload["state_dict"])
    official_model_name = payload.get(
        "official_model_name",
        OFFICIAL_MERT_MODEL if backbone_type == "official" else None,
    )
    return payload, config, backbone_type, official_model_name


def read_local_pretrain_config(path: str | Path) -> MERTConfig:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    return MERTConfig.from_dict(payload["config"])


def save_downstream_model(
    path: str | Path,
    model: MERTEmotionModel,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    freeze_backbone_epochs: int,
    epoch: int,
    best_loss: float,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": model.state_dict(),
        "config": model.config.to_dict(),
        "backbone_type": model.backbone_type,
        "official_model_name": model.official_model_name,
        "num_outputs": model.num_outputs,
        "freeze_feature_encoder": model.freeze_feature_encoder,
        "freeze_backbone_epochs": freeze_backbone_epochs,
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "epoch": epoch,
        "best_loss": best_loss,
    }
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary_path)
    temporary_path.replace(path)


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
    use_amp: bool,
) -> float:
    model.eval()
    total_loss = 0.0
    for waveform, labels in loader:
        waveform = waveform.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.amp.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=use_amp,
        ):
            prediction = model(waveform)
            loss = loss_fn(prediction, labels)
        total_loss += loss.item()
    return total_loss / max(1, len(loader))


def main() -> None:
    args = parse_args()
    if args.epochs <= 0:
        raise ValueError("epochs 必须为正整数")
    if args.batch_size <= 0 or args.grad_accum <= 0:
        raise ValueError("batch_size 和 grad_accum 必须为正整数")
    if args.num_workers < 0 or args.eval_num_workers < 0:
        raise ValueError("num-workers 和 eval-num-workers 不能为负数")
    if args.lr <= 0 or (
        args.backbone_lr is not None and args.backbone_lr <= 0
    ):
        raise ValueError("lr 和 backbone-lr 必须为正数")
    if (
        args.freeze_backbone_epochs is not None
        and args.freeze_backbone_epochs < 0
    ):
        raise ValueError("freeze-backbone-epochs 不能为负数")
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    device = choose_device(args.device)
    use_amp = device.type == "cuda"

    resume_payload = None
    legacy_resume = False
    if args.resume:
        resume_path = Path(args.resume)
        if not resume_path.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
        (
            resume_payload,
            config,
            backbone_type,
            official_model_name,
        ) = read_downstream_checkpoint(resume_path)
        legacy_resume = "backbone_type" not in resume_payload
        print(
            f"Resuming {backbone_type} MERT checkpoint: {resume_path}"
        )
    elif args.backbone == "official":
        config = MERTConfig(sample_rate=OFFICIAL_MERT_SAMPLE_RATE)
        backbone_type = "official"
        official_model_name = args.official_model
    else:
        backbone_type = "local"
        official_model_name = None
        pretrained_path = Path(args.pretrained)
        if pretrained_path.exists():
            config = read_local_pretrain_config(pretrained_path)
        else:
            config = MERTConfig()
            print(
                f"[warn] Local pretrained backbone not found: {pretrained_path}; "
                "training the local MERT from random initialization."
            )

    default_backbone_lr = 1e-5 if backbone_type == "official" else args.lr
    backbone_lr = (
        args.backbone_lr
        if args.backbone_lr is not None
        else default_backbone_lr
    )
    # 官方 MERT 默认作为固定特征提取器，只训练下游回归头。
    default_freeze_epochs = args.epochs if backbone_type == "official" else 0
    if args.freeze_backbone_epochs is not None:
        freeze_backbone_epochs = args.freeze_backbone_epochs
    elif resume_payload:
        freeze_backbone_epochs = int(
            resume_payload.get("freeze_backbone_epochs", default_freeze_epochs)
        )
    else:
        freeze_backbone_epochs = default_freeze_epochs

    labels = read_label_csv(AROUSAL_PATH, VALENCE_PATH)
    audio_paths = [
        path
        for path in sorted(AUDIO_DIR.glob("*.mp3"))
        if path.stem.isdigit() and int(path.stem) in labels
    ]
    random.shuffle(audio_paths)
    split_index = int(len(audio_paths) * 0.8)
    train_paths = audio_paths[:split_index]
    validation_paths = audio_paths[split_index:]

    train_dataset = DEAMWaveformDataset(
        train_paths,
        labels,
        sample_rate=config.sample_rate,
        start_time=LABEL_START_TIME,
        duration=PADTRIM_TIME,
    )
    validation_dataset = DEAMWaveformDataset(
        validation_paths,
        labels,
        sample_rate=config.sample_rate,
        start_time=LABEL_START_TIME,
        duration=PADTRIM_TIME,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=len(train_dataset) > args.batch_size,
        persistent_workers=args.num_workers > 0,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.eval_num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.eval_num_workers > 0,
    )

    freeze_feature_encoder = bool(
        resume_payload.get("freeze_feature_encoder", args.freeze_feature_encoder)
        if resume_payload
        else args.freeze_feature_encoder
    )
    model = MERTEmotionModel(
        config,
        num_outputs=int(
            resume_payload.get("num_outputs", 60) if resume_payload else 60
        ),
        backbone_type=backbone_type,
        official_model_name=official_model_name or OFFICIAL_MERT_MODEL,
        freeze_feature_encoder=freeze_feature_encoder,
        allow_download=args.allow_download,
    ).to(device)
    backbone_stays_frozen = freeze_backbone_epochs >= args.epochs
    if (
        not args.no_grad_checkpoint
        and device.type == "cuda"
        and not backbone_stays_frozen
    ):
        model.enable_gradient_checkpointing(True)
    if (
        not args.resume
        and backbone_type == "local"
        and Path(args.pretrained).exists()
    ):
        load_pretrained_backbone(
            model.backbone,
            args.pretrained,
            map_location=device,
        )
        print(f"Loaded local MERT backbone: {args.pretrained}")

    if (
        backbone_type == "official"
        and model.backbone.sample_rate != model.config.sample_rate
    ):
        raise ValueError(
            "官方 MERT 的采样率与训练配置不一致："
            f"model={model.backbone.sample_rate}, config={model.config.sample_rate}"
        )

    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(f"Device: {device}")
    print(
        f"Backbone: {backbone_type}"
        + (
            f" ({official_model_name})"
            if backbone_type == "official"
            else ""
        )
    )
    print(
        f"Input sample rate: {model.config.sample_rate} Hz; "
        f"backbone lr={backbone_lr:g}, head lr={args.lr:g}"
    )
    print(f"MERT emotion model parameters: {parameter_count / 1e6:.2f}M")
    print(
        f"Train: {len(train_dataset)}, Validation: {len(validation_dataset)}, "
        f"eval every {args.eval_every or 'disabled'} epoch(s)"
    )

    loss_fn = nn.MSELoss()
    if legacy_resume:
        # 旧 checkpoint 只有一个参数组，继续沿用，避免优化器状态不兼容。
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=args.lr,
            betas=(0.9, 0.95),
            weight_decay=args.weight_decay,
        )
    else:
        backbone_parameters = list(model.backbone.parameters())
        backbone_parameter_ids = {id(parameter) for parameter in backbone_parameters}
        head_parameters = [
            parameter
            for parameter in model.parameters()
            if id(parameter) not in backbone_parameter_ids
        ]
        optimizer = torch.optim.AdamW(
            [
                {"params": backbone_parameters, "lr": backbone_lr},
                {"params": head_parameters, "lr": args.lr},
            ],
            betas=(0.9, 0.95),
            weight_decay=args.weight_decay,
        )
    steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
    total_steps = max(1, steps_per_epoch * args.epochs)
    scheduler_max_lr = (
        args.lr if legacy_resume else [backbone_lr, args.lr]
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=scheduler_max_lr,
        total_steps=total_steps,
        pct_start=0.05,
        anneal_strategy="cos",
    )
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    start_epoch = 0
    best_loss = float("inf")
    train_losses = []
    validation_losses = []
    validation_epochs = []
    if args.resume:
        model.load_state_dict(resume_payload["state_dict"])
        optimizer.load_state_dict(resume_payload["optimizer"])
        scaler.load_state_dict(resume_payload["scaler"])
        start_epoch = int(resume_payload["epoch"])
        best_loss = float(resume_payload.get("best_loss", best_loss))
        if start_epoch >= args.epochs:
            raise ValueError(
                f"checkpoint 已完成 epoch {start_epoch}；"
                f"--epochs 必须大于 {start_epoch} 才能继续训练。"
            )

        saved_scheduler = resume_payload["scheduler"]
        saved_total_steps = int(saved_scheduler.get("total_steps", 0))
        resume_step = start_epoch * steps_per_epoch
        if saved_total_steps and saved_total_steps != total_steps:
            if resume_step >= total_steps:
                raise ValueError(
                    "新的训练总步数小于 checkpoint 已完成步数："
                    f"{total_steps} < {resume_step}"
                )
            # 延长训练时不能沿用旧 OneCycle 的固定终点，否则下一次
            # scheduler.step() 会超过旧 total_steps。从当前已完成步数接续
            # 一条覆盖新终点的新余弦计划。
            scheduler = torch.optim.lr_scheduler.OneCycleLR(
                optimizer,
                max_lr=scheduler_max_lr,
                total_steps=total_steps,
                pct_start=0.05,
                anneal_strategy="cos",
                last_epoch=max(0, resume_step) - 1,
            )
            print(
                f"Rescheduled OneCycleLR: {saved_total_steps} -> "
                f"{total_steps} steps"
            )
        else:
            scheduler.load_state_dict(saved_scheduler)
        print(f"Resumed downstream training at epoch {start_epoch}")

    model_path = Path(args.model_path)
    last_model_path = model_path.with_name(model_path.stem + "_last" + model_path.suffix)
    num_batches = len(train_loader)

    for epoch in range(start_epoch, args.epochs):
        backbone_frozen = epoch < freeze_backbone_epochs
        model.set_backbone_trainable(not backbone_frozen)
        model.train()
        if backbone_frozen:
            # 冻结阶段把主干保持为 eval，使 Dropout 不改变官方预训练表示。
            model.backbone.eval()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        skipped_optimizer_steps = 0
        progress = tqdm(
            train_loader,
            desc=f"epoch {epoch + 1}/{args.epochs}",
            unit="batch",
        )
        for batch_index, (waveform, targets) in enumerate(progress):
            waveform = waveform.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            with torch.amp.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=use_amp,
            ):
                prediction = model(waveform)
                loss = loss_fn(prediction, targets)

            group_start = (batch_index // args.grad_accum) * args.grad_accum
            group_size = min(args.grad_accum, num_batches - group_start)
            scaler.scale(loss / group_size).backward()
            running_loss += loss.item()

            group_end = min(group_start + args.grad_accum, num_batches)
            if batch_index + 1 == group_end:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scale_before_step = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                # AMP 遇到 inf/NaN 时会跳过 optimizer.step()。此时如果不
                # 同步跳过 scheduler.step()，学习率会领先于真实优化步数。
                optimizer_stepped = scaler.get_scale() >= scale_before_step
                if optimizer_stepped:
                    scheduler.step()
                else:
                    skipped_optimizer_steps += 1
                progress.set_postfix(
                    loss=f"{running_loss / (batch_index + 1):.4f}",
                    skipped=skipped_optimizer_steps,
                    amp_scale=f"{scaler.get_scale():.0f}",
                )

        epoch_train_loss = running_loss / max(1, num_batches)
        train_losses.append(epoch_train_loss)
        should_evaluate = (
            args.eval_every > 0
            and (
                (epoch + 1) % args.eval_every == 0
                or epoch + 1 == args.epochs
            )
        )
        validation_loss = None
        if should_evaluate:
            validation_loss = evaluate(
                model,
                validation_loader,
                loss_fn,
                device,
                use_amp,
            )
            validation_losses.append(validation_loss)
            validation_epochs.append(epoch + 1)

        print(
            f"Epoch {epoch + 1} | train={epoch_train_loss:.5f} | "
            f"validation={validation_loss if validation_loss is not None else '-'} | "
            f"skipped AMP steps={skipped_optimizer_steps}"
        )
        improved = validation_loss is not None and validation_loss < best_loss
        if improved:
            best_loss = validation_loss
        save_downstream_model(
            last_model_path,
            model,
            optimizer,
            scheduler,
            scaler,
            freeze_backbone_epochs,
            epoch + 1,
            best_loss,
        )
        if improved:
            save_downstream_model(
                model_path,
                model,
                optimizer,
                scheduler,
                scaler,
                freeze_backbone_epochs,
                epoch + 1,
                best_loss,
            )
            print(f"Saved best model: {model_path} (validation={best_loss:.5f})")

    if args.eval_every == 0:
        # 不做额外验证时，最后模型直接作为可部署模型。
        best_loss = epoch_train_loss
        save_downstream_model(
            model_path,
            model,
            optimizer,
            scheduler,
            scaler,
            freeze_backbone_epochs,
            args.epochs,
            best_loss,
        )

    save_loss_plot(
        train_losses,
        validation_losses,
        validation_epochs,
        RESULT_DIR / "mert_training_curves.png",
    )
    print(f"Training complete. Best validation loss: {best_loss:.5f}")


if __name__ == "__main__":
    main()
