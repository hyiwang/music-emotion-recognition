"""MERT 自监督预训练入口。

预训练不读取情感标签，也不在每轮执行验证集评估。每个 epoch 只记录训练
损失并保存可恢复 checkpoint，最后导出可被 train.py 加载的 MERT 主干。

典型运行：
    python pretrain.py --epochs 50 --batch-size 16

首次运行会从训练音频随机采样帧，拟合一个冻结的 RVQ-KMeans 声学教师。
之后复用 models/rvq_teacher.pt，不再重复拟合。
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from config import (
    AUDIO_DIR,
    MODEL_DIR,
    PRETRAIN_CHECKPOINT_PATH,
    PRETRAIN_CROP_SECONDS,
    PRETRAINED_PATH,
    RVQ_TEACHER_PATH,
    SEED,
)
from model import (
    MERTConfig,
    MERTForPretraining,
    conv_output_length,
    generate_span_mask,
)
from teachers import (
    CQTTeacher,
    EnCodecTeacher,
    RVQKMeansTeacher,
    load_teacher,
    save_teacher,
)
from utils import DEAMPretrainDataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MERT self-supervised pre-training")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--crop-seconds", type=float, default=PRETRAIN_CROP_SECONDS)
    parser.add_argument("--mask-spans", type=int, default=2)
    parser.add_argument("--mask-span-length", type=int, default=10)
    parser.add_argument("--mixup-prob", type=float, default=0.5)
    parser.add_argument("--teacher-samples", type=int, default=32)
    parser.add_argument("--teacher-iterations", type=int, default=6)
    parser.add_argument(
        "--acoustic-teacher",
        choices=("rvq", "encodec"),
        default="rvq",
        help="rvq 为本地 RVQ-KMeans；encodec 为论文正式 RVQ-VAE",
    )
    parser.add_argument(
        "--encodec-model",
        type=str,
        default="encodec_24khz",
        help="encodec 的模型名或本地 checkpoint 路径",
    )
    parser.add_argument("--acoustic-weight", type=float, default=1.0)
    parser.add_argument("--cqt-weight", type=float, default=1.0)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--checkpoint-steps", type=int, default=500)
    parser.add_argument("--max-steps", type=int, default=0, help="0 表示训练完整 epochs")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument(
        "--no-grad-checkpoint",
        action="store_true",
        help="关闭 Transformer 梯度检查点以换取更快速度",
    )
    parser.add_argument("--teacher-path", type=str, default=str(RVQ_TEACHER_PATH))
    parser.add_argument(
        "--checkpoint-path",
        type=str,
        default=str(PRETRAIN_CHECKPOINT_PATH),
    )
    parser.add_argument("--output", type=str, default=str(PRETRAINED_PATH))
    parser.add_argument(
        "--device", type=str, default="auto", help="auto / cuda / cpu"
    )
    return parser.parse_args()


def choose_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def align_tokens(
    tokens: torch.Tensor,
    target_length: int,
) -> torch.Tensor:
    """把教师 token (B, K, T_teacher) 对齐到 student 的 token 长度。"""

    if tokens.shape[-1] == target_length:
        return tokens
    return F.interpolate(
        tokens.float(),
        size=target_length,
        mode="nearest",
    ).long()


def align_cqt(
    cqt: torch.Tensor,
    target_length: int,
) -> torch.Tensor:
    """线性对齐 CQT 时间轴；频点维度保持不变。"""

    if cqt.shape[1] == target_length:
        return cqt
    return F.interpolate(
        cqt.transpose(1, 2),
        size=target_length,
        mode="linear",
        align_corners=False,
    ).transpose(1, 2)


@torch.no_grad()
def in_batch_mixup(
    waveform: torch.Tensor,
    probability: float,
    min_ratio: float = 0.05,
    max_ratio: float = 0.25,
) -> torch.Tensor:
    """把同 batch 其他样本的短片段叠加到随机位置。

    这是论文附录 A.1 的 in-batch noise mixup。CQT 与 RVQ 目标仍由 clean
    音频产生，因此模型需要从混入噪声后的输入恢复原始音乐信息。
    """

    if probability <= 0:
        return waveform
    mixed = waveform.clone()
    donors = torch.roll(waveform, shifts=1, dims=0)
    batch_size, _, num_samples = waveform.shape
    for row in range(batch_size):
        if torch.rand(1, device=waveform.device).item() >= probability:
            continue
        ratio = min_ratio + (max_ratio - min_ratio) * torch.rand(1).item()
        segment_length = max(1, int(num_samples * ratio))
        donor_start = int(
            torch.randint(num_samples - segment_length + 1, (1,)).item()
        )
        target_start = int(
            torch.randint(num_samples - segment_length + 1, (1,)).item()
        )
        gain = 0.1 + 0.4 * torch.rand(1).item()
        mixed[
            row,
            :,
            target_start : target_start + segment_length,
        ] += gain * donors[
            row,
            :,
            donor_start : donor_start + segment_length,
        ]
    return mixed.clamp(-1.0, 1.0)


@torch.no_grad()
def build_or_load_teacher(
    config: MERTConfig,
    audio_paths,
    path: str | Path,
    device: torch.device,
    sample_files: int,
    iterations: int,
    teacher_kind: str = "rvq",
    encodec_model: str = "encodec_24khz",
) -> RVQKMeansTeacher | EnCodecTeacher:
    if teacher_kind == "encodec":
        print(f"Loading EnCodec acoustic teacher: {encodec_model}")
        return EnCodecTeacher(config, encodec_model).to(device).eval()

    path = Path(path)
    if path.exists():
        print(f"Loading RVQ acoustic teacher: {path}")
        return load_teacher(config, path, map_location=device).to(device).eval()

    print("Fitting RVQ acoustic teacher (one-time, no labels used)...")
    teacher = RVQKMeansTeacher(config).to(device)
    dataset = DEAMPretrainDataset(
        audio_paths,
        sample_rate=config.sample_rate,
        crop_seconds=math.ceil(
            config.teacher_hop_length * 250 / config.sample_rate
        ),
    )
    count = min(max(1, sample_files), len(dataset))
    indices = torch.randperm(len(dataset))[:count].tolist()
    features = []
    for index in tqdm(indices, desc="teacher frames", unit="clip"):
        waveform = dataset[index].unsqueeze(0).to(device)
        features.append(teacher.extract_features(waveform).reshape(-1, config.acoustic_feature_dim))
    teacher.fit(torch.cat(features, dim=0), iterations=iterations)
    save_teacher(teacher, path)
    print(f"Saved RVQ acoustic teacher: {path}")
    return teacher.eval()


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    config: MERTConfig,
    epoch: int,
    global_step: int,
    epoch_loss: float,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "config": config.to_dict(),
        "epoch": epoch,
        "global_step": global_step,
        "epoch_loss": epoch_loss,
        "torch_rng_state": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        payload["cuda_rng_state"] = torch.cuda.get_rng_state_all()
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary_path)
    temporary_path.replace(path)


def save_backbone(
    path: str | Path,
    model: MERTForPretraining,
    config: MERTConfig,
    global_step: int,
    loss: float,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": model.backbone.state_dict(),
        "config": config.to_dict(),
        "global_step": global_step,
        "pretrain_loss": loss,
    }
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary_path)
    temporary_path.replace(path)


def make_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_ratio: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    warmup_steps = max(1, int(total_steps * warmup_ratio))

    def schedule(step: int) -> float:
        if step < warmup_steps:
            return max(1e-3, step / warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.01, 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0))))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)


def main() -> None:
    args = parse_args()
    if args.epochs <= 0:
        raise ValueError("epochs 必须为正整数")
    if args.batch_size <= 0 or args.grad_accum <= 0:
        raise ValueError("batch_size 和 grad_accum 必须为正整数")
    if args.lr <= 0:
        raise ValueError("lr 必须为正数")
    if not 0.0 <= args.mixup_prob <= 1.0:
        raise ValueError("mixup_prob 必须在 [0, 1] 内")
    if args.mask_spans <= 0 or args.mask_span_length <= 0:
        raise ValueError("mask_spans 和 mask_span_length 必须为正整数")
    if args.log_every <= 0:
        raise ValueError("log_every 必须为正整数")
    if args.teacher_samples <= 0 or args.teacher_iterations <= 0:
        raise ValueError("teacher_samples 和 teacher_iterations 必须为正整数")
    seed_everything()
    device = choose_device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    audio_paths = sorted(AUDIO_DIR.glob("*.mp3"))
    if not audio_paths:
        raise FileNotFoundError(f"No mp3 files found in {AUDIO_DIR}")

    config = MERTConfig()
    if args.crop_seconds <= 0:
        raise ValueError("crop_seconds 必须为正数")
    dataset = DEAMPretrainDataset(
        audio_paths,
        sample_rate=config.sample_rate,
        crop_seconds=args.crop_seconds,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=len(dataset) > args.batch_size,
        persistent_workers=args.num_workers > 0,
    )
    steps_per_epoch = math.ceil(len(loader) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    if args.max_steps > 0:
        total_steps = min(total_steps, args.max_steps)

    teacher = build_or_load_teacher(
        config=config,
        audio_paths=audio_paths,
        path=args.teacher_path,
        device=device,
        sample_files=args.teacher_samples,
        iterations=args.teacher_iterations,
        teacher_kind=args.acoustic_teacher,
        encodec_model=args.encodec_model,
    )
    cqt_teacher = CQTTeacher(config).to(device).eval()

    model = MERTForPretraining(config).to(device)
    if device.type == "cuda" and not args.no_grad_checkpoint:
        model.backbone.enable_gradient_checkpointing(True)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(f"Device: {device}")
    print(f"MERT parameters: {parameter_count / 1e6:.2f}M")
    print(f"Steps/epoch: {steps_per_epoch}, total optimizer steps: {total_steps}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=args.weight_decay,
    )
    scheduler = make_scheduler(optimizer, total_steps, args.warmup_ratio)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    start_epoch = 0
    completed_epoch = 0
    global_step = 0
    last_loss = float("nan")
    checkpoint_path = Path(args.checkpoint_path)
    resume_path = Path(args.resume) if args.resume else checkpoint_path
    if args.resume and not resume_path.exists():
        raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
    if args.resume:
        checkpoint = torch.load(
            resume_path,
            map_location=device,
            weights_only=True,
        )
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        start_epoch = int(checkpoint["epoch"])
        completed_epoch = start_epoch
        global_step = int(checkpoint["global_step"])
        last_loss = float(checkpoint.get("epoch_loss", float("nan")))
        if "torch_rng_state" in checkpoint:
            torch.set_rng_state(checkpoint["torch_rng_state"])
        if torch.cuda.is_available() and "cuda_rng_state" in checkpoint:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state"])
        print(
            f"Resumed from {resume_path} at epoch {start_epoch}, "
            f"step {global_step}"
        )

    stop_training = False
    try:
        for epoch in range(start_epoch, args.epochs):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            running_loss = 0.0
            running_acoustic = 0.0
            running_cqt = 0.0
            logged_batches = 0
            skipped_optimizer_steps = 0
            num_batches = len(loader)

            progress = tqdm(
                loader,
                desc=f"epoch {epoch + 1}/{args.epochs}",
                unit="batch",
            )
            for batch_index, clean_waveform in enumerate(progress):
                clean_waveform = clean_waveform.to(device, non_blocking=True)
                mixed_waveform = in_batch_mixup(
                    clean_waveform,
                    probability=args.mixup_prob,
                )

                with torch.no_grad():
                    acoustic_target_raw = teacher(clean_waveform)
                    cqt_target_raw = cqt_teacher(clean_waveform)

                with torch.amp.autocast(
                    device_type=device.type,
                    dtype=torch.float16,
                    enabled=use_amp,
                ):
                    sequence_length = conv_output_length(
                        mixed_waveform.shape[-1], config
                    )
                    mask = generate_span_mask(
                        batch_size=mixed_waveform.shape[0],
                        sequence_length=sequence_length,
                        num_spans=args.mask_spans,
                        span_length=args.mask_span_length,
                        device=device,
                    )
                    _, acoustic_logits, cqt_prediction = model(
                        mixed_waveform,
                        mask=mask,
                    )

                    acoustic_target = align_tokens(
                        acoustic_target_raw, sequence_length
                    )
                    cqt_target = align_cqt(cqt_target_raw, sequence_length)

                    acoustic_loss = acoustic_logits.new_zeros(())
                    for codebook_index in range(config.acoustic_num_codebooks):
                        acoustic_loss = acoustic_loss + F.cross_entropy(
                            acoustic_logits[:, :, codebook_index, :][mask],
                            acoustic_target[:, codebook_index, :][mask],
                        )
                    acoustic_loss = acoustic_loss / config.acoustic_num_codebooks
                    cqt_loss = F.mse_loss(
                        cqt_prediction[mask],
                        cqt_target[mask],
                    )
                    loss = (
                        args.acoustic_weight * acoustic_loss
                        + args.cqt_weight * cqt_loss
                    )

                group_start = (batch_index // args.grad_accum) * args.grad_accum
                group_size = min(args.grad_accum, num_batches - group_start)
                scaler.scale(loss / group_size).backward()

                running_loss += loss.item()
                running_acoustic += acoustic_loss.item()
                running_cqt += cqt_loss.item()
                logged_batches += 1

                group_end = min(group_start + args.grad_accum, num_batches)
                if batch_index + 1 == group_end:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), args.grad_clip
                    )
                    scale_before_step = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    # GradScaler 在梯度溢出时会跳过 optimizer.step()；
                    # 调度器也必须跳过这一步，保持两者进度一致。
                    optimizer_stepped = scaler.get_scale() >= scale_before_step
                    if optimizer_stepped:
                        scheduler.step()
                        global_step += 1

                        if global_step % args.log_every == 0:
                            progress.set_postfix(
                                loss=f"{running_loss / logged_batches:.4f}",
                                acoustic=f"{running_acoustic / logged_batches:.4f}",
                                cqt=f"{running_cqt / logged_batches:.4f}",
                                step=global_step,
                            )
                        if (
                            args.checkpoint_steps > 0
                            and global_step % args.checkpoint_steps == 0
                        ):
                            save_checkpoint(
                                checkpoint_path,
                                model,
                                optimizer,
                                scheduler,
                                scaler,
                                config,
                                epoch,
                                global_step,
                                running_loss / logged_batches,
                            )
                        if args.max_steps > 0 and global_step >= args.max_steps:
                            stop_training = True
                            break
                    else:
                        skipped_optimizer_steps += 1

            last_loss = running_loss / max(1, logged_batches)
            print(
                f"Epoch {epoch + 1} | loss={last_loss:.4f} | "
                f"acoustic={running_acoustic / max(1, logged_batches):.4f} | "
                f"cqt={running_cqt / max(1, logged_batches):.4f} | "
                f"step={global_step} | skipped_amp={skipped_optimizer_steps}"
            )
            if stop_training:
                print(f"Stopped after {global_step} optimizer steps (max_steps).")
                break

            save_checkpoint(
                checkpoint_path,
                model,
                optimizer,
                scheduler,
                scaler,
                config,
                epoch + 1,
                global_step,
                last_loss,
            )
            completed_epoch = epoch + 1
    except KeyboardInterrupt:
        print("Interrupted; saving resumable checkpoint...", file=sys.stderr)
    finally:
        save_checkpoint(
            checkpoint_path,
            model,
            optimizer,
            scheduler,
            scaler,
            config,
            completed_epoch,
            global_step,
            last_loss,
        )
        save_backbone(args.output, model, config, global_step, last_loss)
        print(f"Saved MERT backbone: {Path(args.output)}")
        print(f"Resumable checkpoint: {checkpoint_path}")


if __name__ == "__main__":
    main()
