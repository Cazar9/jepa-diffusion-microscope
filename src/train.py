"""Training loop, deterministic seeding, and metric logging for ConditionalUNet64."""
import argparse
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from core import rectified_flow_loss
from data import (
    PetFeatureDataset,
    compute_linear_probe,
    compute_rankme,
    extract_and_cache_features,
    extract_and_cache_spatial4_features,
)
from unet import ConditionalUNet64, EMA


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_amp_dtype(amp: str, device: torch.device):
    if device.type != "cuda" or amp == "none":
        return None
    if amp == "bf16":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if amp == "fp16":
        return torch.float16
    raise ValueError(f"Unsupported amp mode: {amp}")


@torch.no_grad()
def evaluate_val_loss(model: torch.nn.Module, val_loader: DataLoader, device: torch.device, amp_dtype) -> float:
    model.eval()
    gen = torch.Generator(device=device).manual_seed(2026)
    total_loss, n_batches = 0.0, 0
    for batch in val_loader:
        x0 = batch["image"].to(device, non_blocking=True)
        emb = batch["emb"].to(device, non_blocking=True)
        b = x0.shape[0]
        t = torch.rand(b, generator=gen, device=device, dtype=x0.dtype)
        x1 = torch.randn(x0.shape, generator=gen, device=device, dtype=x0.dtype)
        xt = (1.0 - t.view(b, 1, 1, 1)) * x0 + t.view(b, 1, 1, 1) * x1
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            v_pred = model(xt, t, emb)
            loss = torch.nn.functional.mse_loss(v_pred, x1 - x0)
        total_loss += float(loss.item())
        n_batches += 1
    model.train()
    return total_loss / max(1, n_batches)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Conditional Flow Decoder on frozen MAE/I-JEPA embeddings.")
    parser.add_argument("--encoder", type=str, required=True, choices=["mae", "ijepa"])
    parser.add_argument("--layer", type=int, default=32, choices=[32, 24])
    parser.add_argument("--cond-mode", type=str, default="global", choices=["global", "spatial4"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=15000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--drop-prob", type=float, default=0.1)
    parser.add_argument("--val-every", type=int, default=1000)
    parser.add_argument("--amp", type=str, default="bf16", choices=["bf16", "fp16", "none"])
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--extract-only", action="store_true")
    args = parser.parse_args()

    if args.cond_mode == "spatial4" and args.layer != 32:
        raise ValueError("--cond-mode spatial4 only supports --layer 32")

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    data_dir = Path(args.data_dir)
    if args.cond_mode == "spatial4":
        extract_and_cache_spatial4_features(args.encoder, data_dir, batch_size=32, device=device.type)
    else:
        extract_and_cache_features(args.encoder, data_dir, batch_size=32, device=device.type)

    train_ds = PetFeatureDataset(data_dir, args.encoder, layer=args.layer, split="train", cond_mode=args.cond_mode)
    test_ds = PetFeatureDataset(data_dir, args.encoder, layer=args.layer, split="test", cond_mode=args.cond_mode)

    if args.extract_only:
        tr_x = train_ds.get_global_standardized(train_ds.train_idx)
        tr_y = train_ds.labels[train_ds.train_idx]
        te_x = test_ds.get_global_standardized(test_ds.test_idx)
        te_y = test_ds.labels[test_ds.test_idx]
        rankme = compute_rankme(te_x)
        probe_acc = compute_linear_probe(tr_x, tr_y, te_x, te_y, device=device.type)
        print(f"[{args.encoder} L{args.layer} {args.cond_mode}] RankMe={rankme:.2f}, 37-Breed Linear Probe={probe_acc:.4f}")
        return

    micro_bs = max(1, args.batch_size // args.grad_accum)
    train_loader = DataLoader(
        train_ds, batch_size=micro_bs, shuffle=True, drop_last=True, num_workers=0, pin_memory=(device.type == "cuda")
    )
    val_loader = DataLoader(
        test_ds, batch_size=64, shuffle=False, drop_last=False, num_workers=0, pin_memory=(device.type == "cuda")
    )

    model = ConditionalUNet64(cond_mode=args.cond_mode).to(device)
    ema = EMA(model, decay=args.ema_decay)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.999))

    def lr_lambda(step: int) -> float:
        if step < args.warmup_steps:
            return float(step + 1) / float(max(1, args.warmup_steps))
        progress = float(step - args.warmup_steps) / float(max(1, args.steps - args.warmup_steps))
        return 0.5 * (1.0 + float(np.cos(np.pi * min(1.0, progress))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    amp_dtype = get_amp_dtype(args.amp, device)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16 and device.type == "cuda"))

    data_iter = iter(train_loader)
    history = {"train_loss": [], "val_loss": []}
    t0 = time.time()
    pbar = tqdm(range(1, args.steps + 1), desc=f"Train {args.encoder} L{args.layer} seed={args.seed}")

    running_loss = 0.0
    for step in pbar:
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(args.grad_accum):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(train_loader)
                batch = next(data_iter)
            x0 = batch["image"].to(device, non_blocking=True)
            emb = batch["emb"].to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                loss = rectified_flow_loss(model, x0, emb, drop_prob=args.drop_prob) / args.grad_accum
            scaler.scale(loss).backward()
            step_loss += float(loss.item())

        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        scheduler.step()
        ema.update(model)

        running_loss += step_loss
        if step % 100 == 0:
            avg_l = running_loss / 100.0
            history["train_loss"].append({"step": step, "loss": avg_l})
            pbar.set_postfix(loss=f"{avg_l:.4f}", lr=f"{scheduler.get_last_lr()[0]:.2e}")
            running_loss = 0.0

        if step % args.val_every == 0 or step == args.steps:
            val_l = evaluate_val_loss(ema.shadow, val_loader, device, amp_dtype)
            history["val_loss"].append({"step": step, "loss": val_l})
            tqdm.write(f"[Step {step}/{args.steps}] val_loss={val_l:.5f}")

    run_tag = f"{args.encoder}_L{args.layer}" if args.cond_mode == "global" else f"{args.encoder}_L{args.layer}_{args.cond_mode}"
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{run_tag}_seed{args.seed}.pt"
    torch.save(
        {
            "ema_state_dict": ema.state_dict(),
            "model_state_dict": model.state_dict(),
            "args": vars(args),
            "final_val_loss": history["val_loss"][-1]["loss"],
            "elapsed_sec": time.time() - t0,
        },
        ckpt_path,
    )

    log_dir = Path(args.results_dir) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{run_tag}_seed{args.seed}_train.json"
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "history": history, "elapsed_sec": time.time() - t0}, f, indent=2)
    print(f"Saved checkpoint: {ckpt_path} and log: {log_path}")


if __name__ == "__main__":
    main()
