"""Evaluation and automated figure/table generation for the JEPA Diffusion Microscope."""
import argparse
import csv
import json
from pathlib import Path
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import Dinov2Model

from core import fft_band_decompose, retained_information, sample_microscope_trajectory
from data import IMAGENET_MEAN, IMAGENET_STD, PetFeatureDataset, compute_linear_probe, compute_rankme
from unet import ConditionalUNet64


def select_stratified_eval_indices(labels: torch.Tensor, n_eval: int, seed: int = 42) -> list[int]:
    rng = random.Random(seed)
    by_cls: dict[int, list[int]] = {}
    for i, y in enumerate(labels.tolist()):
        by_cls.setdefault(int(y), []).append(i)
    for idxs in by_cls.values():
        rng.shuffle(idxs)
    classes = sorted(by_cls.keys())
    rng.shuffle(classes)

    selected = []
    pos = {c: 0 for c in classes}
    while len(selected) < min(n_eval, len(labels)):
        added = False
        for c in classes:
            if pos[c] < len(by_cls[c]):
                selected.append(by_cls[c][pos[c]])
                pos[c] += 1
                added = True
                if len(selected) >= n_eval:
                    break
        if not added:
            break
    return selected


def compute_psnr(pred01: torch.Tensor, target01: torch.Tensor) -> float:
    """Mean PSNR across [N, K, C, H, W] predictions against [N, 1, C, H, W] targets in [0, 1]."""
    mse = (pred01 - target01).pow(2).mean(dim=(-3, -2, -1)).clamp_min(1e-10)
    psnr = 10.0 * torch.log10(1.0 / mse)
    return float(psnr.mean().item())


def _gaussian_window(window_size: int = 11, sigma: float = 1.5, channels: int = 3) -> torch.Tensor:
    coords = torch.arange(window_size, dtype=torch.float32) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    win2d = g[:, None] * g[None, :]
    return win2d.expand(channels, 1, window_size, window_size).contiguous()


def compute_ssim(pred01: torch.Tensor, target01: torch.Tensor) -> float:
    """Mean SSIM across [N, K, C, H, W] predictions against [N, 1, C, H, W] targets in [0, 1]."""
    n, k, c, h, w = pred01.shape
    x = pred01.reshape(n * k, c, h, w).float()
    y = target01.expand(n, k, c, h, w).reshape(n * k, c, h, w).float()
    win = _gaussian_window(11, 1.5, c).to(x.device)
    pad = 5
    mu_x = F.conv2d(x, win, padding=pad, groups=c)
    mu_y = F.conv2d(y, win, padding=pad, groups=c)
    mu_xx, mu_yy, mu_xy = mu_x * mu_x, mu_y * mu_y, mu_x * mu_y
    sig_xx = F.conv2d(x * x, win, padding=pad, groups=c) - mu_xx
    sig_yy = F.conv2d(y * y, win, padding=pad, groups=c) - mu_yy
    sig_xy = F.conv2d(x * y, win, padding=pad, groups=c) - mu_xy
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim_map = ((2 * mu_xy + c1) * (2 * sig_xy + c2)) / ((mu_xx + mu_yy + c1) * (sig_xx + sig_yy + c2))
    return float(ssim_map.mean().item())


@torch.no_grad()
def compute_dinov2_semantic_metrics(
    dino: Dinov2Model,
    gen01: torch.Tensor,
    gt01: torch.Tensor,
    device: torch.device,
    batch_size: int = 64,
) -> tuple[float, float]:
    """Compute DINOv2-Small CLS cosine similarity vs GT and pairwise across K samples."""
    mean = IMAGENET_MEAN.to(device)
    std = IMAGENET_STD.to(device)

    def embed(imgs01: torch.Tensor) -> torch.Tensor:
        feats = []
        for s in range(0, imgs01.shape[0], batch_size):
            b_img = imgs01[s : s + batch_size].to(device, dtype=torch.float32)
            b_img = F.interpolate(b_img, size=(224, 224), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
            b_img = (b_img - mean) / std
            out = dino(pixel_values=b_img)
            cls_tok = F.normalize(out.last_hidden_state[:, 0, :].float(), dim=-1)
            feats.append(cls_tok.cpu())
        return torch.cat(feats, dim=0)

    n, k = gen01.shape[0], gen01.shape[1]
    gt_feats = embed(gt01)                                              # [N, D]
    gen_feats = embed(gen01.reshape(n * k, *gen01.shape[2:])).reshape(n, k, -1)  # [N, K, D]

    sem_gt = float((gen_feats * gt_feats[:, None, :]).sum(dim=-1).mean().item())
    sim_mat = torch.bmm(gen_feats, gen_feats.transpose(1, 2))           # [N, K, K]
    eye = torch.eye(k, dtype=torch.bool).unsqueeze(0)
    sem_pair = float(sim_mat.masked_select(~eye).mean().item())
    return sem_gt, sem_pair


@torch.no_grad()
def run_batched_trajectories(
    model: ConditionalUNet64,
    z_bank: torch.Tensor,
    cond: torch.Tensor | None,
    steps: int,
    cfg_scale: float,
    probe_steps: tuple[int, ...],
    batch_size: int,
    device: torch.device,
    amp_dtype,
) -> dict[float, torch.Tensor]:
    """Run sample_microscope_trajectory in batches; return CPU float16 snapshots [N, K, C, H, W]."""
    n, k, c, h, w = z_bank.shape
    flat_z = z_bank.reshape(n * k, c, h, w)
    if cond is None:
        flat_c = None
    else:
        expand_dims = (n, k, *cond.shape[1:])
        flat_c = cond.unsqueeze(1).expand(expand_dims).reshape(n * k, *cond.shape[1:])

    accum: dict[float, list[torch.Tensor]] = {}
    for s in range(0, n * k, batch_size):
        bz = flat_z[s : s + batch_size].to(device)
        bc = None if flat_c is None else flat_c[s : s + batch_size].to(device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            _, snaps = sample_microscope_trajectory(
                model, bz, bc, steps=steps, cfg_scale=cfg_scale, probe_steps=probe_steps
            )
        for t_val, tensor in snaps.items():
            accum.setdefault(t_val, []).append(tensor.cpu().to(torch.float16))

    return {t_val: torch.cat(chunks, dim=0).reshape(n, k, c, h, w) for t_val, chunks in accum.items()}


def evaluate_single_run(
    encoder_name: str,
    layer: int,
    seed: int,
    ckpt_path: Path,
    eval_imgs: torch.Tensor,
    eval_embs: torch.Tensor,
    eval_masks: torch.Tensor,
    z_cond: torch.Tensor,
    z_uncond: torch.Tensor,
    dino: Dinov2Model,
    intrinsic: dict[str, float],
    args,
    device: torch.device,
    amp_dtype,
) -> tuple[dict, dict | None]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model = ConditionalUNet64(cond_mode=args.cond_mode).to(device).eval()
    model.load_state_dict(ckpt["ema_state_dict"])

    probe_steps = tuple(range(0, args.steps, max(1, args.steps // 10)))
    snaps_cond = run_batched_trajectories(
        model, z_cond, eval_embs, args.steps, args.cfg_scale, probe_steps, args.eval_batch_size, device, amp_dtype
    )
    snaps_uncond = run_batched_trajectories(
        model, z_uncond, None, args.steps, 1.0, probe_steps, args.eval_batch_size, device, amp_dtype
    )

    fg_mask = (eval_masks == 1)[:, None, :, :]                            # [N, 1, H, W]
    bg_mask = (eval_masks == 2)[:, None, :, :]                            # [N, 1, H, W]
    t_values = sorted(snaps_cond.keys(), reverse=True)

    curves = {k: [] for k in ("t", "R_all", "R_low", "R_mid", "R_high", "R_fg", "R_bg", "fg_bg_ratio")}
    for t_val in t_values:
        xc = snaps_cond[t_val]
        xu = snaps_uncond[t_val]
        r_all = retained_information(xc, xu)
        r_fg = retained_information(xc, xu, mask=fg_mask)
        r_bg = retained_information(xc, xu, mask=bg_mask)

        bands_c = fft_band_decompose(xc)
        bands_u = fft_band_decompose(xu)
        r_low = retained_information(bands_c["low"], bands_u["low"])
        r_mid = retained_information(bands_c["mid"], bands_u["mid"])
        r_high = retained_information(bands_c["high"], bands_u["high"])

        curves["t"].append(t_val)
        curves["R_all"].append(r_all)
        curves["R_low"].append(r_low)
        curves["R_mid"].append(r_mid)
        curves["R_high"].append(r_high)
        curves["R_fg"].append(r_fg)
        curves["R_bg"].append(r_bg)
        curves["fg_bg_ratio"].append(r_fg / max(1e-4, r_bg))

    gen01 = ((snaps_cond[0.0].float() + 1.0) * 0.5).clamp(0.0, 1.0)
    gt01 = ((eval_imgs.float() + 1.0) * 0.5).clamp(0.0, 1.0)
    sem_gt, sem_pair = compute_dinov2_semantic_metrics(dino, gen01, gt01, device)
    psnr = compute_psnr(gen01, gt01[:, None])
    ssim = compute_ssim(gen01, gt01[:, None])

    summary = {
        **intrinsic,
        "sem_gt": sem_gt,
        "sem_pair": sem_pair,
        "psnr": psnr,
        "ssim": ssim,
        "R_all_0": curves["R_all"][-1],
        "R_low_0": curves["R_low"][-1],
        "R_mid_0": curves["R_mid"][-1],
        "R_high_0": curves["R_high"][-1],
        "freq_drop": curves["R_low"][-1] - curves["R_high"][-1],
        "R_fg_0": curves["R_fg"][-1],
        "R_bg_0": curves["R_bg"][-1],
        "fg_bg_ratio_0": curves["fg_bg_ratio"][-1],
        "val_loss": float(ckpt.get("final_val_loss", float("nan"))),
    }

    visuals = None
    if seed == args.seeds[0]:
        vis_t = [t for t in (0.9, 0.7, 0.5, 0.3, 0.0) if any(abs(t - tv) < 1e-3 for tv in t_values)]
        traj = {}
        for target_t in vis_t:
            best_t = min(t_values, key=lambda tv: abs(tv - target_t))
            traj[round(target_t, 2)] = ((snaps_cond[best_t][:4, 0].float() + 1.0) * 0.5).clamp(0.0, 1.0)
        visuals = {
            "samples_4": gen01[:4, :4],                                 # [4, 4, 3, 64, 64]
            "std_map": gen01[:4].std(dim=1).mean(dim=1),                # [4, 64, 64]
            "traj": traj,
        }

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {"summary": summary, "curves": curves}, visuals


def aggregate_encoder_runs(runs: list[dict]) -> dict:
    keys = list(runs[0]["summary"].keys())
    agg_summary = {}
    for k in keys:
        vals = np.array([r["summary"][k] for r in runs], dtype=np.float64)
        mean = float(vals.mean())
        std = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        ci95 = float(1.96 * std / np.sqrt(len(vals))) if len(vals) > 1 else 0.0
        agg_summary[k] = {"mean": mean, "std": std, "ci95": ci95}

    curve_keys = [k for k in runs[0]["curves"].keys() if k != "t"]
    agg_curves = {"t": runs[0]["curves"]["t"]}
    for k in curve_keys:
        arr = np.array([r["curves"][k] for r in runs], dtype=np.float64)
        agg_curves[k] = {
            "mean": arr.mean(axis=0).tolist(),
            "std": (arr.std(axis=0, ddof=1) if len(runs) > 1 else np.zeros(arr.shape[1])).tolist(),
        }
    return {"summary": agg_summary, "curves": agg_curves}


def make_plots(
    aggregated: dict[str, dict],
    visuals_by_enc: dict[str, dict],
    eval_imgs: torch.Tensor,
    eval_masks: torch.Tensor,
    out_dir: Path,
    tag: str,
) -> None:
    colors = {"mae": "#D95F02", "ijepa": "#1B9E77"}
    labels_map = {"mae": "MAE (ViT-H/14)", "ijepa": "I-JEPA (ViT-H/14)"}

    # Fig 1: 2x2 Step-by-step R(t) curves
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True, sharey=True)
    panels = [("R_all", "Overall R(t)"), ("R_low", "Low-Freq R_low(t)"), ("R_mid", "Mid-Freq R_mid(t)"), ("R_high", "High-Freq R_high(t)")]
    for ax, (key, title) in zip(axes.flat, panels):
        for enc, data in aggregated.items():
            t = np.array(data["curves"]["t"])
            m = np.array(data["curves"][key]["mean"])
            s = np.array(data["curves"][key]["std"])
            ax.plot(t, m, label=labels_map.get(enc, enc), color=colors.get(enc), lw=2.2)
            ax.fill_between(t, m - s, m + s, color=colors.get(enc), alpha=0.18)
        ax.invert_xaxis()
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylim(-0.05, 1.02)
        ax.grid(alpha=0.25)
    axes[1, 0].set_xlabel("Flow Time t (1=Noise -> 0=Image)")
    axes[1, 1].set_xlabel("Flow Time t (1=Noise -> 0=Image)")
    axes[0, 0].set_ylabel("Retained Information R(t)")
    axes[1, 0].set_ylabel("Retained Information R(t)")
    axes[0, 0].legend(frameon=False)
    fig.suptitle(f"Step-by-Step Retained Information Across Spatial Frequencies ({tag})", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / f"fig1_retained_info_steps_{tag}.png", dpi=200)
    plt.close(fig)

    # Fig 2: Foreground vs Background + Tradeoff bars
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    for enc, data in aggregated.items():
        t = np.array(data["curves"]["t"])
        c = colors.get(enc)
        for region, ls, tag_r in [("R_fg", "-", "FG (Pet)"), ("R_bg", "--", "BG")]:
            m = np.array(data["curves"][region]["mean"])
            s = np.array(data["curves"][region]["std"])
            ax1.plot(t, m, linestyle=ls, color=c, lw=2.0, label=f"{labels_map.get(enc, enc)} — {tag_r}")
            ax1.fill_between(t, m - s, m + s, color=c, alpha=0.12)
    ax1.invert_xaxis()
    ax1.set_xlabel("Flow Time t (1=Noise -> 0=Image)")
    ax1.set_ylabel("Retained Information R(t)")
    ax1.set_title("Foreground (Pet) vs. Background Retention", fontweight="bold")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8, frameon=False)

    bar_metrics = [
        ("sem_gt", "Sem-GT"),
        ("sem_pair", "Sem-Pair"),
        ("R_low_0", "R_low(0)"),
        ("R_high_0", "R_high(0)"),
        ("ssim", "SSIM"),
    ]
    x_pos = np.arange(len(bar_metrics))
    width = 0.35
    encs = list(aggregated.keys())
    for idx, enc in enumerate(encs):
        means = [aggregated[enc]["summary"][m]["mean"] for m, _ in bar_metrics]
        stds = [aggregated[enc]["summary"][m]["std"] for m, _ in bar_metrics]
        offset = (idx - (len(encs) - 1) / 2.0) * width
        ax2.bar(x_pos + offset, means, width, yerr=stds, capsize=3, color=colors.get(enc), label=labels_map.get(enc, enc))
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([lbl for _, lbl in bar_metrics])
    ax2.set_ylim(0.0, 1.05)
    ax2.set_title("Semantic Consistency vs. Pixel/Freq Retention (t=0)", fontweight="bold")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / f"fig2_fg_bg_and_tradeoff_{tag}.png", dpi=200)
    plt.close(fig)

    # Fig 3: Visual microscope (only if both or at least one encoder present)
    if visuals_by_enc:
        encs = list(visuals_by_enc.keys())
        n_rows = 4
        n_cols = 2 + len(encs) * 5                                      # GT, Mask, + (4 samples + std map) per enc
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(1.5 * n_cols, 1.6 * n_rows))
        gt01 = ((eval_imgs[:4].float() + 1.0) * 0.5).clamp(0.0, 1.0)
        for r in range(n_rows):
            axes[r, 0].imshow(gt01[r].permute(1, 2, 0).numpy())
            axes[r, 1].imshow((eval_masks[r] == 1).numpy(), cmap="gray")
            if r == 0:
                axes[0, 0].set_title("GT", fontsize=9)
                axes[0, 1].set_title("Pet Mask", fontsize=9)
            col = 2
            for enc in encs:
                vis = visuals_by_enc[enc]
                for k_i in range(4):
                    axes[r, col + k_i].imshow(vis["samples_4"][r, k_i].permute(1, 2, 0).numpy())
                    if r == 0:
                        axes[0, col + k_i].set_title(f"{enc.upper()} #{k_i+1}", fontsize=8)
                axes[r, col + 4].imshow(vis["std_map"][r].numpy(), cmap="magma", vmin=0.0, vmax=0.35)
                if r == 0:
                    axes[0, col + 4].set_title(f"{enc.upper()} Std", fontsize=8)
                col += 5
            for c_i in range(n_cols):
                axes[r, c_i].axis("off")
        fig.suptitle(f"Visual Variance Microscope: Samples & Pixel Std ({tag})", fontsize=12, fontweight="bold")
        fig.tight_layout()
        fig.savefig(out_dir / f"fig3_visual_microscope_{tag}.png", dpi=200)
        plt.close(fig)

        # Fig 4: Step-by-step x0_hat(t) trajectories for 2 held-out pets
        first_vis = next(iter(visuals_by_enc.values()))
        ts_vis = sorted(first_vis["traj"].keys(), reverse=True)
        fig, axes = plt.subplots(2 * len(encs), len(ts_vis) + 1, figsize=(1.7 * (len(ts_vis) + 1), 1.7 * 2 * len(encs)))
        row_idx = 0
        for pet_i in range(2):
            for enc in encs:
                axes[row_idx, 0].imshow(gt01[pet_i].permute(1, 2, 0).numpy())
                axes[row_idx, 0].set_ylabel(f"Pet {pet_i+1}\n{enc.upper()}", fontsize=9, fontweight="bold")
                if row_idx == 0:
                    axes[0, 0].set_title("GT", fontsize=9)
                for col_i, tv in enumerate(ts_vis, start=1):
                    img_t = visuals_by_enc[enc]["traj"][tv][pet_i].permute(1, 2, 0).numpy()
                    axes[row_idx, col_i].imshow(img_t)
                    if row_idx == 0:
                        axes[0, col_i].set_title(f"t={tv:.1f}", fontsize=9)
                for c_i in range(len(ts_vis) + 1):
                    axes[row_idx, c_i].set_xticks([])
                    axes[row_idx, c_i].set_yticks([])
                row_idx += 1
        fig.suptitle(f"Step-by-Step Clean Estimate x0_hat(t) ({tag})", fontsize=12, fontweight="bold")
        fig.tight_layout()
        fig.savefig(out_dir / f"fig4_step_by_step_trajectory_{tag}.png", dpi=200)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained Flow Decoders with the Diffusion Microscope.")
    parser.add_argument("--encoders", nargs="+", default=["mae", "ijepa"], choices=["mae", "ijepa"])
    parser.add_argument("--layer", type=int, default=32, choices=[32, 24])
    parser.add_argument("--cond-mode", type=str, default="global", choices=["global", "spatial4"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--n-eval", type=int, default=128)
    parser.add_argument("--k-samples", type=int, default=16)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--cfg-scale", type=float, default=1.0)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--amp", type=str, default="bf16", choices=["bf16", "fp16", "none"])
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints")
    parser.add_argument("--results-dir", type=str, default="results")
    args = parser.parse_args()

    if args.cond_mode == "spatial4" and args.layer != 32:
        raise ValueError("--cond-mode spatial4 only supports --layer 32")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = None
    if device.type == "cuda" and args.amp != "none":
        amp_dtype = torch.bfloat16 if (args.amp == "bf16" and torch.cuda.is_bf16_supported()) else torch.float16

    data_dir, ckpt_dir, out_dir = Path(args.data_dir), Path(args.ckpt_dir), Path(args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dino = Dinov2Model.from_pretrained("facebook/dinov2-small").to(device).eval()

    # Fixed shared noise banks for all encoders & seeds
    g_cond = torch.Generator().manual_seed(12345)
    z_cond = torch.randn((args.n_eval, args.k_samples, 3, 64, 64), generator=g_cond)
    g_uncond = torch.Generator().manual_seed(99999)
    z_uncond = torch.randn((8, args.k_samples, 3, 64, 64), generator=g_uncond)

    raw_results, aggregated, visuals_by_enc = {}, {}, {}
    eval_imgs_ref, eval_masks_ref = None, None

    for enc in args.encoders:
        train_ds = PetFeatureDataset(data_dir, enc, layer=args.layer, split="train", cond_mode=args.cond_mode)
        test_ds = PetFeatureDataset(data_dir, enc, layer=args.layer, split="test", cond_mode=args.cond_mode)
        eval_pos = select_stratified_eval_indices(test_ds.labels[test_ds.test_idx], args.n_eval, seed=42)

        eval_items = [test_ds[i] for i in eval_pos]
        eval_imgs = torch.stack([it["image"] for it in eval_items], dim=0)
        eval_embs = torch.stack([it["emb"] for it in eval_items], dim=0)
        eval_masks = torch.stack([it["mask"] for it in eval_items], dim=0)
        if eval_imgs_ref is None:
            eval_imgs_ref, eval_masks_ref = eval_imgs, eval_masks

        tr_x = train_ds.get_global_standardized(train_ds.train_idx)
        tr_y = train_ds.labels[train_ds.train_idx]
        te_x = test_ds.get_global_standardized(test_ds.test_idx)
        te_y = test_ds.labels[test_ds.test_idx]
        intrinsic = {
            "rankme": compute_rankme(te_x),
            "linear_probe_acc": compute_linear_probe(tr_x, tr_y, te_x, te_y, device=device.type),
        }

        enc_runs = []
        run_prefix = f"{enc}_L{args.layer}" if args.cond_mode == "global" else f"{enc}_L{args.layer}_{args.cond_mode}"
        for seed in args.seeds:
            ckpt_path = ckpt_dir / f"{run_prefix}_seed{seed}.pt"
            if not ckpt_path.exists():
                raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")
            res, vis = evaluate_single_run(
                enc, args.layer, seed, ckpt_path, eval_imgs, eval_embs, eval_masks,
                z_cond, z_uncond, dino, intrinsic, args, device, amp_dtype,
            )
            enc_runs.append(res)
            if vis is not None:
                visuals_by_enc[enc] = vis
            tqdm.write(
                f"[{enc} L{args.layer} {args.cond_mode} seed={seed}] Sem-GT={res['summary']['sem_gt']:.3f} "
                f"Sem-Pair={res['summary']['sem_pair']:.3f} R_all={res['summary']['R_all_0']:.3f} "
                f"FG/BG={res['summary']['fg_bg_ratio_0']:.3f} PSNR={res['summary']['psnr']:.2f}"
            )

        raw_results[enc] = {str(s): r for s, r in zip(args.seeds, enc_runs)}
        aggregated[enc] = aggregate_encoder_runs(enc_runs)

    cfg_str = f"{args.cfg_scale:g}".replace(".", "p")
    tag = f"L{args.layer}_w{cfg_str}" if args.cond_mode == "global" else f"L{args.layer}_{args.cond_mode}_w{cfg_str}"

    with open(out_dir / f"metrics_{tag}.json", "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "raw": raw_results, "aggregated": aggregated}, f, indent=2)

    csv_path = out_dir / f"summary_{tag}.csv"
    metric_cols = list(next(iter(aggregated.values()))["summary"].keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["encoder"] + [f"{m}_mean" for m in metric_cols] + [f"{m}_std" for m in metric_cols])
        for enc, data in aggregated.items():
            means = [f"{data['summary'][m]['mean']:.5f}" for m in metric_cols]
            stds = [f"{data['summary'][m]['std']:.5f}" for m in metric_cols]
            writer.writerow([enc] + means + stds)

    if eval_imgs_ref is not None and eval_masks_ref is not None:
        make_plots(aggregated, visuals_by_enc, eval_imgs_ref, eval_masks_ref, out_dir, tag)
    print(f"Saved evaluation results to {out_dir} (tag={tag})")


if __name__ == "__main__":
    main()
