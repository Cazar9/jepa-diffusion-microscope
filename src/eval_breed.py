"""Independent 37-breed & species classification eval on decoded images (zero training)."""
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Dinov2Model

from core import sample_microscope_trajectory
from data import IMAGENET_MEAN, IMAGENET_STD, PetFeatureDataset
from eval import select_stratified_eval_indices
from unet import ConditionalUNet64

CAT_BREEDS = {
    "abyssinian", "bengal", "birman", "bombay", "british shorthair", "egyptian mau",
    "maine coon", "persian", "ragdoll", "russian blue", "siamese", "sphynx",
}


@torch.no_grad()
def embed_dinov2_cls(
    dino: Dinov2Model, imgs01: torch.Tensor, device: torch.device, batch_size: int = 64
) -> torch.Tensor:
    mean = IMAGENET_MEAN.to(device)
    std = IMAGENET_STD.to(device)
    feats = []
    for s in range(0, imgs01.shape[0], batch_size):
        b_img = imgs01[s : s + batch_size].to(device, dtype=torch.float32)
        b_img = F.interpolate(b_img, size=(224, 224), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
        b_img = (b_img - mean) / std
        out = dino(pixel_values=b_img)
        feats.append(F.normalize(out.last_hidden_state[:, 0, :].float(), dim=-1))
    return torch.cat(feats, dim=0)


def fit_real64_classifier(
    dino: Dinov2Model, pets: dict, device: torch.device
) -> tuple[nn.Module, torch.Tensor, dict]:
    images_64 = pets["images_64"]
    labels = pets["labels"]
    train_idx = pets["train_idx"]
    test_idx = pets["test_idx"]
    class_names = pets["class_names"]

    cat_ids = [i for i, name in enumerate(class_names) if name.lower().replace("_", " ") in CAT_BREEDS]
    assert len(cat_ids) == 12, f"Expected 12 cat breeds, found {len(cat_ids)}: {[class_names[i] for i in cat_ids]}"
    is_cat = torch.zeros(len(class_names), dtype=torch.bool)
    is_cat[cat_ids] = True

    tr_imgs01 = images_64[train_idx].float() / 255.0
    te_imgs01 = images_64[test_idx].float() / 255.0
    tr_x = embed_dinov2_cls(dino, tr_imgs01, device)
    te_x = embed_dinov2_cls(dino, te_imgs01, device)
    tr_y = labels[train_idx].to(device)
    te_y = labels[test_idx].to(device)

    torch.manual_seed(0)
    clf = nn.Linear(tr_x.shape[1], len(class_names)).to(device)
    opt = torch.optim.AdamW(clf.parameters(), lr=1e-2, weight_decay=1e-2)
    for _ in range(300):
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(clf(tr_x), tr_y)
        loss.backward()
        opt.step()
    clf.eval()

    with torch.no_grad():
        logits = clf(te_x)
        preds = logits.argmax(dim=1)
        top5 = logits.topk(5, dim=1).indices
        probs = F.softmax(logits, dim=1)
        is_cat_dev = is_cat.to(device)
        oracle = {
            "breed_top1_acc": float((preds == te_y).float().mean().item()),
            "breed_top5_acc": float((top5 == te_y[:, None]).any(dim=1).float().mean().item()),
            "species_acc": float((is_cat_dev[preds] == is_cat_dev[te_y]).float().mean().item()),
            "true_class_prob": float(probs[torch.arange(len(te_y), device=device), te_y].mean().item()),
        }
    return clf, is_cat.to(device), oracle


@torch.no_grad()
def evaluate_checkpoint(
    ckpt_path: Path,
    cond_mode: str,
    eval_embs: torch.Tensor,
    eval_labels: torch.Tensor,
    z_bank: torch.Tensor,
    cfg_scale: float,
    dino: Dinov2Model,
    clf: nn.Module,
    is_cat: torch.Tensor,
    device: torch.device,
) -> dict[str, float]:
    n, k, c, h, w = z_bank.shape
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model = ConditionalUNet64(cond_mode=cond_mode).to(device).eval()
    model.load_state_dict(ckpt["ema_state_dict"])

    flat_z = z_bank.reshape(n * k, c, h, w)
    expand_dims = (n, k, *eval_embs.shape[1:])
    flat_c = eval_embs.unsqueeze(1).expand(expand_dims).reshape(n * k, *eval_embs.shape[1:])

    gen_chunks = []
    for s in range(0, n * k, 64):
        bz = flat_z[s : s + 64].to(device)
        bc = flat_c[s : s + 64].to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            final, _ = sample_microscope_trajectory(model, bz, bc, steps=50, cfg_scale=cfg_scale, probe_steps=())
        gen_chunks.append(((final.float() + 1.0) * 0.5).clamp(0.0, 1.0).cpu())

    gen01 = torch.cat(gen_chunks, dim=0)
    feats = embed_dinov2_cls(dino, gen01, device)
    logits = clf(feats)                                                 # [N*K, 37]
    probs = F.softmax(logits, dim=1)
    preds = logits.argmax(dim=1)
    top5 = logits.topk(5, dim=1).indices

    y_exp = eval_labels[:, None].expand(n, k).reshape(n * k).to(device)
    top1_acc = float((preds == y_exp).float().mean().item())
    top5_acc = float((top5 == y_exp[:, None]).any(dim=1).float().mean().item())
    species_acc = float((is_cat[preds] == is_cat[y_exp]).float().mean().item())
    true_prob = float(probs[torch.arange(n * k, device=device), y_exp].mean().item())

    preds_nk = preds.reshape(n, k).cpu()
    mode_agree = []
    for i in range(n):
        counts = torch.bincount(preds_nk[i], minlength=37)
        mode_agree.append(float(counts.max().item()) / float(k))

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "breed_top1_acc": top1_acc,
        "breed_top5_acc": top5_acc,
        "species_acc": species_acc,
        "true_class_prob": true_prob,
        "breed_mode_agreement": float(np.mean(mode_agree)),
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir, ckpt_dir, out_dir = Path("data"), Path("checkpoints"), Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)

    dino = Dinov2Model.from_pretrained("facebook/dinov2-small").to(device).eval()
    pets = torch.load(data_dir / "cache" / "oxford_pets_64.pt", map_location="cpu", weights_only=True)
    clf, is_cat, oracle = fit_real64_classifier(dino, pets, device)
    print(
        f"[Oracle Real 64x64 Test] Top1={oracle['breed_top1_acc']:.4f} "
        f"Top5={oracle['breed_top5_acc']:.4f} Species={oracle['species_acc']:.4f} "
        f"TrueProb={oracle['true_class_prob']:.4f}"
    )

    # Identical n_eval=128 stratified indices & first k=8 noise bank from eval.py
    g_cond = torch.Generator().manual_seed(12345)
    z_bank = torch.randn((128, 16, 3, 64, 64), generator=g_cond)[:, :8].contiguous()

    configs = [
        ("global", [0, 1, 2], 1.0),
        ("global", [0, 1, 2], 2.0),
        ("spatial4", [0], 1.0),
        ("spatial4", [0], 2.0),
    ]

    raw_rows, agg_rows = [], []
    for cond_mode, seeds, cfg_scale in configs:
        for enc in ("mae", "ijepa"):
            test_ds = PetFeatureDataset(data_dir, enc, layer=32, split="test", cond_mode=cond_mode)
            eval_pos = select_stratified_eval_indices(test_ds.labels[test_ds.test_idx], 128, seed=42)
            eval_items = [test_ds[i] for i in eval_pos]
            eval_embs = torch.stack([it["emb"] for it in eval_items], dim=0)
            eval_labels = torch.stack([it["label"] for it in eval_items], dim=0)

            run_prefix = f"{enc}_L32" if cond_mode == "global" else f"{enc}_L32_{cond_mode}"
            seed_metrics = []
            for seed in seeds:
                ckpt_path = ckpt_dir / f"{run_prefix}_seed{seed}.pt"
                m = evaluate_checkpoint(
                    ckpt_path, cond_mode, eval_embs, eval_labels, z_bank, cfg_scale, dino, clf, is_cat, device
                )
                seed_metrics.append(m)
                raw_rows.append({"cond_mode": cond_mode, "cfg_scale": cfg_scale, "encoder": enc, "seed": seed, **m})
                print(
                    f"[{cond_mode:8s} w={cfg_scale:.1f} {enc:5s} seed={seed}] "
                    f"Top1={m['breed_top1_acc']:.4f} Top5={m['breed_top5_acc']:.4f} "
                    f"Species={m['species_acc']:.4f} TrueProb={m['true_class_prob']:.4f} Agree={m['breed_mode_agreement']:.4f}"
                )

            agg = {"cond_mode": cond_mode, "cfg_scale": cfg_scale, "encoder": enc, "n_seeds": len(seeds)}
            for k_name in seed_metrics[0].keys():
                vals = np.array([r[k_name] for r in seed_metrics], dtype=np.float64)
                std = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
                agg[f"{k_name}_mean"] = float(vals.mean())
                agg[f"{k_name}_std"] = std
                agg[f"{k_name}_ci95"] = float(1.96 * std / np.sqrt(len(vals))) if len(vals) > 1 else 0.0
            agg_rows.append(agg)

    with open(out_dir / "breed_eval.json", "w", encoding="utf-8") as f:
        json.dump({"oracle_real64": oracle, "raw": raw_rows, "aggregated": agg_rows}, f, indent=2)

    fieldnames = list(agg_rows[0].keys())
    with open(out_dir / "breed_eval.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(agg_rows)
    print("Saved results/breed_eval.json and results/breed_eval.csv")


if __name__ == "__main__":
    main()
