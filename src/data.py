"""Oxford-IIIT Pet dataset preparation, ViT-H/14 feature caching (global & spatial4), and diagnostics."""
from pathlib import Path
import random
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from torchvision.datasets import OxfordIIITPet
from tqdm import tqdm

ENCODER_IDS = {
    "mae": "facebook/vit-mae-huge",
    "ijepa": "facebook/ijepa_vith14_1k",
}
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)


def center_crop_square(img: Image.Image) -> Image.Image:
    w, h = img.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    return img.crop((left, top, left + side, top + side))


def _stratified_split(labels: list[int], n_train: int = 6000, seed: int = 42) -> tuple[torch.Tensor, torch.Tensor]:
    rng = random.Random(seed)
    by_cls: dict[int, list[int]] = {}
    for idx, y in enumerate(labels):
        by_cls.setdefault(int(y), []).append(idx)

    total = len(labels)
    train_counts: dict[int, int] = {}
    for c, idxs in by_cls.items():
        rng.shuffle(idxs)
        train_counts[c] = round(n_train * len(idxs) / total)

    diff = n_train - sum(train_counts.values())
    cls_order = sorted(by_cls.keys(), key=lambda c: len(by_cls[c]), reverse=True)
    i = 0
    while diff != 0:
        c = cls_order[i % len(cls_order)]
        if diff > 0 and train_counts[c] < len(by_cls[c]):
            train_counts[c] += 1
            diff -= 1
        elif diff < 0 and train_counts[c] > 1:
            train_counts[c] -= 1
            diff += 1
        i += 1

    train_idx, test_idx = [], []
    for c in sorted(by_cls.keys()):
        k = train_counts[c]
        train_idx.extend(by_cls[c][:k])
        test_idx.extend(by_cls[c][k:])
    train_idx.sort()
    test_idx.sort()
    return torch.tensor(train_idx, dtype=torch.long), torch.tensor(test_idx, dtype=torch.long)


def _load_raw_pet_splits(data_dir: Path):
    raw_dir = data_dir / "raw"
    ds_trainval = OxfordIIITPet(root=raw_dir, split="trainval", target_types=("category", "segmentation"), download=True)
    ds_test = OxfordIIITPet(root=raw_dir, split="test", target_types=("category", "segmentation"), download=True)
    return ds_trainval, ds_test


def prepare_oxford_pets(data_dir: Path | str) -> Path:
    data_dir = Path(data_dir)
    cache_path = data_dir / "cache" / "oxford_pets_64.pt"
    if cache_path.exists():
        return cache_path

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    ds_trainval, ds_test = _load_raw_pet_splits(data_dir)
    class_names = list(ds_trainval.classes)

    images_list, masks_list, labels = [], [], []
    for ds in (ds_trainval, ds_test):
        for i in tqdm(range(len(ds)), desc="Preparing 64x64 Oxford-IIIT Pet"):
            img, (cat, trimap) = ds[i]
            img_sq = center_crop_square(img.convert("RGB")).resize((64, 64), Image.Resampling.BICUBIC)
            mask_sq = center_crop_square(trimap).resize((64, 64), Image.Resampling.NEAREST)
            img_t = torch.from_numpy(np.array(img_sq, dtype=np.uint8)).permute(2, 0, 1)
            mask_t = torch.from_numpy(np.array(mask_sq, dtype=np.uint8))
            images_list.append(img_t)
            masks_list.append(mask_t)
            labels.append(int(cat))

    train_idx, test_idx = _stratified_split(labels, n_train=6000, seed=42)
    payload = {
        "images_64": torch.stack(images_list, dim=0),
        "masks_64": torch.stack(masks_list, dim=0),
        "labels": torch.tensor(labels, dtype=torch.long),
        "train_idx": train_idx,
        "test_idx": test_idx,
        "class_names": class_names,
    }
    torch.save(payload, cache_path)
    return cache_path


def _preprocess_224(img: Image.Image, flip: bool = False) -> torch.Tensor:
    sq = center_crop_square(img.convert("RGB"))
    if flip:
        sq = sq.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    sq = sq.resize((224, 224), Image.Resampling.BICUBIC)
    arr = torch.from_numpy(np.array(sq, dtype=np.float32)).permute(2, 0, 1) / 255.0
    return (arr - IMAGENET_MEAN) / IMAGENET_STD


def _pool_tokens(h: torch.Tensor, drop_cls: bool) -> torch.Tensor:
    expected = 257 if drop_cls else 256
    assert h.shape[1] == expected, f"Expected {expected} tokens, got {h.shape[1]}"
    tokens = h[:, 1:, :] if drop_cls else h
    return tokens.float().mean(dim=1)


def _pool_spatial4(h: torch.Tensor, drop_cls: bool) -> torch.Tensor:
    expected = 257 if drop_cls else 256
    assert h.shape[1] == expected, f"Expected {expected} tokens, got {h.shape[1]}"
    tokens = h[:, 1:, :] if drop_cls else h
    b, _, d = tokens.shape
    grid = tokens.float().reshape(b, 16, 16, d).permute(0, 3, 1, 2)  # [B, 1280, 16, 16]
    return F.avg_pool2d(grid, kernel_size=4, stride=4)                # [B, 1280, 4, 4]


@torch.no_grad()
def extract_and_cache_features(
    encoder_name: str,
    data_dir: Path | str,
    batch_size: int = 32,
    device: str = "cuda",
) -> Path:
    if encoder_name not in ENCODER_IDS:
        raise ValueError(f"Unknown encoder '{encoder_name}', expected one of {list(ENCODER_IDS)}")
    data_dir = Path(data_dir)
    pets_path = prepare_oxford_pets(data_dir)
    feat_path = data_dir / "cache" / f"{encoder_name}_features.pt"
    if feat_path.exists():
        return feat_path

    from transformers import AutoConfig, IJepaModel, ViTMAEModel

    pets = torch.load(pets_path, map_location="cpu", weights_only=True)
    train_idx: torch.Tensor = pets["train_idx"]
    ds_trainval, ds_test = _load_raw_pet_splits(data_dir)
    n_tv = len(ds_trainval)
    total_n = n_tv + len(ds_test)

    def get_raw_img(global_idx: int) -> Image.Image:
        return ds_trainval[global_idx][0] if global_idx < n_tv else ds_test[global_idx - n_tv][0]

    model_id = ENCODER_IDS[encoder_name]
    use_cuda = device.startswith("cuda") and torch.cuda.is_available()
    dtype = torch.float16 if use_cuda else torch.float32
    drop_cls = encoder_name == "mae"

    if encoder_name == "mae":
        cfg = AutoConfig.from_pretrained(model_id)
        cfg.mask_ratio = 0.0
        model = ViTMAEModel.from_pretrained(model_id, config=cfg, torch_dtype=dtype)
    else:
        model = IJepaModel.from_pretrained(model_id, torch_dtype=dtype)
    model = model.to(device if use_cuda else "cpu").eval()

    def run_indices(indices: list[int], flip: bool, desc: str) -> tuple[torch.Tensor, torch.Tensor]:
        l32_chunks, l24_chunks = [], []
        for start in tqdm(range(0, len(indices), batch_size), desc=desc):
            batch_ids = indices[start : start + batch_size]
            px = torch.stack([_preprocess_224(get_raw_img(i), flip=flip) for i in batch_ids], dim=0)
            px = px.to(device if use_cuda else "cpu", dtype=dtype)
            out = model(pixel_values=px, output_hidden_states=True)
            l32_chunks.append(_pool_tokens(out.last_hidden_state, drop_cls).cpu().to(torch.float16))
            l24_chunks.append(_pool_tokens(out.hidden_states[24], drop_cls).cpu().to(torch.float16))
        return torch.cat(l32_chunks, dim=0), torch.cat(l24_chunks, dim=0)

    l32_orig, l24_orig = run_indices(list(range(total_n)), flip=False, desc=f"Extract {encoder_name} orig")
    l32_flip, l24_flip = run_indices(train_idx.tolist(), flip=True, desc=f"Extract {encoder_name} train-flip")

    def stats(orig: torch.Tensor, flip: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        tr = torch.cat([orig[train_idx].float(), flip.float()], dim=0)
        return tr.mean(dim=0), tr.std(dim=0, unbiased=False).clamp_min(1e-6)

    l32_mean, l32_std = stats(l32_orig, l32_flip)
    l24_mean, l24_std = stats(l24_orig, l24_flip)

    torch.save(
        {
            "L32_orig": l32_orig,
            "L24_orig": l24_orig,
            "L32_train_flip": l32_flip,
            "L24_train_flip": l24_flip,
            "L32_mean": l32_mean,
            "L32_std": l32_std,
            "L24_mean": l24_mean,
            "L24_std": l24_std,
        },
        feat_path,
    )
    del model
    if use_cuda:
        torch.cuda.empty_cache()
    return feat_path


@torch.no_grad()
def extract_and_cache_spatial4_features(
    encoder_name: str,
    data_dir: Path | str,
    batch_size: int = 32,
    device: str = "cuda",
) -> Path:
    if encoder_name not in ENCODER_IDS:
        raise ValueError(f"Unknown encoder '{encoder_name}', expected one of {list(ENCODER_IDS)}")
    data_dir = Path(data_dir)
    pets_path = prepare_oxford_pets(data_dir)
    feat_path = data_dir / "cache" / f"{encoder_name}_spatial4_features.pt"
    if feat_path.exists():
        return feat_path

    from transformers import AutoConfig, IJepaModel, ViTMAEModel

    pets = torch.load(pets_path, map_location="cpu", weights_only=True)
    train_idx: torch.Tensor = pets["train_idx"]
    ds_trainval, ds_test = _load_raw_pet_splits(data_dir)
    n_tv = len(ds_trainval)
    total_n = n_tv + len(ds_test)

    def get_raw_img(global_idx: int) -> Image.Image:
        return ds_trainval[global_idx][0] if global_idx < n_tv else ds_test[global_idx - n_tv][0]

    model_id = ENCODER_IDS[encoder_name]
    use_cuda = device.startswith("cuda") and torch.cuda.is_available()
    dev = torch.device(device if use_cuda else "cpu")
    dtype = torch.float16 if use_cuda else torch.float32
    drop_cls = encoder_name == "mae"

    if encoder_name == "mae":
        cfg = AutoConfig.from_pretrained(model_id)
        cfg.mask_ratio = 0.0
        model = ViTMAEModel.from_pretrained(model_id, config=cfg, torch_dtype=dtype)
    else:
        model = IJepaModel.from_pretrained(model_id, torch_dtype=dtype)
    model = model.to(dev).eval()

    def run_indices(indices: list[int], flip: bool, desc: str) -> torch.Tensor:
        chunks = []
        checked_unshuffled = False
        for start in tqdm(range(0, len(indices), batch_size), desc=desc):
            batch_ids = indices[start : start + batch_size]
            px = torch.stack([_preprocess_224(get_raw_img(i), flip=flip) for i in batch_ids], dim=0)
            px = px.to(dev, dtype=dtype)
            if encoder_name == "mae":
                seq = torch.arange(256, device=dev, dtype=torch.float32)
                noise = seq.unsqueeze(0).expand(px.shape[0], -1)
                out = model(pixel_values=px, noise=noise)
                if not checked_unshuffled:
                    expected_ids = torch.arange(256, device=dev).unsqueeze(0).expand(px.shape[0], -1)
                    assert torch.equal(out.ids_restore, expected_ids), "MAE tokens were shuffled!"
                    checked_unshuffled = True
            else:
                out = model(pixel_values=px)
            chunks.append(_pool_spatial4(out.last_hidden_state, drop_cls).cpu().to(torch.float16))
        return torch.cat(chunks, dim=0)

    l32_orig = run_indices(list(range(total_n)), flip=False, desc=f"Extract {encoder_name} spatial4 orig")
    l32_flip = run_indices(train_idx.tolist(), flip=True, desc=f"Extract {encoder_name} spatial4 train-flip")

    # Online chunked per-channel mean/std across [N_train*2, 1280, 4, 4] to keep peak RAM low
    ch_sum = torch.zeros(1280, dtype=torch.float64)
    ch_sq = torch.zeros(1280, dtype=torch.float64)
    count = 0
    for tensor in (l32_orig[train_idx], l32_flip):
        for s in range(0, tensor.shape[0], 512):
            blk = tensor[s : s + 512].double()
            ch_sum += blk.sum(dim=(0, 2, 3))
            ch_sq += (blk * blk).sum(dim=(0, 2, 3))
            count += blk.shape[0] * 16
    mean = (ch_sum / count).float().view(1280, 1, 1)
    var = (ch_sq / count - (ch_sum / count) ** 2).clamp_min(1e-12)
    std = torch.sqrt(var).float().view(1280, 1, 1).clamp_min(1e-6)

    torch.save(
        {
            "L32_orig": l32_orig,
            "L32_train_flip": l32_flip,
            "L32_mean": mean,
            "L32_std": std,
        },
        feat_path,
    )
    del model
    if use_cuda:
        torch.cuda.empty_cache()
    return feat_path


class PetFeatureDataset(Dataset):
    """Cached 64x64 Oxford-IIIT Pet images paired with standardized ViT-H/14 embeddings."""

    def __init__(
        self,
        data_dir: Path | str,
        encoder_name: str,
        layer: int = 32,
        split: str = "train",
        cond_mode: str = "global",
    ):
        assert layer in (32, 24), f"Unsupported layer {layer}"
        assert split in ("train", "test"), f"Unsupported split {split}"
        assert cond_mode in ("global", "spatial4"), f"Unsupported cond_mode {cond_mode}"
        if cond_mode == "spatial4":
            assert layer == 32, "spatial4 conditioning is supported for layer 32 only"

        data_dir = Path(data_dir)
        pets = torch.load(data_dir / "cache" / "oxford_pets_64.pt", map_location="cpu", weights_only=True)
        fname = f"{encoder_name}_features.pt" if cond_mode == "global" else f"{encoder_name}_spatial4_features.pt"
        feats = torch.load(data_dir / "cache" / fname, map_location="cpu", weights_only=True)

        self.split = split
        self.cond_mode = cond_mode
        self.images_64 = pets["images_64"]
        self.masks_64 = pets["masks_64"]
        self.labels = pets["labels"]
        self.train_idx = pets["train_idx"]
        self.test_idx = pets["test_idx"]
        self.class_names = pets["class_names"]

        prefix = f"L{layer}"
        self.mean = feats[f"{prefix}_mean"].float()
        self.std = feats[f"{prefix}_std"].float()
        if cond_mode == "global":
            self.orig_emb = (feats[f"{prefix}_orig"].float() - self.mean) / self.std
            self.flip_emb = (feats[f"{prefix}_train_flip"].float() - self.mean) / self.std
        else:
            # Keep float16 in RAM (~550 MB) and standardize per sample in __getitem__
            self.orig_emb = feats[f"{prefix}_orig"]
            self.flip_emb = feats[f"{prefix}_train_flip"]

    def get_global_standardized(self, indices: torch.Tensor) -> torch.Tensor:
        if self.cond_mode == "global":
            return self.orig_emb[indices]
        emb = (self.orig_emb[indices].float() - self.mean) / self.std
        return emb.mean(dim=(-2, -1))

    def __len__(self) -> int:
        return 2 * len(self.train_idx) if self.split == "train" else len(self.test_idx)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        if self.split == "train":
            n_tr = len(self.train_idx)
            is_flip = idx >= n_tr
            pos = idx - n_tr if is_flip else idx
            g_idx = int(self.train_idx[pos])
            img = self.images_64[g_idx].float() / 127.5 - 1.0
            if is_flip:
                img = torch.flip(img, dims=[2])
                emb = self.flip_emb[pos]
            else:
                emb = self.orig_emb[g_idx]
            if self.cond_mode == "spatial4":
                emb = (emb.float() - self.mean) / self.std
            return {"image": img, "emb": emb, "label": self.labels[g_idx]}

        g_idx = int(self.test_idx[idx])
        img = self.images_64[g_idx].float() / 127.5 - 1.0
        emb = self.orig_emb[g_idx]
        if self.cond_mode == "spatial4":
            emb = (emb.float() - self.mean) / self.std
        return {
            "image": img,
            "emb": emb,
            "mask": self.masks_64[g_idx],
            "label": self.labels[g_idx],
        }


def compute_rankme(emb: torch.Tensor) -> float:
    """Effective rank of centered embeddings via singular value entropy."""
    x = emb.double()
    x = x - x.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(x)
    p = s / s.sum().clamp_min(1e-12)
    p = p.clamp_min(1e-12)
    return float(torch.exp(-(p * torch.log(p)).sum()).item())


def compute_linear_probe(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    test_x: torch.Tensor,
    test_y: torch.Tensor,
    num_classes: int = 37,
    device: str = "cuda",
) -> float:
    """Fast deterministic L2-regularized linear probe on frozen embeddings."""
    dev = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    torch.manual_seed(0)
    clf = nn.Linear(train_x.shape[1], num_classes).to(dev)
    opt = torch.optim.AdamW(clf.parameters(), lr=1e-2, weight_decay=1e-2)
    tx, ty = train_x.to(dev), train_y.to(dev)
    vx, vy = test_x.to(dev), test_y.to(dev)
    for _ in range(200):
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(clf(tx), ty)
        loss.backward()
        opt.step()
    with torch.no_grad():
        acc = (clf(vx).argmax(dim=1) == vy).float().mean().item()
    return float(acc)
