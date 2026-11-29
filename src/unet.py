"""Compact 64x64 Conditional UNet with AdaGN (global + optional Spatial AdaGN) and EMA."""
import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half
        )
        args = (t.float() * 1000.0)[:, None] * freqs[None, :]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb.to(t.dtype)


class AdaGNResBlock(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        emb_dim: int,
        spatial_dim: int = 0,
        groups: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.emb_proj = nn.Linear(emb_dim, 2 * out_ch)
        nn.init.zeros_(self.emb_proj.weight)
        nn.init.zeros_(self.emb_proj.bias)
        if spatial_dim > 0:
            self.spatial_mod = nn.Conv2d(spatial_dim, 2 * out_ch, 1)
            nn.init.zeros_(self.spatial_mod.weight)
            nn.init.zeros_(self.spatial_mod.bias)
        else:
            self.spatial_mod = None
        self.norm2 = nn.GroupNorm(groups, out_ch)
        self.drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, emb: torch.Tensor, s_feat: torch.Tensor | None = None) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.emb_proj(emb)[:, :, None, None].chunk(2, dim=1)
        if s_feat is not None and self.spatial_mod is not None:
            s_mod = F.interpolate(self.spatial_mod(s_feat), size=h.shape[-2:], mode="bilinear", align_corners=False)
            s_scale, s_shift = s_mod.chunk(2, dim=1)
            scale, shift = scale + s_scale, shift + s_shift
        h = self.norm2(h) * (1.0 + scale) + shift
        h = self.conv2(self.drop(F.silu(h)))
        return h + self.skip(x)


class SelfAttention2d(nn.Module):
    def __init__(self, ch: int, num_heads: int = 4, groups: int = 8):
        super().__init__()
        self.num_heads = num_heads
        self.norm = nn.GroupNorm(groups, ch)
        self.qkv = nn.Conv2d(ch, ch * 3, 1)
        self.proj = nn.Conv2d(ch, ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        qkv = self.qkv(self.norm(x)).view(b, 3, self.num_heads, c // self.num_heads, h * w)
        q, k, v = qkv[:, 0].transpose(-1, -2), qkv[:, 1].transpose(-1, -2), qkv[:, 2].transpose(-1, -2)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(-1, -2).contiguous().view(b, c, h, w)
        return x + self.proj(out)


class Upsample2d(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))


class ConditionalUNet64(nn.Module):
    def __init__(
        self,
        in_ch: int = 3,
        base_ch: int = 64,
        ch_mults: tuple[int, ...] = (1, 2, 4),
        cond_dim: int = 1280,
        emb_dim: int = 256,
        dropout: float = 0.1,
        cond_mode: str = "global",
    ):
        super().__init__()
        if cond_mode not in ("global", "spatial4"):
            raise ValueError(f"Unsupported cond_mode '{cond_mode}'")
        self.cond_mode = cond_mode
        self.cond_dim = cond_dim
        self.cond_shape = (cond_dim,) if cond_mode == "global" else (cond_dim, 4, 4)

        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmbedding(emb_dim),
            nn.Linear(emb_dim, emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, emb_dim),
        )
        self.cond_mlp = nn.Sequential(
            nn.Linear(cond_dim, emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, emb_dim),
        )
        if cond_mode == "spatial4":
            self.spatial_proj = nn.Sequential(
                nn.Conv2d(cond_dim, emb_dim, 1),
                nn.SiLU(),
                nn.Conv2d(emb_dim, emb_dim, 1),
            )
            spatial_dim = emb_dim
        else:
            self.spatial_proj = None
            spatial_dim = 0

        self.in_conv = nn.Conv2d(in_ch, base_ch, 3, padding=1)

        # Encoder: levels 0 (64x64), 1 (32x32), 2 (16x16)
        self.enc_blocks = nn.ModuleList()
        self.enc_attns = nn.ModuleList()
        self.downs = nn.ModuleList()
        skip_chs = []
        cur_ch = base_ch
        for level, mult in enumerate(ch_mults):
            out_ch = base_ch * mult
            blocks = nn.ModuleList()
            attns = nn.ModuleList()
            for _ in range(2):
                blocks.append(AdaGNResBlock(cur_ch, out_ch, emb_dim, spatial_dim=spatial_dim, dropout=dropout))
                attns.append(SelfAttention2d(out_ch) if level == len(ch_mults) - 1 else nn.Identity())
                cur_ch = out_ch
                skip_chs.append(cur_ch)
            self.enc_blocks.append(blocks)
            self.enc_attns.append(attns)
            self.downs.append(nn.Conv2d(cur_ch, cur_ch, 3, stride=2, padding=1))

        # Bottleneck: 8x8
        self.mid_block1 = AdaGNResBlock(cur_ch, cur_ch, emb_dim, spatial_dim=spatial_dim, dropout=dropout)
        self.mid_attn = SelfAttention2d(cur_ch)
        self.mid_block2 = AdaGNResBlock(cur_ch, cur_ch, emb_dim, spatial_dim=spatial_dim, dropout=dropout)

        # Decoder: mirror encoder levels
        self.ups = nn.ModuleList()
        self.dec_blocks = nn.ModuleList()
        self.dec_attns = nn.ModuleList()
        for level, mult in reversed(list(enumerate(ch_mults))):
            out_ch = base_ch * mult
            self.ups.append(Upsample2d(cur_ch))
            blocks = nn.ModuleList()
            attns = nn.ModuleList()
            for _ in range(2):
                s_ch = skip_chs.pop()
                blocks.append(AdaGNResBlock(cur_ch + s_ch, out_ch, emb_dim, spatial_dim=spatial_dim, dropout=dropout))
                attns.append(SelfAttention2d(out_ch) if level == len(ch_mults) - 1 else nn.Identity())
                cur_ch = out_ch
            self.dec_blocks.append(blocks)
            self.dec_attns.append(attns)

        self.out_norm = nn.GroupNorm(8, cur_ch)
        self.out_conv = nn.Conv2d(cur_ch, in_ch, 3, padding=1)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def forward(self, x: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        if self.cond_mode == "spatial4":
            c_glob = cond.mean(dim=(-2, -1))
            s_feat = self.spatial_proj(cond)
        else:
            c_glob = cond
            s_feat = None

        emb = self.time_mlp(t) + self.cond_mlp(c_glob)
        h = self.in_conv(x)
        skips = []
        for blocks, attns, down in zip(self.enc_blocks, self.enc_attns, self.downs):
            for block, attn in zip(blocks, attns):
                h = attn(block(h, emb, s_feat))
                skips.append(h)
            h = down(h)

        h = self.mid_block2(self.mid_attn(self.mid_block1(h, emb, s_feat)), emb, s_feat)

        for up, blocks, attns in zip(self.ups, self.dec_blocks, self.dec_attns):
            h = up(h)
            for block, attn in zip(blocks, attns):
                h = attn(block(torch.cat([h, skips.pop()], dim=1), emb, s_feat))

        return self.out_conv(F.silu(self.out_norm(h)))


class EMA:
    """Exponential moving average shadow copy of model weights."""

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for s_p, m_p in zip(self.shadow.parameters(), model.parameters()):
            s_p.mul_(self.decay).add_(m_p.detach(), alpha=1.0 - self.decay)
        for s_b, m_b in zip(self.shadow.buffers(), model.buffers()):
            s_b.copy_(m_b)

    def state_dict(self) -> dict:
        return self.shadow.state_dict()

    def load_state_dict(self, state: dict) -> None:
        self.shadow.load_state_dict(state)
