"""Core mathematical logic for the JEPA Diffusion Microscope (H3).

Isolates:
  1. Rectified Flow (OT-CFM) velocity-matching objective with CFG dropout.
  2. Step-by-step Heun ODE sampler returning clean estimates x0_hat(t) along t: 1 -> 0.
  3. 2D FFT radial frequency decomposition (Low / Mid / High bands).
  4. Normalized Retained Information R = 1 - Var(x0_hat | c) / Var(x0_hat | null).
"""
import torch
import torch.nn.functional as F


def rectified_flow_loss(
    model, x0: torch.Tensor, cond: torch.Tensor, drop_prob: float = 0.1
) -> torch.Tensor:
    """OT-CFM loss on straight paths x_t = (1 - t) * x0 + t * x1, target u_t = x1 - x0."""
    b = x0.shape[0]
    t = torch.rand(b, device=x0.device, dtype=x0.dtype)                 # t ~ U(0, 1): 1=noise, 0=data
    x1 = torch.randn_like(x0)
    xt = (1.0 - t.view(b, 1, 1, 1)) * x0 + t.view(b, 1, 1, 1) * x1
    keep_shape = (b,) + (1,) * (cond.ndim - 1)
    keep = (torch.rand(b, device=x0.device) >= drop_prob).to(cond.dtype).view(keep_shape)
    v_pred = model(xt, t, cond * keep)                                  # zero cond -> unconditional null
    return F.mse_loss(v_pred, x1 - x0)


@torch.no_grad()
def sample_microscope_trajectory(
    model, z_init: torch.Tensor, cond: torch.Tensor | None,
    steps: int = 50, cfg_scale: float = 1.0, probe_steps: tuple[int, ...] = (),
) -> tuple[torch.Tensor, dict[float, torch.Tensor]]:
    """Integrate dx/dt = v(x_t, t, c) from t=1 to t=0 via Heun ODE; record x0_hat(t) = x_t - t*v."""
    x, b = z_init.clone(), z_init.shape[0]
    cond_shape = getattr(model, "cond_shape", (model.cond_dim,))
    null_c = torch.zeros((b, *cond_shape), device=x.device, dtype=x.dtype)
    c = null_c if cond is None else cond
    ts = torch.linspace(1.0, 0.0, steps + 1, device=x.device, dtype=x.dtype)
    probe_set, snapshots = set(probe_steps), {}

    def velocity(xt: torch.Tensor, t_val: float) -> torch.Tensor:
        t_vec = torch.full((b,), t_val, device=x.device, dtype=x.dtype)
        if cond is None or cfg_scale == 1.0:
            return model(xt, t_vec, c)
        v_u = model(xt, t_vec, null_c)
        return v_u + cfg_scale * (model(xt, t_vec, c) - v_u)

    for i in range(steps):
        t_cur, t_nxt = ts[i].item(), ts[i + 1].item()
        v1 = velocity(x, t_cur)
        if i in probe_set:
            snapshots[round(t_cur, 4)] = (x - t_cur * v1).clamp(-1.0, 1.0)  # E[x0 | x_t, c]
        x_euler = x + (t_nxt - t_cur) * v1
        x = x_euler if i == steps - 1 else x + 0.5 * (t_nxt - t_cur) * (v1 + velocity(x_euler, t_nxt))

    final = x.clamp(-1.0, 1.0)
    snapshots[0.0] = final
    return final, snapshots


def fft_band_decompose(
    x: torch.Tensor, low_r: float = 0.15, mid_r: float = 0.40
) -> dict[str, torch.Tensor]:
    """Split spatial tensor [..., H, W] into Low / Mid / High radial 2D FFT bands."""
    h, w = x.shape[-2], x.shape[-1]
    fy = torch.fft.fftfreq(h, device=x.device).view(-1, 1)
    fx = torch.fft.fftfreq(w, device=x.device).view(1, -1)
    r = torch.sqrt(fy ** 2 + fx ** 2) / 0.5                             # normalized radius: 1.0 at Nyquist
    spec = torch.fft.fft2(x.float())
    masks = {"low": r <= low_r, "mid": (r > low_r) & (r <= mid_r), "high": r > mid_r}
    return {name: torch.fft.ifft2(spec * m).real.to(x.dtype) for name, m in masks.items()}


def retained_information(
    x0_cond: torch.Tensor, x0_uncond: torch.Tensor,
    mask: torch.Tensor | None = None, eps: float = 1e-8,
) -> float:
    """Compute R = 1 - E[Var_k(x0 | c)] / E[Var_k(x0 | null)] over sample axis k (dim=1)."""
    var_c = x0_cond.float().var(dim=1, unbiased=True)                   # [N, C, H, W]
    var_u = x0_uncond.float().var(dim=1, unbiased=True).mean(dim=0, keepdim=True)  # [1, C, H, W]
    if mask is not None:
        w = mask.float().expand_as(var_c)
        num = (var_c * w).sum() / (w.sum() + eps)
        den = (var_u * w).sum() / (w.sum() + eps)
    else:
        num, den = var_c.mean(), var_u.mean()
    return float(1.0 - num / (den + eps))
