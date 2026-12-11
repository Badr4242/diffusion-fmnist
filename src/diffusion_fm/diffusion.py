"""Processus de diffusion (DDPM) et échantillonneurs : DDPM, DDIM et DPM-Solver++(2M), avec guidance sans classifieur."""
from __future__ import annotations

import math
import time

import torch
import torch.nn.functional as F


def make_schedule(T: int = 1000, kind: str = "cosine") -> torch.Tensor:
    """Renvoie alpha_bar[t] pour t = 0..T-1."""
    if kind == "linear":
        betas = torch.linspace(1e-4, 0.02, T, dtype=torch.float64)
        return torch.cumprod(1 - betas, 0).float()
    s = 0.008
    steps = torch.arange(T + 1, dtype=torch.float64) / T
    f = torch.cos((steps + s) / (1 + s) * math.pi / 2) ** 2
    ab = f / f[0]
    betas = (1 - ab[1:] / ab[:-1]).clamp(max=0.999)
    return torch.cumprod(1 - betas, 0).float()


class Diffusion:
    def __init__(self, T: int = 1000, schedule: str = "cosine", p_uncond: float = 0.1):
        self.T = T
        self.alpha_bar = make_schedule(T, schedule)
        self.p_uncond = p_uncond

    # ---------- entraînement ----------
    def loss(self, model, x0, y):
        b = x0.shape[0]
        t = torch.randint(0, self.T, (b,))
        noise = torch.randn_like(x0)
        ab = self.alpha_bar[t].view(b, 1, 1, 1)
        xt = ab.sqrt() * x0 + (1 - ab).sqrt() * noise
        # on « oublie » la classe avec probabilité p_uncond -> modèle inconditionnel pour la guidance
        drop = torch.rand(b) < self.p_uncond
        y = torch.where(drop, torch.full_like(y, model.num_classes), y)
        return F.mse_loss(model(xt, t, y), noise)

    # ---------- prédiction avec guidance ----------
    @torch.no_grad()
    def eps(self, model, x, t_int, y, w):
        """Bruit prédit avec guidance sans classifieur : eps_u + w (eps_c - eps_u). w=1 : conditionnel pur."""
        b = x.shape[0]
        t = torch.full((b,), t_int, dtype=torch.long)
        if w == 1.0:
            return model(x, t, y)
        null = torch.full_like(y, model.num_classes)
        if w == 0.0:
            return model(x, t, null)
        e = model(torch.cat([x, x]), torch.cat([t, t]), torch.cat([y, null]))
        ec, eu = e.chunk(2)
        return eu + w * (ec - eu)

    def timesteps(self, n_steps: int):
        """n_steps instants régulièrement espacés de T-1 à 0."""
        return torch.linspace(self.T - 1, 0, n_steps).round().long().tolist()

    # ---------- échantillonneurs ----------
    @torch.no_grad()
    def sample(self, model, y, sampler="ddim", n_steps=50, w=3.0, eta=0.0, seed=None,
               return_traj=False, clip=True):
        model.eval()
        g = torch.Generator().manual_seed(seed) if seed is not None else None
        x = torch.randn(y.shape[0], 1, 28, 28, generator=g)
        ts = self.timesteps(n_steps)
        traj = [x.clone()] if return_traj else None
        ab = self.alpha_bar
        x0_prev, h_prev = None, None

        for i, t in enumerate(ts):
            a_t = ab[t]
            a_next = ab[ts[i + 1]] if i + 1 < len(ts) else torch.tensor(1.0)
            e = self.eps(model, x, t, y, w)
            x0 = (x - (1 - a_t).sqrt() * e) / a_t.sqrt()
            if clip:
                x0 = x0.clamp(-1, 1)
                e = (x - a_t.sqrt() * x0) / (1 - a_t).sqrt()

            if sampler in ("ddpm", "ddim"):
                # DDPM ancestral = DDIM avec eta=1 (Song et al., 2021) ; on autorise les pas « sautés »
                et = 1.0 if sampler == "ddpm" else eta
                sigma = et * ((1 - a_next) / (1 - a_t) * (1 - a_t / a_next)).clamp(min=0).sqrt()
                dir_xt = (1 - a_next - sigma ** 2).clamp(min=0).sqrt() * e
                noise = torch.randn(x.shape, generator=g) if i + 1 < len(ts) else 0.0
                x = a_next.sqrt() * x0 + dir_xt + sigma * noise
            elif sampler == "dpmpp2m":
                if i + 1 == len(ts):
                    x = x0  # dernier pas : on renvoie la prédiction de x0
                else:
                    lam = lambda a: 0.5 * torch.log(a / (1 - a))
                    s_t, s_n = (1 - a_t).sqrt(), (1 - a_next).sqrt()
                    h = lam(a_next) - lam(a_t)
                    if x0_prev is None:
                        D = x0
                    else:
                        r = h_prev / h
                        D = (1 + 1 / (2 * r)) * x0 - (1 / (2 * r)) * x0_prev
                    x = (s_n / s_t) * x - a_next.sqrt() * torch.expm1(-h) * D
                    x0_prev, h_prev = x0, h
            else:
                raise ValueError(sampler)
            if return_traj:
                traj.append(x.clone())
        return (x.clamp(-1, 1), traj) if return_traj else x.clamp(-1, 1)

    def timed_sample(self, model, y, **kw):
        t0 = time.perf_counter()
        x = self.sample(model, y, **kw)
        return x, time.perf_counter() - t0


def nfe(sampler: str, n_steps: int, w: float) -> int:
    """Nombre d'évaluations du réseau (une passe « double » compte pour 2 si guidance)."""
    return n_steps * (1 if w in (0.0, 1.0) else 2)
