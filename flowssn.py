"""Continuous Flow Stochastic Segmentation Network (Flow-SSN): model and training loss.

From DrDryg/lundprobe-uncertainty (src/lpu/models/flow_ssn.py, src/lpu/losses/flow_ssn.py and
strip_output_dropout from src/lpu/models/unet3d.py, commit f820101), included here with the
author's permission. Method: F. De Sousa Ribeiro, O. Todd, C. Jones, A. Kori, R. Mehta,
B. Glocker, "Flow Stochastic Segmentation Networks", ICCV 2025 (arXiv:2507.18838); reference
implementation biomedia-mira/flow-ssn.

build_flowssn / build_flowssn_loss build them from the [model] / [loss] sections of
configs/flowssn_<organ>.toml. References to docs/ below point to his repository.
"""
import math

import torch
import torch.nn.functional as F
from monai.networks.blocks import Convolution
from monai.networks.nets import UNet

# Model notes from the original module:
# 3D continuous Flow Stochastic Segmentation Network (Flow-SSN).
#
# Fabio De Sousa Ribeiro, Omar Todd, Charles Jones, Avinash Kori, Raghav Mehta, Ben Glocker,
# "Flow Stochastic Segmentation Networks", ICCV 2025 (arXiv:2507.18838); reference implementation
# `biomedia-mira/flow-ssn`, which recommends the *continuous* variant over the autoregressive one.
# See docs/models.md.
#
# Where `prob_unet3d` and `phiseg3d` put a Gaussian in a latent space and decode it, Flow-SSN puts a
# Gaussian directly on the *logit field* and then transports it with a flow. Two networks:
#
# - **base net** $f_\\lambda(x) \\to (\\mu, \\log\\sigma)$, a per-voxel Gaussian
#   $p(u \\mid x) = \\mathcal{N}(\\mu(x), \\operatorname{diag}\\sigma^2(x))$ over $K$ channels. This
#   carries nearly all the capacity: it is the "expressive prior" of the paper, and the reason
#   sampling is cheap compared with a diffusion model.
# - **flow net** $\\phi_\\theta(y_t, t)$, deliberately small, predicting the clean label from the
#   linear interpolant $y_t = (1-t)u + t\\,y$. Its softmax is $\\mathbb{E}[y \\mid y_t]$, so the
#   velocity field is $\\mathbb{E}[y \\mid y_t] - u$ and a sample is one ODE solve from $u$ at
#   $t = 0$ to $t = 1$.
#
# Because the covariance is never materialised - only sampled through - the model is not restricted
# to the low-rank pixel covariance of a Stochastic Segmentation Network (Monteiro et al. 2020); that
# is the paper's central point.

SIGMA_FLOOR = 1e-5  # the reference clamps log sigma at log(1e-5)


def _timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal embedding of t in [0, 1], as in the reference's `timestep_embedding`."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    a = t.float().reshape(-1, 1) * freqs.reshape(1, -1)
    return torch.cat([torch.cos(a), torch.sin(a)], dim=-1)


def _groups(ch: int) -> int:
    g = min(32, ch)
    while ch % g:
        g //= 2
    return max(g, 1)


class _FiLMResBlock(torch.nn.Module):
    """ADM-style residual block, time-conditioned by FiLM: h <- norm(h) * (1 + scale) + shift.

    This is why the flow net is not a MONAI `UNet`: the time has to modulate every block, and a
    constant extra input channel would be far weaker conditioning for a model whose whole job is
    to be a function of t."""

    def __init__(self, in_ch: int, out_ch: int, emb_ch: int, dropout: float):
        super().__init__()
        self.in_layers = torch.nn.Sequential(
            torch.nn.GroupNorm(_groups(in_ch), in_ch), torch.nn.SiLU(),
            torch.nn.Conv3d(in_ch, out_ch, 3, padding=1))
        self.emb_layers = torch.nn.Sequential(torch.nn.SiLU(), torch.nn.Linear(emb_ch, 2 * out_ch))
        self.norm = torch.nn.GroupNorm(_groups(out_ch), out_ch)
        self.act = torch.nn.SiLU()
        self.drop = torch.nn.Dropout(dropout) if dropout else torch.nn.Identity()
        self.out_conv = torch.nn.Conv3d(out_ch, out_ch, 3, padding=1)
        torch.nn.init.zeros_(self.out_conv.weight)  # zero-init output: the block starts as identity
        torch.nn.init.zeros_(self.out_conv.bias)
        self.skip = torch.nn.Identity() if in_ch == out_ch else torch.nn.Conv3d(in_ch, out_ch, 1)

    def forward(self, x, emb):
        h = self.in_layers(x)
        scale, shift = self.emb_layers(emb)[:, :, None, None, None].chunk(2, dim=1)
        h = self.norm(h) * (1 + scale) + shift
        h = self.out_conv(self.drop(self.act(h)))
        return h + self.skip(x)


class _FlowNet(torch.nn.Module):
    """The small time-conditioned U-Net phi(y_t, t[, x]) -> K logits.

    `channels` is short on purpose: the reference's LIDC flow net is 16 channels with
    channel_mult (1, 1, 1) against a 32-channel base net with (1, 2, 4, 8), i.e. the capacity sits
    in the prior, not here."""

    def __init__(self, in_ch, channels, strides, emb_ch, dropout, out_ch, num_res_units=1):
        super().__init__()
        self.time_dim = emb_ch
        self.emb = torch.nn.Sequential(
            torch.nn.Linear(emb_ch, emb_ch), torch.nn.SiLU(), torch.nn.Linear(emb_ch, emb_ch))
        self.strides = [tuple(s) if isinstance(s, (list, tuple)) else (int(s),) * 3 for s in strides]
        n = max(int(num_res_units), 1)
        self.down = torch.nn.ModuleList()
        prev = in_ch
        for ch in channels:
            self.down.append(torch.nn.ModuleList(
                [_FiLMResBlock(prev if i == 0 else ch, ch, emb_ch, dropout) for i in range(n)]))
            prev = ch
        self.up = torch.nn.ModuleList()
        for lvl in reversed(range(len(channels) - 1)):
            ch = channels[lvl]
            self.up.append(torch.nn.ModuleList(
                [_FiLMResBlock(ch + channels[lvl + 1] if i == 0 else ch, ch, emb_ch, dropout)
                 for i in range(n)]))
        self.out = torch.nn.Sequential(
            torch.nn.GroupNorm(_groups(channels[0]), channels[0]), torch.nn.SiLU(),
            torch.nn.Conv3d(channels[0], out_ch, 3, padding=1))
        torch.nn.init.zeros_(self.out[-1].weight)
        torch.nn.init.zeros_(self.out[-1].bias)

    def forward(self, y_t, t, context=None):
        emb = self.emb(_timestep_embedding(t, self.time_dim).to(y_t.dtype))
        h = y_t if context is None else torch.cat([y_t, context], dim=1)
        feats, sizes = [], []
        for lvl, blocks in enumerate(self.down):
            if lvl > 0:
                s = self.strides[lvl - 1]
                sizes.append(h.shape[2:])
                h = F.avg_pool3d(h, kernel_size=s, stride=s)
            for b in blocks:
                h = b(h, emb)
            feats.append(h)
        for k, blocks in enumerate(self.up):
            lvl = len(self.down) - 2 - k
            h = F.interpolate(h, size=tuple(sizes[lvl]), mode="trilinear", align_corners=False)
            h = torch.cat([feats[lvl], h], dim=1)
            for b in blocks:
                h = b(h, emb)
        return self.out(h)


class FlowSSN3D(torch.nn.Module):
    """Continuous Flow-SSN. `num_classes` is 2 here: background and foreground, so the categorical
    likelihood of the paper becomes a soft two-class cross-entropy, which for a binary problem is
    exactly BCE on the foreground channel - and keeps the rater's fractional coverage intact
    instead of binarising it (docs/models.md)."""

    def __init__(self, channels, strides, num_res_units, norm, dropout, dropout_output,
                 flow_channels, flow_res_units, time_channels, base_std, cond_flow, eval_T,
                 in_channels=1, num_classes=2, flow_lr_scale=1.0):
        super().__init__()
        strides = tuple(tuple(s) if isinstance(s, (list, tuple)) else s for s in strides)
        self.K, self.base_std, self.cond_flow = int(num_classes), float(base_std), bool(cond_flow)
        self.eval_T = int(eval_T)
        self.flow_lr_scale = float(flow_lr_scale)
        # The base net predicts (loc, log sigma) per class; with base_std > 0 the scale is fixed
        # and the second half is unused, which is the reference's LIDC setting (base_std = 1).
        self.base = UNet(spatial_dims=3, in_channels=in_channels, out_channels=2 * self.K,
                         channels=tuple(channels), strides=strides, num_res_units=num_res_units,
                         norm=norm, dropout=dropout)
        if dropout and not dropout_output:
            strip_output_dropout(self.base)
        flow_in = self.K + (in_channels if cond_flow else 0)
        # The flow net reuses the base net's strides, so it cannot have more levels than there are
        # stride transitions; a shorter `strides` (as in the repo-wide minimal model test) simply
        # gives it fewer levels rather than an index error.
        flow_ch = list(flow_channels)[:len(strides) + 1]
        self.flow = _FlowNet(flow_in, flow_ch, strides[:len(flow_ch) - 1],
                             int(time_channels), dropout, self.K, flow_res_units)

    # -- distribution and transport -----------------------------------------
    def base_dist(self, x) -> torch.distributions.Normal:
        loc, log_sigma = self.base(x).float().chunk(2, dim=1)
        scale = (torch.full_like(loc, self.base_std) if self.base_std
                 else torch.exp(log_sigma.clamp(min=math.log(SIGMA_FLOOR))))
        return torch.distributions.Normal(loc, scale)

    def interpolant(self, u, y, t):
        """y_t = (1 - t) u + t y, the reference's linear path."""
        t = t.reshape(-1, *([1] * (u.ndim - 1)))
        return (1 - t) * u + t * y

    @torch.no_grad()
    def solve(self, u, context=None, steps: int | None = None) -> torch.Tensor:
        """Euler integration of dy/dt = softmax(phi(y_t, t)) - u from y_0 = u to t = 1.

        Explicit Euler rather than torchdiffeq (not in this environment, and the reference's LIDC
        script uses `method="euler"` anyway). Returns the class scores at t = 1."""
        steps = self.eval_T if steps is None else steps
        y = u
        h = 1.0 / steps
        for i in range(steps):
            t = torch.full((u.shape[0],), i * h, device=u.device)
            y = y + h * (self.flow(y, t, context).float().softmax(dim=1) - u)
        return y

    @staticmethod
    def to_probs(y_hat: torch.Tensor) -> torch.Tensor:
        """The reference's read-out: shift to a minimum of 0 over classes, then renormalise."""
        p = y_hat - y_hat.min(dim=1, keepdim=True).values
        return p / p.sum(dim=1, keepdim=True).clamp(min=1e-7)

    def sample_probs(self, x, samples: int = 1, generator=None, use_mean: bool = False,
                     steps: int | None = None) -> torch.Tensor:
        """`samples` foreground probability maps, (T, 1, ...). `use_mean` takes u = mu(x), the
        deterministic draw, which is what `forward` uses."""
        d = self.base_dist(x)
        context = x if self.cond_flow else None
        out = []
        for _ in range(samples):
            if use_mean:
                u = d.loc
            elif generator is None:
                u = d.sample()
            else:
                eps = torch.randn(d.loc.shape, generator=generator, device=d.loc.device, dtype=d.loc.dtype)
                u = d.loc + d.scale * eps
            out.append(self.to_probs(self.solve(u, context, steps))[:, 1:2])
        return torch.stack(out)

    # -- the repo's model interface ------------------------------------------
    def forward(self, x):
        """Logits of the deterministic sample (u = mu(x)), so `plain` inference and validation
        get one map. Flow-SSN emits probabilities, so they are turned back into logits."""
        p = self.sample_probs(x, samples=1, use_mean=True)[0].clamp(1e-6, 1 - 1e-6)
        return torch.log(p / (1 - p))

    def training_outputs(self, x, y, mc_samples: int = 1):
        """Logits phi(y_t, t) for `mc_samples` draws, the two-channel soft target, and statistics.

        y is the rater's coverage fraction in [0, 1]; the two-class target is [1 - y, y]. Each
        draw gets its own u and its own t ~ U(0, 1), exactly as in the reference."""
        b = x.shape[0]
        d = self.base_dist(x)
        y2 = torch.cat([1 - y, y], dim=1).float()
        context = x if self.cond_flow else None
        logits, stats = [], {
            "mu_abs": d.loc.abs().mean().item(), "sigma": d.scale.mean().item(),
        }
        for _ in range(mc_samples):
            u = d.rsample()
            t = torch.rand(b, device=x.device)
            y_t = self.interpolant(u, y2, t)
            logits.append(self.flow(y_t, t, context).float())
        return torch.stack(logits), y2, stats

    def optimizer_groups(self, lr: float) -> list[dict]:
        """The base net at lr, the flow net at lr * flow_lr_scale (1.0 reproduces the reference,
        which trains both at one rate)."""
        flow = list(self.flow.parameters())
        ids = {id(p) for p in flow}
        return [{"params": [p for p in self.parameters() if id(p) not in ids], "lr": lr},
                {"params": flow, "lr": lr * self.flow_lr_scale}]


def strip_output_dropout(net: UNet):
    """Remove MONAI's dropout from the UNet's output block: the top block of the up path
    (`net.model[-1]`, the transposed convolution to the output channels and its residual unit)."""
    for m in net.model[-1].modules():
        if isinstance(m, Convolution) and hasattr(m, "adn") and hasattr(m.adn, "D"):
            m.adn.D = torch.nn.Identity()


# Training loss notes from the original module:
# Training objective of the continuous Flow-SSN (Ribeiro et al., ICCV 2025); see docs/losses.md.
#
# $$\max_{\lambda,\theta}\ \mathbb{E}_{u \sim p(u \mid x)}\Big[\int_0^1 \log p\big(y \mid y_t\big)\,dt\Big],
#   \qquad y_t = (1-t)u + t\,y$$
#
# estimated with one $t \sim \mathcal{U}(0,1)$ per draw: the flow net has to predict the clean label
# from the interpolant at a random time, and its softmax is therefore $\mathbb{E}[y \mid y_t]$, which
# is what makes the inference ODE $dy_t = (\mathbb{E}[y \mid y_t] - u)\,dt$ valid.

class FlowSSNLoss:
    r"""Soft two-class cross-entropy of $\phi(y_t, t)$ against the rater's coverage fraction,
    averaged over voxels and over the batch.

    The reference scores a one-hot label with `OneHotCategorical.log_prob`. Our target is the
    *fraction* of the voxel inside the rater's contour, so the one-hot becomes $[1-y,\,y]$ and the
    log-likelihood becomes $\sum_k y_k \log \mathrm{softmax}(\eta)_k$ - the same quantity, equal to
    BCE on the foreground channel for two classes, and it keeps the partial-volume information
    that binarising would throw away.

    `mc_samples` > 1 draws that many $(u, t)$ pairs and combines them as the reference does, with
    an importance-weighted bound $\log \frac1M \sum_m \exp \ell_m$ rather than a plain mean; it
    also reports the spread between draws, which is the reference's `std` diagnostic.

    `dice_weight` adds a soft Dice term on the *predicted* foreground probability. Not in the
    paper; off by default. It is available because every other sample-based method here needed it
    to stop BCE-type objectives hedging into fuzzy samples (docs/losses.md), but note that here the
    objective is scored on the interpolant rather than on a segmentation, so it is a less natural
    fit and should be left at 0 unless samples come out visibly soft.
    """

    needs_model = True
    batch_fields = ()

    def __init__(self, mc_samples=1, dice_weight=0.0, dice_smooth=1.0):
        self.mc_samples = int(mc_samples)
        if self.mc_samples < 1:
            raise ValueError(f"mc_samples must be >= 1, got {mc_samples}")
        self.dice_weight, self.dice_smooth = float(dice_weight), float(dice_smooth)

    def __call__(self, model, image, target, extras):
        logits, y2, stats = model.training_outputs(image, target, self.mc_samples)
        logp = torch.log_softmax(logits, dim=2)                       # (M, B, K, ...)
        # sum_k y_k log p_k, averaged over voxels -> (M, B)
        ll = (y2[None] * logp).sum(dim=2).flatten(2).mean(2)
        spread = 0.0
        if self.mc_samples > 1:
            spread = ll.exp().std(dim=0).mean().item()
            ll = torch.logsumexp(ll, dim=0) - math.log(self.mc_samples)
        else:
            ll = ll[0]
        loss = -ll.mean()

        dice = torch.zeros((), device=loss.device)
        if self.dice_weight:
            p = logp[:, :, 1].exp()                                   # (M, B, ...)
            t = target[None, :, 0]
            dims = tuple(range(2, p.ndim))
            inter = (p * t).sum(dims)
            dice = (1 - (2 * inter + self.dice_smooth)
                    / (p.sum(dims) + t.sum(dims) + self.dice_smooth)).mean()
            loss = loss + self.dice_weight * dice

        terms = {"nll": -ll.mean().item(), "dice": dice.item(), "mc_spread": spread,
                 "mc_samples": self.mc_samples, **stats}
        return loss, terms


def build_flowssn(model_cfg):
    """FlowSSN3D from the [model] section of a Flow-SSN config (name = "flow_ssn3d")."""
    params = {k: v for k, v in model_cfg.items() if k != "name"}
    return FlowSSN3D(**params)


def build_flowssn_loss(loss_cfg):
    """FlowSSNLoss from the [loss] section of a Flow-SSN config (name = "flow_ssn")."""
    params = {k: v for k, v in loss_cfg.items() if k != "name"}
    return FlowSSNLoss(**params)
