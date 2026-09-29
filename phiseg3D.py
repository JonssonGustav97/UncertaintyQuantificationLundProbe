import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal, kl

from probabilisticUNet import ConvBlock3D, soft_clamp


# -----------------------
# Helpers
# -----------------------

def upsample_to(x, ref, mode="trilinear"):
    if mode == "nearest":
        return F.interpolate(x, size=ref.shape[2:], mode="nearest")
    return F.interpolate(x, size=ref.shape[2:], mode=mode, align_corners=False)


class GaussianHead(nn.Module):
    """
    ConvBlock -> 1x1x1 conv giving a diagonal Gaussian over a spatial latent
    map (B, zdim, D, H, W). The output conv starts at zero, so prior and
    posterior both begin at ~N(0, 1) and the KL starts at 0.
    """
    def __init__(self, in_ch, mid_ch, zdim, no_convs=2):
        super().__init__()
        self.zdim = zdim
        self.block = ConvBlock3D(in_ch, mid_ch, no_convs=no_convs)
        self.out = nn.Conv3d(mid_ch, 2 * zdim, kernel_size=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        # float32 from here on: the distribution and KL are too sensitive for bf16
        h = self.out(self.block(x)).float()
        mu = h[:, :self.zdim]
        log_sigma = soft_clamp(h[:, self.zdim:], -4.0, 2.0)
        return Normal(loc=mu, scale=torch.exp(log_sigma))


# -----------------------
# "finest" layout (first version of this file)
# -----------------------

class HierarchicalLatentNet(nn.Module):
    """
    Encoder over all resolution levels, then a top-down chain of latent levels
    p(z_l | z_{l+1}, x). Latent level l lives at resolution level l (0 = full
    resolution), so latent_levels=L puts latents on the L finest levels.
    Resolution levels coarser than the deepest latent only feed it context.
    NOTE: the original PHiSeg does the opposite (latents on the coarsest
    levels); see PHiSegLatentNet. Kept so checkpoints trained with it load.
    """
    def __init__(self, in_ch, num_filters, latent_levels, zdim, no_convs=2):
        super().__init__()
        R = len(num_filters)
        assert 1 <= latent_levels <= R, "latent_levels must be between 1 and len(num_filters)"
        self.L = latent_levels

        self.down_blocks = nn.ModuleList()
        self.downsamplers = nn.ModuleList()
        prev = in_ch
        for r, nf in enumerate(num_filters):
            if r > 0:
                self.downsamplers.append(nn.Conv3d(prev, prev, kernel_size=2, stride=2))
            self.down_blocks.append(ConvBlock3D(prev, nf, no_convs=no_convs))
            prev = nf

        # Upward context path from the coarsest level to the deepest latent level.
        self.context_blocks = nn.ModuleDict({
            str(r): ConvBlock3D(num_filters[r] + num_filters[r + 1], num_filters[r], no_convs=no_convs)
            for r in range(latent_levels - 1, R - 1)
        })

        self.heads = nn.ModuleList([
            GaussianHead(
                num_filters[l] + (zdim if l < latent_levels - 1 else 0),
                num_filters[l], zdim, no_convs=no_convs,
            )
            for l in range(latent_levels)
        ])

    def encode(self, x):
        feats = []
        h = x
        for r, block in enumerate(self.down_blocks):
            if r > 0:
                h = self.downsamplers[r - 1](h)
            h = block(h)
            feats.append(h)

        for r in reversed(range(self.L - 1, len(feats) - 1)):
            feats[r] = self.context_blocks[str(r)](
                torch.cat([feats[r], upsample_to(feats[r + 1], feats[r])], dim=1)
            )
        return feats[:self.L]

    def latents(self, feats, z_given=None, use_mean=False):
        """
        Walk the latent levels top-down. Each level is conditioned on the z of
        the level above: z_given if provided (the prior is evaluated along the
        posterior's samples during training), else its mean or a fresh sample.
        """
        dists = [None] * self.L
        zs = [None] * self.L
        for l in reversed(range(self.L)):
            inp = feats[l]
            if l < self.L - 1:
                inp = torch.cat([inp, upsample_to(zs[l + 1], inp)], dim=1)
            dists[l] = self.heads[l](inp)
            if z_given is not None:
                zs[l] = z_given[l]
            elif use_mean:
                zs[l] = dists[l].mean
            else:
                zs[l] = dists[l].rsample()
        return dists, zs


class LikelihoodNet(nn.Module):
    """
    Decoder for the "finest" layout. The image only reaches it through z.
    Logits are residual across levels: each level refines the upsampled
    logits of the level below; logits[0] is the full-resolution output.
    """
    def __init__(self, num_filters, latent_levels, zdim, num_classes, no_convs=2):
        super().__init__()
        L = latent_levels
        self.z_blocks = nn.ModuleList([
            ConvBlock3D(zdim, num_filters[l], no_convs=no_convs) for l in range(L)
        ])
        self.combine = nn.ModuleList([
            ConvBlock3D(num_filters[l] + num_filters[l + 1], num_filters[l], no_convs=no_convs)
            for l in range(L - 1)
        ])
        self.seg_heads = nn.ModuleList([
            nn.Conv3d(num_filters[l], num_classes, kernel_size=1) for l in range(L)
        ])

    def forward(self, zs):
        L = len(zs)
        logits = [None] * L
        h = self.z_blocks[L - 1](zs[L - 1])
        logits[L - 1] = self.seg_heads[L - 1](h)
        for l in reversed(range(L - 1)):
            h = self.combine[l](
                torch.cat([self.z_blocks[l](zs[l]), upsample_to(h, zs[l])], dim=1)
            )
            logits[l] = self.seg_heads[l](h) + upsample_to(logits[l + 1], zs[l])
        return logits


# -----------------------
# "original" layout (as in baumgach/PHiSeg-code)
# -----------------------

SIGMA_FLOOR = 1e-5   # softplus can underflow to 0 in the far negative range


class PHiSegEncoder3D(nn.Module):
    """Encoder of the original prior/posterior: three conv layers per
    resolution level, average pooling between levels."""
    def __init__(self, in_ch, num_filters, no_convs=3):
        super().__init__()
        self.blocks = nn.ModuleList()
        prev = in_ch
        for nf in num_filters:
            self.blocks.append(ConvBlock3D(prev, nf, no_convs=no_convs))
            prev = nf

    def forward(self, x):
        feats = []
        h = x
        for r, block in enumerate(self.blocks):
            if r > 0:
                h = F.avg_pool3d(h, kernel_size=2)
            h = block(h)
            feats.append(h)
        return feats


class PHiSegGaussian(nn.Module):
    """
    mu and sigma of one latent level as in the original: the coarsest level
    reads them straight off the encoder features (mu: 3x3x3 conv, sigma:
    1x1x1 conv); the other levels first pass the concatenation of encoder
    features and upsampled z through two conv layers, then 1x1x1 convs.
    sigma = softplus(.), as in the original.
    """
    def __init__(self, in_ch, mid_ch, zdim, top):
        super().__init__()
        if top:
            self.block = nn.Identity()
            self.mu = nn.Conv3d(in_ch, zdim, kernel_size=3, padding=1)
            self.sigma = nn.Conv3d(in_ch, zdim, kernel_size=1)
        else:
            self.block = ConvBlock3D(in_ch, mid_ch, no_convs=2)
            self.mu = nn.Conv3d(mid_ch, zdim, kernel_size=1)
            self.sigma = nn.Conv3d(mid_ch, zdim, kernel_size=1)

    def forward(self, x):
        h = self.block(x)
        # float32 from here on: the distribution and KL are too sensitive for bf16
        mu = self.mu(h).float()
        sigma = F.softplus(self.sigma(h).float()) + SIGMA_FLOOR
        return Normal(loc=mu, scale=sigma)


class ZUpsample(nn.Module):
    """Learned upsampling of a coarser z to the next finer latent level:
    trilinear x2, then two conv layers (bilinear + 2 convs in the original)."""
    def __init__(self, zdim, channels, no_convs=2):
        super().__init__()
        self.block = ConvBlock3D(zdim, channels, no_convs=no_convs)

    def forward(self, z, ref):
        return self.block(upsample_to(z, ref))


class PHiSegLatentNet(nn.Module):
    """
    Prior / posterior of the original PHiSeg. Latent level l lives at
    resolution level l + (R - L), so the L latent levels occupy the L
    COARSEST resolution levels; the R - L finest levels only feed the encoder.
    Level l is conditioned on z_{l+1} through a learned upsampling (ZUpsample).
    """
    def __init__(self, in_ch, num_filters, latent_levels, zdim, no_convs=3):
        super().__init__()
        R = len(num_filters)
        assert 1 <= latent_levels <= R, "latent_levels must be between 1 and len(num_filters)"
        self.L = latent_levels
        self.offset = R - latent_levels
        z_up_ch = zdim * num_filters[0]          # zdim_0 * n0 in the original

        self.encoder = PHiSegEncoder3D(in_ch, num_filters, no_convs=no_convs)
        self.z_ups = nn.ModuleList([
            ZUpsample(zdim, z_up_ch) for _ in range(latent_levels - 1)
        ])
        self.heads = nn.ModuleList([
            PHiSegGaussian(
                num_filters[l + self.offset] + (z_up_ch if l < latent_levels - 1 else 0),
                num_filters[l + self.offset], zdim, top=(l == latent_levels - 1),
            )
            for l in range(latent_levels)
        ])

    def encode(self, x):
        return self.encoder(x)[self.offset:]

    def latents(self, feats, z_given=None, use_mean=False):
        dists = [None] * self.L
        zs = [None] * self.L
        for l in reversed(range(self.L)):
            inp = feats[l]
            if l < self.L - 1:
                inp = torch.cat([inp, self.z_ups[l](zs[l + 1], inp)], dim=1)
            dists[l] = self.heads[l](inp)
            if z_given is not None:
                zs[l] = z_given[l]
            elif use_mean:
                zs[l] = dists[l].mean
            else:
                zs[l] = dists[l].rsample()
        return dists, zs


class PHiSegLikelihood(nn.Module):
    """
    Decoder of the original PHiSeg. Each z_l goes through two convs and is
    then upsampled (R - L) times (trilinear x2 + one conv each), which brings
    latent level l to resolution level l — the finest one to full resolution.
    An upward path then combines the levels, and every level produces logits,
    which are returned upsampled (nearest) to full resolution. The caller sums
    them coarse-to-fine (the "residual" outputs of the original).
    """
    def __init__(self, num_filters, latent_levels, zdim, num_classes, no_convs=2):
        super().__init__()
        L = latent_levels
        self.offset = len(num_filters) - latent_levels

        self.z_blocks = nn.ModuleList([
            ConvBlock3D(zdim, num_filters[l], no_convs=no_convs) for l in range(L)
        ])
        self.increase = nn.ModuleList([
            nn.ModuleList([ConvBlock3D(num_filters[l], num_filters[l], no_convs=1)
                           for _ in range(self.offset)])
            for l in range(L)
        ])
        self.ups_below = nn.ModuleList([
            ConvBlock3D(num_filters[l + 1], num_filters[l], no_convs=1) for l in range(L - 1)
        ])
        self.combine = nn.ModuleList([
            ConvBlock3D(2 * num_filters[l], num_filters[l], no_convs=no_convs) for l in range(L - 1)
        ])
        self.seg_heads = nn.ModuleList([
            nn.Conv3d(num_filters[l], num_classes, kernel_size=1) for l in range(L)
        ])

    def forward(self, zs, out_size):
        L = len(zs)
        post_z = []
        for l in range(L):
            h = self.z_blocks[l](zs[l])
            for block in self.increase[l]:
                h = block(F.interpolate(h, scale_factor=2, mode="trilinear", align_corners=False))
            post_z.append(h)

        post_c = [None] * L
        post_c[L - 1] = post_z[L - 1]
        for l in reversed(range(L - 1)):
            below = self.ups_below[l](upsample_to(post_c[l + 1], post_z[l]))
            post_c[l] = self.combine[l](torch.cat([post_z[l], below], dim=1))

        return [
            F.interpolate(self.seg_heads[l](post_c[l]), size=out_size, mode="nearest")
            for l in range(L)
        ]


# -----------------------
# PHiSeg 3D
# -----------------------

class PHiSeg3D(nn.Module):
    """
    3D PHiSeg (Baumgartner et al., MICCAI 2019, https://arxiv.org/abs/1906.04045).

    Differences to ProbabilisticUnet3D:
      - Latents are spatial maps on several resolution levels, not one global
        vector, so samples can vary locally (e.g. only at the apex).
      - Latent levels form a hierarchy: z_l is conditioned on z_{l+1}.
      - The segmentation is decoded from z alone, with no image skip path.
      - KL is summed over all latent levels and voxels.

    layout="original" follows baumgach/PHiSeg-code:
      - prior/posterior encoder: 3 convs per level, average pooling between
        levels; posterior input is the one-hot segmentation minus 0.5;
      - latents on the latent_levels coarsest of the len(num_filters)
        resolution levels (the original: 5 of 7, finest latent at 1/4 res);
      - coarsest latent: mu from a 3x3x3 conv and sigma from a 1x1x1 conv on
        the encoder features; other levels: 2 convs on [features, upsampled
        z], then 1x1x1 convs; sigma = softplus; default weight init;
      - z_{l+1} reaches level l through a learned upsampling (x2 + 2 convs);
      - decoder from z only: 2 convs per z, then (R - L) x (x2 + 1 conv) up to
        resolution level l, an upward path (x2 + 1 conv, concat, 2 convs), and
        logits per level upsampled (nearest) to full resolution and summed
        coarse-to-fine; with deep_supervision, CE against the full-resolution
        labels is applied to each of these partial sums, all weighted 1;
      - KL of latent level l (0 = finest latent) is weighted kl_level_base**l
        (the original uses 4**l in 2D).
    Deliberate 3D deviations: 3D convs and trilinear upsampling; GroupNorm
    instead of BatchNorm (batch size 1); decoder channels follow the
    resolution level (the original's upward path uses the channel count of a
    coarser level, which in 3D would put 64 channels at full resolution);
    sigma has a floor of SIGMA_FLOOR.
    layout="finest" is the first version of this file (latents on the finest
    levels, plain trilinear z upsampling, deep supervision at each level's own
    resolution); it is the default only so that older checkpoints, whose
    model_config lacks these keys, still load.

    Same interface as ProbabilisticUnet3D: forward(), elbo(), sample(),
    reconstruct(), and the attributes kl and reconstruction_loss.
    """
    def __init__(self, input_channels=1, num_classes=4, num_filters=None,
                 latent_levels=5, zdim=2, beta=1.0, deep_supervision=True,
                 no_convs_per_block=2, layout="finest", kl_level_base=1.0):
        super().__init__()
        if num_filters is None:
            num_filters = [16, 32, 64, 128, 256]
        assert layout in ("finest", "original")

        self.num_classes = num_classes
        self.latent_levels = latent_levels
        self.beta = beta
        self.deep_supervision = deep_supervision
        self.layout = layout
        self.kl_level_weights = [kl_level_base ** l for l in range(latent_levels)]

        if layout == "original":
            # Encoder: 3 convs per level as in the original; decoder: 2.
            self.prior = PHiSegLatentNet(
                input_channels, num_filters, latent_levels, zdim, no_convs=3)
            self.posterior = PHiSegLatentNet(
                input_channels + num_classes, num_filters, latent_levels, zdim, no_convs=3)
        else:
            self.prior = HierarchicalLatentNet(
                input_channels, num_filters, latent_levels, zdim, no_convs_per_block)
            self.posterior = HierarchicalLatentNet(
                input_channels + num_classes, num_filters, latent_levels, zdim, no_convs_per_block)
        if layout == "original":
            self.likelihood = PHiSegLikelihood(
                num_filters, latent_levels, zdim, num_classes, no_convs_per_block)
        else:
            self.likelihood = LikelihoodNet(
                num_filters, latent_levels, zdim, num_classes, no_convs_per_block)

    # --------------------------------------------------
    # Core forward pass
    # --------------------------------------------------

    def forward(self, patch, segm=None, training=True):
        """
        training=True  — posterior (needs segm) + prior along the posterior's samples
        training=False — prior encoder features only (inference)
        """
        self.out_size = patch.shape[2:]
        self.prior_feats = self.prior.encode(patch)
        if training:
            assert segm is not None, "segm required during training"
            segm_onehot = F.one_hot(segm.squeeze(1).long(), num_classes=self.num_classes)
            segm_onehot = segm_onehot.permute(0, 4, 1, 2, 3).to(patch.dtype)
            if self.layout == "original":
                segm_onehot = segm_onehot - 0.5      # centred, as in the original
            self.posterior_feats = self.posterior.encode(torch.cat([patch, segm_onehot], dim=1))
            self.posterior_dists, self.z_posterior = self.posterior.latents(self.posterior_feats)
            self.prior_dists, _ = self.prior.latents(self.prior_feats, z_given=self.z_posterior)

    def decode(self, zs):
        """Full-resolution logits for every level; [0] is the final output.
        For the original layout these are the coarse-to-fine partial sums."""
        if self.layout == "original":
            s = self.likelihood(zs, self.out_size)
            accum = [None] * len(s)
            accum[-1] = s[-1]
            for l in reversed(range(len(s) - 1)):
                accum[l] = accum[l + 1] + s[l]
            return accum
        return self.likelihood(zs)

    # --------------------------------------------------
    # Sampling — inference
    # --------------------------------------------------

    def sample(self, use_mean=False):
        """
        Draw one sample from the prior hierarchy and decode it (full-res logits).
        Usage: call forward(patch, training=False) once, then sample() N times.
        """
        _, zs = self.prior.latents(self.prior_feats, use_mean=use_mean)
        return self.decode(zs)[0]

    def reconstruct(self, use_posterior_mean=False):
        if use_posterior_mean:
            _, zs = self.posterior.latents(self.posterior_feats, use_mean=True)
        else:
            zs = self.z_posterior
        return self.decode(zs)[0]

    # --------------------------------------------------
    # ELBO — training objective
    # --------------------------------------------------

    def elbo(self, segm):
        """
        loss = CE_full + CE_deep_supervision + beta * sum_l w_l * KL_l

        CE is summed over voxels (averaged over the batch), as in
        ProbabilisticUnet3D, so beta is on the same scale. kl_levels and kl
        are unweighted (for logging); the loss uses the weights w_l.
        Deep supervision: original layout — CE of each coarser partial sum
        against the full-resolution labels; finest layout — CE of each level's
        logits against average-pooled one-hot labels at its own resolution.
        """
        B = segm.shape[0]

        self.kl_levels = [
            kl.kl_divergence(q, p).sum(dim=[1, 2, 3, 4]).mean()
            for q, p in zip(self.posterior_dists, self.prior_dists)
        ]
        self.kl = sum(self.kl_levels)
        kl_weighted = sum(w * k for w, k in zip(self.kl_level_weights, self.kl_levels))

        logits = self.decode(self.z_posterior)
        self.reconstruction = logits[0]

        target = segm.squeeze(1).long()
        self.reconstruction_loss = F.cross_entropy(
            logits[0].float(), target, reduction="sum"
        ) / B

        self.deep_sup_loss = torch.zeros((), device=segm.device)
        if self.deep_supervision:
            if self.layout == "original":
                for l in range(1, len(logits)):
                    self.deep_sup_loss = self.deep_sup_loss + F.cross_entropy(
                        logits[l].float(), target, reduction="sum"
                    ) / B
            else:
                onehot = F.one_hot(target, num_classes=self.num_classes)
                onehot = onehot.permute(0, 4, 1, 2, 3).float()
                for l in range(1, len(logits)):
                    soft = F.adaptive_avg_pool3d(onehot, logits[l].shape[2:])
                    self.deep_sup_loss = self.deep_sup_loss + F.cross_entropy(
                        logits[l].float(), soft, reduction="sum"
                    ) / B

        return self.reconstruction_loss + self.deep_sup_loss + self.beta * kl_weighted
