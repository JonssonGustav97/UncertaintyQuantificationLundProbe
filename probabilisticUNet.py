import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal, Independent, kl
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# -----------------------
# Initialisers & helpers
# -----------------------

def init_weights(m):
    if isinstance(m, (nn.Conv3d, nn.ConvTranspose3d, nn.Linear)):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)


def init_weights_orthogonal(m):
    if isinstance(m, (nn.Conv3d, nn.ConvTranspose3d, nn.Linear)):
        nn.init.orthogonal_(m.weight)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)


def soft_clamp(x, lo, hi):
    """Smoothly squash x into (lo, hi) with tanh. Close to the identity around
    the middle of the range and, unlike torch.clamp, never has zero gradient.
    Used on log_sigma: the lower bound prevents variance collapse, the upper
    bound prevents KL explosion. (-4, 2) gives sigma in ~(0.018, 7.4)."""
    mid  = (hi + lo) / 2
    half = (hi - lo) / 2
    return mid + half * torch.tanh((x - mid) / half)


def l2_regularisation(m):
    l2_reg = None
    for W in m.parameters():
        l2_reg = W.norm(2) if l2_reg is None else l2_reg + W.norm(2)
    return l2_reg


# -----------------------
# Building blocks
# -----------------------

class ConvBlock3D(nn.Module):
    """
    (Conv3d -> GroupNorm -> ReLU) x no_convs.

    GroupNorm instead of BatchNorm because ProbUNet trains at batch_size=1,
    where BatchNorm statistics are meaningless.
    num_groups falls back gracefully for small channel counts.
    """
    def __init__(self, in_ch, out_ch, no_convs=2, padding=1):
        super().__init__()
        layers = []
        for i in range(no_convs):
            ch_in = in_ch if i == 0 else out_ch
            num_groups = min(8, out_ch)
            while out_ch % num_groups != 0:
                num_groups //= 2
            layers += [
                nn.Conv3d(ch_in, out_ch, kernel_size=3, padding=padding),
                nn.GroupNorm(num_groups, out_ch),
                nn.ReLU(inplace=True),
            ]
        self.block = nn.Sequential(*layers)
        self.block.apply(init_weights)

    def forward(self, x):
        return self.block(x)


# -----------------------
# U-Net backbone
# -----------------------

class Unet3D(nn.Module):
    def __init__(self, in_ch, out_ch, num_filters=None, apply_last_layer=False, padding=True):
        super().__init__()
        if num_filters is None:
            num_filters = [32, 64, 128, 192]

        self.padding = 1 if padding else 0
        self.down_blocks = nn.ModuleList()
        self.downsamplers = nn.ModuleList()
        self.up_blocks = nn.ModuleList()

        # Encoder: conv block + strided conv downsampler between levels.
        # Strided conv is learnable unlike AvgPool and preserves more information.
        # The deepest level is the bottleneck and is not downsampled.
        prev_ch = in_ch
        for i, nf in enumerate(num_filters):
            self.down_blocks.append(ConvBlock3D(prev_ch, nf, no_convs=3, padding=self.padding))
            if i < len(num_filters) - 1:
                self.downsamplers.append(nn.Conv3d(nf, nf, kernel_size=2, stride=2))
            prev_ch = nf

        # Decoder
        reversed_filters = list(reversed(num_filters))
        for i in range(len(reversed_filters) - 1):
            up_out_ch = reversed_filters[i + 1]
            self.up_blocks.append(nn.ModuleDict({
                "up": nn.ConvTranspose3d(reversed_filters[i], up_out_ch, kernel_size=2, stride=2),
                "conv": ConvBlock3D(up_out_ch * 2, up_out_ch, no_convs=3, padding=self.padding),
            }))

        self.channel_reduce = nn.Conv3d(num_filters[0], num_filters[0], kernel_size=1)
        self.final_conv = nn.Conv3d(num_filters[0], out_ch, kernel_size=1)
        self.apply(init_weights)

    def forward(self, x, apply_last_layer=False):
        encs = []
        out = x

        for i, block in enumerate(self.down_blocks):
            out = block(out)
            encs.append(out)
            if i < len(self.downsamplers):
                out = self.downsamplers[i](out)

        for i, up in enumerate(self.up_blocks):
            out = up["up"](out)
            enc = encs[-2 - i]

            if out.shape[2:] != enc.shape[2:]:
                d = min(out.shape[2], enc.shape[2])
                h = min(out.shape[3], enc.shape[3])
                w = min(out.shape[4], enc.shape[4])
                out = out[:, :, :d, :h, :w]
                enc = enc[:, :, :d, :h, :w]

            out = torch.cat([enc, out], dim=1)
            out = up["conv"](out)

        out = self.channel_reduce(out)
        if apply_last_layer:
            return self.final_conv(out)
        return out


# -----------------------
# Prior / Posterior encoder
# -----------------------

class Encoder3D(nn.Module):
    """
    Convolutional encoder used by both prior and posterior.
    Downsampling via strided conv (learnable) instead of AvgPool.
    GroupNorm for stability at batch_size=1.
    """
    def __init__(self, input_channels, num_filters, no_convs_per_block, padding=True):
        super().__init__()
        layers = []
        for i, out_ch in enumerate(num_filters):
            in_ch = input_channels if i == 0 else num_filters[i - 1]

            if i != 0:
                layers.append(nn.Conv3d(in_ch, in_ch, kernel_size=2, stride=2))

            num_groups = min(8, out_ch)
            while out_ch % num_groups != 0:
                num_groups //= 2

            layers += [
                nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=(1 if padding else 0)),
                nn.GroupNorm(num_groups, out_ch),
                nn.ReLU(inplace=True),
            ]
            for _ in range(no_convs_per_block - 1):
                layers += [
                    nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=(1 if padding else 0)),
                    nn.GroupNorm(num_groups, out_ch),
                    nn.ReLU(inplace=True),
                ]

        self.layers = nn.Sequential(*layers)
        self.layers.apply(init_weights)

    def forward(self, x):
        return self.layers(x)


def segm_probs(segm, num_classes):
    """Segmentation -> (B, num_classes, D, H, W) float class probabilities.

    (B, 1, ...) class indices become one-hot; a (B, num_classes, ...) float
    tensor is taken as it is — soft targets, e.g. organ_labels.to_soft_target
    with the voxel fraction inside the contour. Used for the posterior input and
    as the cross-entropy target (F.cross_entropy accepts probabilities)."""
    if segm.is_floating_point() and segm.shape[1] == num_classes:
        return segm.float()
    return F.one_hot(segm.squeeze(1).long(), num_classes=num_classes).movedim(-1, 1).float()


class AxisAlignedConvGaussian3D(nn.Module):
    """
    Encodes image (+ optional one-hot segmentation for posterior) into a
    diagonal Gaussian distribution in the latent space.

    Fix vs previous version: posterior receives one-hot segmentation
    (B, num_classes, D, H, W) instead of raw integer indices, so the encoder
    sees meaningful per-class probability maps.
    """
    def __init__(self, input_channels, num_filters, no_convs_per_block,
                 latent_dim, num_classes, posterior=False):
        super().__init__()
        self.latent_dim = latent_dim
        self.posterior = posterior
        self.num_classes = num_classes

        enc_in_ch = input_channels + num_classes if posterior else input_channels
        self.encoder = Encoder3D(enc_in_ch, num_filters, no_convs_per_block, padding=True)

        self.conv_layer = nn.Conv3d(num_filters[-1], 2 * latent_dim, kernel_size=1)
        nn.init.kaiming_normal_(self.conv_layer.weight, mode='fan_in', nonlinearity='relu')
        nn.init.normal_(self.conv_layer.bias)

    def forward(self, image, segm=None):
        if self.posterior:
            assert segm is not None, "Posterior requires segmentation"
            # class indices -> one-hot, or soft class probabilities as given
            x = torch.cat([image, segm_probs(segm, self.num_classes).to(image.dtype)], dim=1)
        else:
            x = image

        encoding = self.encoder(x)
        encoding = encoding.mean(dim=[2, 3, 4], keepdim=True)      # global spatial avg -> (B, C, 1, 1, 1)
        # float32 from here on: the distribution and KL are too sensitive for bf16
        mu_log_sigma = self.conv_layer(encoding).flatten(1).float()  # (B, 2*latent)

        mu        = mu_log_sigma[:, :self.latent_dim]
        log_sigma = soft_clamp(mu_log_sigma[:, self.latent_dim:], -4.0, 2.0)

        return Independent(Normal(loc=mu, scale=torch.exp(log_sigma)), 1)


# -----------------------
# Fcomb
# -----------------------

class Fcomb3D(nn.Module):
    """
    Combines U-Net feature map with latent sample z via concatenation,
    then 1x1x1 convolutions produce final logits.

    Orthogonal initialisation is applied explicitly here — NOT via self.apply()
    which would overwrite with xavier from a parent module.
    """
    def __init__(self, num_filters, latent_dim, num_classes, no_convs_fcomb):
        super().__init__()
        self.latent_dim = latent_dim
        feat_ch = num_filters[0]

        layers = [
            nn.Conv3d(feat_ch + latent_dim, feat_ch, kernel_size=1),
            nn.ReLU(inplace=True),
        ]
        for _ in range(no_convs_fcomb - 2):
            layers += [
                nn.Conv3d(feat_ch, feat_ch, kernel_size=1),
                nn.ReLU(inplace=True),
            ]
        self.layers = nn.Sequential(*layers)
        self.last_layer = nn.Conv3d(feat_ch, num_classes, kernel_size=1)

        # Explicit orthogonal init — not via self.apply() to avoid being overwritten
        self.layers.apply(init_weights_orthogonal)
        self.last_layer.apply(init_weights_orthogonal)

    def forward(self, feature_map, z):
        B, C, D, H, W = feature_map.shape
        z = z.view(B, self.latent_dim, 1, 1, 1).expand(-1, -1, D, H, W)
        x = torch.cat([feature_map, z], dim=1)
        return self.last_layer(self.layers(x))


# -----------------------
# Probabilistic U-Net 3D
# -----------------------

class ProbabilisticUnet3D(nn.Module):
    """
    3D Probabilistic U-Net (Kohl et al. https://arxiv.org/abs/1806.05034).

    Key fixes vs previous version:
      - GroupNorm throughout (stable at batch_size=1, unlike BatchNorm)
      - Strided conv downsampling (learnable, vs AvgPool)
      - Posterior receives one-hot segmentation (vs raw class indices)
      - Orthogonal init on fcomb applied correctly (not overwritten by xavier)
      - ELBO uses softmax cross-entropy summed over voxels, matching the paper
          and the softmax/argmax used at inference, so beta is on the right
          scale (an averaged loss would be ~4M x smaller, making beta ~0)
      - L2 regularisation on prior/posterior/fcomb as in reference implementation
    """
    def __init__(self, input_channels=1, num_classes=4,
                 num_filters=None, latent_dim=6,
                 no_convs_fcomb=4, beta=10.0):
        super().__init__()
        if num_filters is None:
            num_filters = [32, 64, 128, 192]

        self.num_classes = num_classes
        self.beta = beta
        no_convs_per_block = 3

        self.unet = Unet3D(input_channels, num_classes, num_filters,
                           apply_last_layer=False, padding=True).to(device)

        self.prior = AxisAlignedConvGaussian3D(
            input_channels, num_filters, no_convs_per_block,
            latent_dim, num_classes, posterior=False
        ).to(device)

        self.posterior = AxisAlignedConvGaussian3D(
            input_channels, num_filters, no_convs_per_block,
            latent_dim, num_classes, posterior=True
        ).to(device)

        self.fcomb = Fcomb3D(num_filters, latent_dim, num_classes, no_convs_fcomb).to(device)

    def load_state_dict(self, state_dict, strict=True, **kwargs):
        # Older checkpoints also hold a downsampler after the deepest UNet level,
        # whose output was never used. It no longer exists, so drop its weights.
        unused = f"unet.downsamplers.{len(self.unet.down_blocks) - 1}."
        state_dict = {k: v for k, v in state_dict.items() if not k.startswith(unused)}
        return super().load_state_dict(state_dict, strict=strict, **kwargs)

    # --------------------------------------------------
    # Core forward pass
    # --------------------------------------------------

    def forward(self, patch, segm=None, training=True):
        """
        training=True  — build posterior (needs segm) + prior + UNet features
        training=False — build only prior + UNet features (inference)
        """
        if training:
            assert segm is not None, "segm required during training"
            self.posterior_latent_space = self.posterior(patch, segm)
        self.prior_latent_space = self.prior(patch)
        self.unet_features = self.unet(patch, apply_last_layer=False)

    # --------------------------------------------------
    # Sampling — inference
    # --------------------------------------------------

    def sample(self):
        """
        Draw one sample from the prior and decode it.
        Usage: call forward(patch, training=False) once, then sample() N times.
        """
        z = self.prior_latent_space.rsample()
        self.z_prior_sample = z
        return self.fcomb(self.unet_features, z)

    # --------------------------------------------------
    # Reconstruction from posterior (used inside elbo)
    # --------------------------------------------------

    def reconstruct(self, use_posterior_mean=False, z_posterior=None):
        if use_posterior_mean:
            z_posterior = self.posterior_latent_space.mean
        assert z_posterior is not None, "Provide z_posterior or set use_posterior_mean=True"
        return self.fcomb(self.unet_features, z_posterior)

    # --------------------------------------------------
    # KL(posterior || prior)
    # --------------------------------------------------

    def kl_divergence(self):
        return kl.kl_divergence(self.posterior_latent_space, self.prior_latent_space)

    # --------------------------------------------------
    # ELBO — training objective
    # --------------------------------------------------

    def elbo(self, segm, reconstruct_posterior_mean=False):
        """
        loss = reconstruction_loss + beta * KL + 1e-5 * L2_reg

        Reconstruction: softmax cross-entropy summed over all voxels (averaged
        over the batch), matching the paper. Unweighted — no class weights.
        An averaged loss would be ~4 million times smaller than the paper
        assumes, making beta effectively 0; summed, beta is on the right scale.
        """
        z_posterior = self.posterior_latent_space.rsample()

        self.kl = self.kl_divergence().mean()

        self.reconstruction = self.reconstruct(
            use_posterior_mean=reconstruct_posterior_mean,
            z_posterior=z_posterior,
        )

        # Class order matches convert_labels: 0=bg, 1=prostate, 2=rectum, 3=urethra.
        # The target may be soft (class probabilities), see segm_probs.
        self.reconstruction_loss = F.cross_entropy(
            self.reconstruction.float(), segm_probs(segm, self.num_classes), reduction="sum"
        ) / segm.shape[0]

        self.reg_loss = (
            l2_regularisation(self.posterior) +
            l2_regularisation(self.prior) +
            l2_regularisation(self.fcomb.layers)
        )

        return self.reconstruction_loss + self.beta * self.kl + 1e-5 * self.reg_loss