# probunet3d.py
# 3D adaptation of the provided 2D Probabilistic U-Net implementation.
# Assumes init_weights and init_weights_orthogonal_normal are available (same as your 2D code).

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal, Independent, kl
import numpy as np
from losses import DiceCELoss

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def init_weights(m):
    """Applies Xavier uniform initialization to Conv and Linear layers."""
    if isinstance(m, (nn.Conv3d, nn.ConvTranspose3d, nn.Linear)):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)


def soft_dice_loss(pred, target, smooth=1e-5):
    """
    pred: (B, C, H, W)
    target: (B,H,W) OR (B,1,H,W) OR (B,1,1,H,W)
    """

    pred = torch.softmax(pred, dim=1)
    while target.ndim > 3:
        target = target.squeeze(1)

    target = target.long()
    target_onehot = torch.nn.functional.one_hot(target, num_classes=pred.shape[1])
    if target_onehot.ndim == 5:
        target_onehot = target_onehot.squeeze(1)

    target_onehot = target_onehot.permute(0, 3, 1, 2).contiguous().float()
    dims = (0, 2, 3)
    intersection = torch.sum(pred * target_onehot, dims)
    union = torch.sum(pred + target_onehot, dims)
    dice = (2.0 * intersection + smooth) / (union + smooth)

    return 1 - dice.mean()


def init_weights_orthogonal_normal(m):
    """Applies orthogonal initialization to Conv and Linear layers."""
    if isinstance(m, (nn.Conv3d, nn.ConvTranspose3d, nn.Linear)):
        nn.init.orthogonal_(m.weight)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)


# -----------------------
# Simple 3D U-Net backbone
# -----------------------
class ConvBlock3D(nn.Module):
    def __init__(self, in_ch, out_ch, no_convs=2, padding=1):
        super().__init__()
        layers = []
        layers.append(nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=padding))
        layers.append(nn.ReLU(inplace=True))
        for _ in range(no_convs - 1):
            layers.append(nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=padding))
            layers.append(nn.ReLU(inplace=True))
        self.block = nn.Sequential(*layers)
        self.block.apply(init_weights)

    def forward(self, x):
        return self.block(x)


class Unet3D(nn.Module):

    def __init__(
        self,
        in_ch,
        out_ch,
        num_filters=[32, 64, 128, 192],
        initializers=None,
        apply_last_layer=False,
        padding=True,
    ):
        super().__init__()

        self.in_ch = in_ch
        self.out_ch = out_ch
        self.num_filters = num_filters
        self.padding = 1 if padding else 0

        self.down_blocks = nn.ModuleList()
        self.up_blocks = nn.ModuleList()

        self.pool = nn.AvgPool3d(2)

        prev_ch = in_ch
        for nf in num_filters:
            self.down_blocks.append(
                ConvBlock3D(prev_ch, nf, no_convs=3, padding=self.padding)
            )
            prev_ch = nf

        reversed_filters = list(reversed(num_filters))

        for i in range(len(reversed_filters) - 1):

            up_out_ch = reversed_filters[i + 1]

            self.up_blocks.append(
                nn.ModuleDict(
                    {
                        "up": nn.ConvTranspose3d(
                            reversed_filters[i], up_out_ch, kernel_size=2, stride=2
                        ),
                        "conv": ConvBlock3D(
                            up_out_ch * 2, up_out_ch, no_convs=3, padding=self.padding
                        ),
                    }
                )
            )

        self.channel_reduce = nn.Conv3d(num_filters[0], num_filters[0], kernel_size=1)

        self.final_conv = nn.Conv3d(num_filters[0], out_ch, 1)

        self.apply(init_weights)

    def forward(self, x, apply_last_layer=False):

        encs = []
        out = x

        for block in self.down_blocks:
            out = block(out)
            encs.append(out)
            out = self.pool(out)

        out = encs[-1]

        for i, up in enumerate(self.up_blocks):

            out = up["up"](out)

            enc = encs[-2 - i]

            if out.shape[2:] != enc.shape[2:]:
                min_d = min(out.shape[2], enc.shape[2])
                min_h = min(out.shape[3], enc.shape[3])
                min_w = min(out.shape[4], enc.shape[4])

                out = out[:, :, :min_d, :min_h, :min_w]
                enc = enc[:, :, :min_d, :min_h, :min_w]

            out = torch.cat([enc, out], dim=1)

            out = up["conv"](out)

        out = self.channel_reduce(out)

        if apply_last_layer:
            return self.final_conv(out)

        return out


# -----------------------
# Encoder for prior/posterior (3D)
# -----------------------
class Encoder3D(nn.Module):
    """
    Similar to 2D Encoder but using 3D convs and AvgPool3d.
    """

    def __init__(
        self,
        input_channels,
        num_filters,
        no_convs_per_block,
        initializers,
        padding=True,
        posterior=False,
    ):
        super(Encoder3D, self).__init__()
        self.input_channels = input_channels
        if posterior:
            self.input_channels += 1

        layers = []
        for i in range(len(num_filters)):
            input_dim = self.input_channels if i == 0 else output_dim
            output_dim = num_filters[i]

            if i != 0:
                layers.append(nn.AvgPool3d(kernel_size=2, stride=2, padding=0))

            layers.append(
                nn.Conv3d(
                    input_dim, output_dim, kernel_size=3, padding=(1 if padding else 0)
                )
            )
            layers.append(nn.ReLU(inplace=True))

            for _ in range(no_convs_per_block - 1):
                layers.append(
                    nn.Conv3d(
                        output_dim,
                        output_dim,
                        kernel_size=3,
                        padding=(1 if padding else 0),
                    )
                )
                layers.append(nn.ReLU(inplace=True))

        self.layers = nn.Sequential(*layers)
        self.layers.apply(init_weights)

    def forward(self, input):
        return self.layers(input)


# -----------------------
# Axis Aligned Gaussian (3D)
# -----------------------
class AxisAlignedConvGaussian3D(nn.Module):
    def __init__(
        self,
        input_channels,
        num_filters,
        no_convs_per_block,
        latent_dim,
        initializers,
        posterior=False,
    ):
        super(AxisAlignedConvGaussian3D, self).__init__()
        self.input_channels = input_channels
        self.num_filters = num_filters
        self.no_convs_per_block = no_convs_per_block
        self.latent_dim = latent_dim
        self.posterior = posterior
        self.encoder = Encoder3D(
            self.input_channels,
            self.num_filters,
            self.no_convs_per_block,
            initializers,
            padding=True,
            posterior=self.posterior,
        )
        self.conv_layer = nn.Conv3d(
            num_filters[-1], 2 * self.latent_dim, kernel_size=1, stride=1
        )
        nn.init.kaiming_normal_(
            self.conv_layer.weight, mode="fan_in", nonlinearity="relu"
        )
        nn.init.normal_(self.conv_layer.bias)
        # Initialize posterior/prior to start near each other: mu=0, log_sigma=-2
        # This prevents KL from exploding at initialization and helps reconstruction learning
        with torch.no_grad():
            self.conv_layer.bias[:self.latent_dim].fill_(0.0)
            self.conv_layer.bias[self.latent_dim:].fill_(-2.0)

    def forward(self, input, segm=None):
        # concatenate segmentation if provided
        if segm is not None:
            input = torch.cat((input, segm), dim=1)

        encoding = self.encoder(input)  # B x C x D x H x W

        # global spatial mean over D,H,W -> B x C x 1 x 1 x 1
        encoding = torch.mean(encoding, dim=2, keepdim=True)
        encoding = torch.mean(encoding, dim=3, keepdim=True)
        encoding = torch.mean(encoding, dim=4, keepdim=True)

        mu_log_sigma = self.conv_layer(encoding)  # B x (2*latent) x 1 x 1 x 1
        mu_log_sigma = torch.squeeze(mu_log_sigma, dim=4)
        mu_log_sigma = torch.squeeze(mu_log_sigma, dim=3)
        mu_log_sigma = torch.squeeze(mu_log_sigma, dim=2)
        # mu_log_sigma is B x (2*latent)
        mu = mu_log_sigma[:, : self.latent_dim]
        log_sigma = mu_log_sigma[:, self.latent_dim :]
        log_sigma = torch.clamp(log_sigma, -5.0, 2.0)
        dist = Independent(Normal(loc=mu, scale=torch.exp(log_sigma)), 1)
        return dist


class Fcomb3D(nn.Module):

    def __init__(
        self,
        num_filters,
        latent_dim,
        num_output_channels,
        num_classes,
        no_convs_fcomb,
        initializers,
    ):

        super().__init__()

        self.num_filters = num_filters
        self.latent_dim = latent_dim

        layers = []

        layers.append(
            nn.Conv3d(num_filters[0] + latent_dim, num_filters[0], kernel_size=1)
        )

        layers.append(nn.ReLU(inplace=True))

        for _ in range(no_convs_fcomb - 2):

            layers.append(nn.Conv3d(num_filters[0], num_filters[0], kernel_size=1))

            layers.append(nn.ReLU(inplace=True))

        self.layers = nn.Sequential(*layers)

        self.last_layer = nn.Conv3d(num_filters[0], num_classes, kernel_size=1)

        self.apply(init_weights)

    def forward(self, feature_map, z):

        # feature_map: [B, C, D, H, W]
        # z: [B, latent_dim]

        B, C, D, H, W = feature_map.shape

        z = z.view(B, self.latent_dim, 1, 1, 1)

        # broadcast latent vector
        z = z.expand(-1, -1, D, H, W)

        x = torch.cat([feature_map, z], dim=1)

        x = self.layers(x)

        return self.last_layer(x)


# -----------------------
# Probabilistic U-Net 3D
# -----------------------
class ProbabilisticUnet3D(nn.Module):
    def __init__(
        self,
        input_channels=1,
        num_classes=1,
        num_filters=[32, 64, 128, 192],
        latent_dim=6,
        no_convs_fcomb=4,
        beta=10.0,
    ):
        super(ProbabilisticUnet3D, self).__init__()
        self.input_channels = input_channels
        self.num_classes = num_classes
        self.num_filters = num_filters
        self.latent_dim = latent_dim
        self.no_convs_per_block = 3
        self.no_convs_fcomb = no_convs_fcomb
        self.initializers = {"w": "he_normal", "b": "normal"}
        self.beta = beta
        # self.reconstruction_loss_fn = DiceCELoss(dice_weight=1.0, bce_weight=1.0)
        self.reconstruction_loss_fn = DiceCELoss(
            dice_weight=1.0, bce_weight=1.0, class_weights=None
        )

        self.unet = Unet3D(
            self.input_channels,
            self.num_classes,
            self.num_filters,
            self.initializers,
            apply_last_layer=False,
            padding=True,
        ).to(device)

        self.prior = AxisAlignedConvGaussian3D(
            self.input_channels,
            self.num_filters,
            self.no_convs_per_block,
            self.latent_dim,
            self.initializers,
        ).to(device)
        self.posterior = AxisAlignedConvGaussian3D(
            self.input_channels,
            self.num_filters,
            self.no_convs_per_block,
            self.latent_dim,
            self.initializers,
            posterior=True,
        ).to(device)
        self.fcomb = Fcomb3D(
            self.num_filters,
            self.latent_dim,
            self.input_channels,
            self.num_classes,
            self.no_convs_fcomb,
            {"w": "orthogonal", "b": "normal"},
        ).to(device)

    def forward(self, patch, segm=None, training=True):
        # Build the posterior whenever labels are available so validation can
        # still compute the ELBO under torch.no_grad().
        if segm is not None:
            self.posterior_latent_space = self.posterior.forward(patch, segm)
        self.prior_latent_space = self.prior.forward(patch)
        self.unet_features = self.unet.forward(patch, False)

    def sample(self, testing=False):
        if testing is False:
            z_prior = self.prior_latent_space.rsample()
            self.z_prior_sample = z_prior
        else:
            z_prior = self.prior_latent_space.sample()
            self.z_prior_sample = z_prior
        return self.fcomb.forward(self.unet_features, z_prior)

    def reconstruct(
        self,
        use_posterior_mean=False,
        calculate_posterior=False,
        z_posterior=None,
        use_prior_mean=False,
    ):
        if use_prior_mean:
            z_posterior = self.prior_latent_space.mean
        elif use_posterior_mean:
            z_posterior = self.posterior_latent_space.mean
        else:
            if calculate_posterior:
                z_posterior = self.posterior_latent_space.rsample()
        return self.fcomb.forward(self.unet_features, z_posterior)

    def kl_divergence(self, analytic=True, calculate_posterior=False, z_posterior=None):
        if analytic:
            kl_div = kl.kl_divergence(
                self.posterior_latent_space, self.prior_latent_space
            )
        else:
            if calculate_posterior:
                z_posterior = self.posterior_latent_space.rsample()
            log_posterior_prob = self.posterior_latent_space.log_prob(z_posterior)
            log_prior_prob = self.prior_latent_space.log_prob(z_posterior)
            kl_div = log_posterior_prob - log_prior_prob
        return kl_div

    def elbo(self, segm, analytic_kl=True, reconstruct_posterior_mean=False):
        z_posterior = self.posterior_latent_space.rsample()

        self.kl = torch.mean(
            self.kl_divergence(
                analytic=analytic_kl, calculate_posterior=False, z_posterior=z_posterior
            )
        )

        self.reconstruction = self.reconstruct(
            use_posterior_mean=reconstruct_posterior_mean,
            calculate_posterior=False,
            z_posterior=z_posterior,
        )

        if segm.ndim == 5:
            segm = segm.squeeze(1)
        self.ce_loss, self.dice_loss, self.reconstruction_loss = (
            self.reconstruction_loss_fn(self.reconstruction, segm)
        )

        loss = self.reconstruction_loss + self.beta * self.kl

        return loss
