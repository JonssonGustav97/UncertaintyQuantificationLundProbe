"""
Optimiser, schedule and validation shared by train_UNet.py,
train_conditioned_ensemble.py and train_FlowSSN.py, set up as in
DrDryg/lundprobe-uncertainty (src/lpu/training/loop.py, configs/base.toml):

    optimiser   AdamW, lr 1e-3, weight decay 1e-5
    schedule    cosine annealing of the lr over all epochs (200), no plateau steps
    validation  every epoch: whole validation volumes, one deterministic pass,
                scored by the BCE between the predicted probability and the
                annotators' mean (a proper score; MSE and Dice are logged too)
    selection   best_model = lowest validation loss
    stopping    after 50 epochs without improvement

The validation set has one item per patient with all its annotators
(dataloader_crop.get_val_patient_loader), so the target is the rater mean,
the same quantity the evaluation scores against.
"""
import torch

LR = 1e-3
WEIGHT_DECAY = 1e-5
EPOCHS = 200
VAL_EVERY = 1
VAL_PATIENCE = 50            # in validations = epochs (validated every epoch)
SELECT_ON = "bce"            # validate_patients key that picks best_model and drives stopping


ARCHS = ["unet", "basicunet"]


def build_seg_net(arch, in_channels, out_channels, channels, dropout, norm="instance",
                  num_res_units=2):
    """The segmentation network, as train_UNet.py trains it and predict_v2.py
    loads it.

    unet       MONAI UNet. Upsamples with kernel 3 / stride 2 transposed convs
               (checkerboard); with num_res_units > 0 it ends in norm + ReLU on
               the output channels, which caps the output probability.
    basicunet  MONAI BasicUNet: max pooling down, kernel 2 / stride 2 transposed
               convs up, two convs per level, a 1x1 conv at the end. `channels`
               are its five levels; the top decoder level gets channels[0]
               features. num_res_units does not apply.
    """
    from monai.networks.nets import BasicUNet, UNet
    channels = tuple(int(c) for c in channels)
    if arch == "basicunet":
        if len(channels) != 5:
            raise ValueError(f"basicunet has 5 levels, got channels {channels}")
        return BasicUNet(spatial_dims=3, in_channels=in_channels, out_channels=out_channels,
                         features=channels + (channels[0],), act="relu", norm=norm,
                         dropout=dropout)
    return UNet(spatial_dims=3, in_channels=in_channels, out_channels=out_channels,
                channels=channels, strides=(2,) * (len(channels) - 1),
                num_res_units=num_res_units, dropout=dropout, act="relu", norm=norm)


def make_optimizer(model_or_params, lr=LR, weight_decay=WEIGHT_DECAY, epochs=EPOCHS):
    """AdamW plus cosine annealing over `epochs` (call scheduler.step() once per epoch)."""
    params = model_or_params.parameters() if hasattr(model_or_params, "parameters") else model_or_params
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    return optimizer, scheduler


def is_val_epoch(epoch, epochs, val_every=VAL_EVERY):
    """epoch counted from 1; validate every val_every epochs and at the last one."""
    return epoch % val_every == 0 or epoch == epochs


@torch.no_grad()
def validate_patients(predict_softmax, val_loader, organ, device):
    """Whole-volume validation of one organ's network against the rater mean.

    predict_softmax(images) -> (B, 2, H, W, D) softmax of one deterministic pass.
    Returns, as means over patients of the whole-volume voxel mean,
    {"bce": -[t log p + (1 - t) log(1 - p)], "mse": (p - t)^2,
    "dice_loss": 1 - soft Dice of p vs t}, plus "dice": Dice of p >= 0.5 vs
    t >= 0.5 (pooled over patients) and "n"."""
    sq_err, bce, dice_loss = [], [], []
    inter, denom, n = 0.0, 0.0, 0
    for batch in val_loader:
        images = batch["image"].to(device, non_blocking=True)
        p = predict_softmax(images).float()[:, 1:2]
        t = batch[organ].to(device).float().mean(dim=1)          # (B, 1, H, W, D) rater mean
        sq_err += ((p - t) ** 2).flatten(1).mean(1).tolist()
        pc = p.clamp(1e-7, 1 - 1e-7)
        bce += (-(t * pc.log() + (1 - t) * (1 - pc).log())).flatten(1).mean(1).tolist()
        pf, tf = p.flatten(1), t.flatten(1)
        dice_loss += (1 - (2 * (pf * tf).sum(1) + 1e-6) / (pf.sum(1) + tf.sum(1) + 1e-6)).tolist()
        pb, tb = p >= 0.5, t >= 0.5
        inter += (pb & tb).sum().item()
        denom += pb.sum().item() + tb.sum().item()
        n += images.shape[0]
    mean = lambda v: sum(v) / len(v)
    return {"bce": mean(bce), "mse": mean(sq_err), "dice_loss": mean(dice_loss),
            "dice": 2 * inter / denom if denom > 0 else float("nan"), "n": n}
