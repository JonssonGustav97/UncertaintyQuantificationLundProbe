"""
Optimiser, schedule and validation shared by the U-Net training scripts
(train_UNet.py, train_ensemble_UNet.py, train_conditioned_ensemble.py), set up
as in DrDryg/lundprobe-uncertainty (src/lpu/training/loop.py, configs/base.toml):

    optimiser   AdamW, lr 1e-3, weight decay 1e-5
    schedule    cosine annealing of the lr over all epochs (200), no plateau steps
    validation  every epoch: whole validation volumes, one deterministic pass,
                scored by the BCE between the predicted probability and the
                annotators' mean (a proper score; MSE and Dice are logged too).
                DrDryg validates every 5 epochs and selects on the MSE.
    selection   best_model = lowest validation BCE
    stopping    after 50 epochs without improvement (his 10 validations x 5 epochs)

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
               the output channels, which caps the prostate interior at P ~0.9.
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


def val_organs(organ):
    """Organs scored at validation: the network's own, or both for multiclass."""
    return ["prostate", "urethra"] if organ == "multiclass" else [organ]


def organ_probs(softmax, organ):
    """(B, C, ...) softmax -> {organ: (B, 1, ...) probability}. Multiclass:
    class 1 = prostate without the urethra, 3 = urethra, so the whole prostate
    is P(1) + P(3)."""
    if organ == "multiclass":
        return {"prostate": softmax[:, 1:2] + softmax[:, 3:4], "urethra": softmax[:, 3:4]}
    return {organ: softmax[:, 1:2]}


@torch.no_grad()
def validate_patients(predict_softmax, val_loader, organ, device):
    """Whole-volume validation against the rater mean.

    predict_softmax(images) -> (B, C, H, W, D) softmax of one deterministic pass.
    Returns, as means over patients and organs of the whole-volume voxel mean,
    {"bce": -[t log p + (1 - t) log(1 - p)], "mse": (p - t)^2,
    "dice_loss": 1 - soft Dice of p vs t (per patient)}, plus
    "dice_<organ>": Dice of p >= 0.5 vs t >= 0.5 (pooled over patients), "n"."""
    organs = val_organs(organ)
    sq_err, bce = {o: [] for o in organs}, {o: [] for o in organs}
    dice_loss = {o: [] for o in organs}
    inter, denom, n = dict.fromkeys(organs, 0.0), dict.fromkeys(organs, 0.0), 0
    for batch in val_loader:
        images = batch["image"].to(device, non_blocking=True)
        probs = organ_probs(predict_softmax(images).float(), organ)
        for o in organs:
            t = batch[o].to(device).float().mean(dim=1)          # (B, 1, H, W, D) rater mean
            p = probs[o]
            sq_err[o] += ((p - t) ** 2).flatten(1).mean(1).tolist()
            pc = p.clamp(1e-7, 1 - 1e-7)
            bce[o] += (-(t * pc.log() + (1 - t) * (1 - pc).log())).flatten(1).mean(1).tolist()
            # The training Dice term (train_UNet.soft_dice_loss) per patient.
            pf, tf = p.flatten(1), t.flatten(1)
            dice_loss[o] += (1 - (2 * (pf * tf).sum(1) + 1e-6)
                             / (pf.sum(1) + tf.sum(1) + 1e-6)).tolist()
            pb, tb = p >= 0.5, t >= 0.5
            inter[o] += (pb & tb).sum().item()
            denom[o] += pb.sum().item() + tb.sum().item()
        n += images.shape[0]
    mean = lambda d: sum(sum(v) / len(v) for v in d.values()) / len(organs)
    out = {"bce": mean(bce), "mse": mean(sq_err), "dice_loss": mean(dice_loss), "n": n}
    for o in organs:
        out[f"dice_{o}"] = 2 * inter[o] / denom[o] if denom[o] > 0 else float("nan")
    return out
