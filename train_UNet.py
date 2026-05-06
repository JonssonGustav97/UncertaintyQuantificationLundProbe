# General imports
import os
import torch

from torch.utils.tensorboard import SummaryWriter
import gc
from monai.config import print_config
from monai.transforms import Activations
from monai.networks.nets import UNet
from monai.metrics import DiceMetric

from dataloaderV2 import get_dataloaders
from losses import DiceCELoss

verbose = True
# -------------------------- Configuration -------------------------- //


def convert_labels(labels):
    # FIX: channel order from dataloaderV2 is [prostate=ch0, urethra=ch1, rectum=ch2].
    # Variables were previously named in the wrong order (ch1 called "rectum", ch2 called
    # "urethra"), so the prostate exclusion mask removed rectum instead of urethra.
    # Class indices unchanged: 1=prostate, 2=urethra, 3=rectum.
    prostate = labels[:, 0:1] > 0
    urethra = labels[:, 1:2] > 0  # was mistakenly named "rectum"
    rectum = labels[:, 2:3] > 0  # was mistakenly named "urethra"
    prostate = prostate & (~urethra)  # now correctly excludes urethra from prostate

    labels_single = torch.zeros_like(labels[:, 0:1], dtype=torch.long)

    labels_single[prostate] = 1
    labels_single[urethra] = 2
    labels_single[rectum] = 3

    return labels_single


def compute_dice_from_stats(stats, class_id, eps=1e-6):
    intersection = stats[class_id]["intersection"]
    denominator = stats[class_id]["denominator"]
    return (2.0 * intersection + eps) / (denominator + eps)


def update_dice_stats(stats, pred, target, class_ids):
    for class_id in class_ids:
        pred_mask = pred == class_id
        target_mask = target == class_id
        stats[class_id]["intersection"] += (pred_mask & target_mask).sum().item()
        stats[class_id]["denominator"] += (
            pred_mask.sum().item() + target_mask.sum().item()
        )


if __name__ == "__main__":
    checkpoint_path = None
    learning_rate = 2e-4
    batch_size = 4
    num_epochs = 500
    save_interval = 5
    verbose = True
    torch.manual_seed(42)
    num_workers = 8

    if verbose:
        print_config()

    checkpoint_dir = "database/checkpoints_Unet"
    os.makedirs(checkpoint_dir, exist_ok=True)

    # root_dir = r"F:\dataset\LundProbe\lund-probe"
    root_dir = "datatbase/LUNDPROBE_TEST"

    train_loader, val_loader = get_dataloaders(
        root_dir=root_dir,
        batch_size=batch_size,
        num_workers=num_workers,
        dataset_type="basePart",
        min_annotations=1,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = UNet(
        spatial_dims=3,
        in_channels=1,
        out_channels=4,
        channels=(16, 32, 64, 128, 256),
        strides=(2, 2, 2, 2),
        num_res_units=3,
        dropout=0.3,
        act="relu",
        norm="batch",
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    criterion = DiceCELoss(dice_weight=1.0, bce_weight=1.0)

    if checkpoint_path:
        print(f"Loading checkpoint from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path)

        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        start_epoch = checkpoint["epoch"] + 1
        print(f"Resuming training from epoch {start_epoch}")
    else:
        start_epoch = 0

    model.train()

    writer = SummaryWriter(log_dir=checkpoint_dir)
    class_names = {
        1: "prostate",
        2: "urethra",
        3: "rectum",
    }
    softmax_activation = Activations(softmax=True, dim=1)

    for epoch in range(start_epoch, num_epochs):
        model.train()
        epoch_loss = 0
        scaler = torch.cuda.amp.GradScaler()

        for step, batch_data in enumerate(train_loader):
            inputs = batch_data["image"].to(device)
            labels = batch_data["label"].to(device)
            labels_single = convert_labels(labels)

            optimizer.zero_grad()

            with torch.cuda.amp.autocast():
                outputs = model(inputs)
                _, _, loss = criterion(outputs, labels_single)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += loss.item()

            with torch.no_grad():
                step_dice_stats = {
                    class_id: {"intersection": 0.0, "denominator": 0.0}
                    for class_id in class_names
                }
                preds_train = torch.argmax(outputs.detach(), dim=1, keepdim=True)
                update_dice_stats(
                    step_dice_stats, preds_train, labels_single, class_names.keys()
                )
                step_dice = {
                    class_id: compute_dice_from_stats(step_dice_stats, class_id)
                    for class_id in class_names
                }

            print(
                f"  Step {step + 1}/{len(train_loader)}, "
                f"Loss: {loss.item():.4f} | "
                f"Prostate: {step_dice[1]:.4f}, "
                f"Urethra: {step_dice[2]:.4f}, "
                f"Rectum: {step_dice[3]:.4f}"
            )

        val_loss = 0

        dice_stats = {
            class_id: {"intersection": 0.0, "denominator": 0.0}
            for class_id in class_names
        }
        model.eval()
        with torch.no_grad():
            for val_data in val_loader:
                inputs_val = val_data["image"].to(device)
                labels_val = val_data["label"].to(device)
                labels_val = labels_val.long()
                outputs_val = model(inputs_val)
                labels_val_single = convert_labels(labels_val)
                _, _, loss_val_batch = criterion(outputs_val, labels_val_single)

                val_loss += loss_val_batch.item()

                probabilities = torch.softmax(outputs_val, dim=1)
                preds = torch.argmax(outputs_val, dim=1, keepdim=True)
                update_dice_stats(
                    dice_stats, preds, labels_val_single, class_names.keys()
                )
        dice_per_class = {
            class_id: compute_dice_from_stats(dice_stats, class_id)
            for class_id in class_names
        }

        print(
            f"Epoch {epoch + 1}/{num_epochs}, "
            f"Train Loss: {epoch_loss / len(train_loader):.4f}, "
            f"Val Loss: {val_loss / len(val_loader):.4f}"
        )

        print(
            f"Dice | "
            f"Prostate: {dice_per_class[1]:.4f}, "
            f"Urethra: {dice_per_class[2]:.4f}, "
            f"Rectum: {dice_per_class[3]:.4f}"
        )

        writer.add_scalar("Loss/train", epoch_loss / len(train_loader), epoch)
        writer.add_scalar("Loss/validate", val_loss / len(val_loader), epoch)

        if epoch % save_interval == 0:
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                },
                os.path.join(checkpoint_dir, f"unet_model_{epoch}.pth"),
            )

    torch.save(model, os.path.join(checkpoint_dir, "unet_model.pth"))
