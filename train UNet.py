# General imports
import os
import torch

from monai.losses import DiceLoss
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
import gc
from monai.config import print_config
from monai.transforms import  Activations
from monai.networks.nets import UNet
from monai.metrics import DiceMetric

from dataloader import get_dataloaders
verbose = True
# -------------------------- Configuration -------------------------- //

def convert_labels(labels):
    """Convert multi-channel labels to single channel efficiently"""
    labels_single = torch.zeros_like(labels[:, 0:1])
    labels_single[labels[:, 0:1] > 0] = 1
    labels_single[labels[:, 1:2] > 0] = 2
    labels_single[labels[:, 2:3] > 0] = 3
    return labels_single


if __name__ == '__main__':
    checkpoint_path = None
    learning_rate = 2e-4
    batch_size = 4
    num_epochs = 250
    save_interval = 5
    verbose = True
    torch.manual_seed(42)
    num_workers = 4

    if verbose:
        print_config()

    checkpoint_dir = "checkpoints_Unet"
    os.makedirs(checkpoint_dir, exist_ok=True)

    root_dir = r"F:\dataset\LundProbe\lund-probe"

    train_loader, val_loader = get_dataloaders(
        root_dir=root_dir,
        batch_size=batch_size,
        num_workers=num_workers,
        dataset_type="basePart",
        min_annotations=4,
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

    ce_loss = nn.CrossEntropyLoss(weight=torch.tensor([0.1,1,1,1]).to(device))
    dice_loss = DiceLoss(to_onehot_y=True, softmax=True)


    def combined_loss(logits, labels):
        labels_ce = labels.squeeze(1).long()
        labels_dice = labels.long()

        ce = ce_loss(logits, labels_ce)
        dice = dice_loss(logits, labels_dice)

        return 0.5 * ce + 0.5 * dice

    if checkpoint_path:
        print(f"Loading checkpoint from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path)

        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        start_epoch = checkpoint['epoch'] + 1
        print(f"Resuming training from epoch {start_epoch}")
    else:
        start_epoch = 0

    model.train()

    writer = SummaryWriter(log_dir=checkpoint_dir)
    dice_metric = DiceMetric(include_background=False, reduction="mean")
    softmax_activation = Activations(softmax=True, dim=1)

    for epoch in range(start_epoch, num_epochs):
        epoch_loss = 0
        scaler = torch.cuda.amp.GradScaler()

        for batch_data in train_loader:
            inputs = batch_data["image"].to(device)
            labels = batch_data["label"].to(device)
            labels_single = convert_labels(labels)

            optimizer.zero_grad()

            with torch.cuda.amp.autocast():
                outputs = model(inputs)
                loss = combined_loss(outputs, labels_single)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += loss.item()


        val_loss = 0
        with torch.no_grad():
            dice_metric.reset()
            for val_data in val_loader:
                inputs_val = val_data["image"].to(device)
                labels_val = val_data["label"].to(device)
                labels_val = labels_val.long()
                outputs_val = model(inputs_val)
                labels_val_single = convert_labels(labels_val)
                loss_val_batch = combined_loss(outputs_val, labels_val_single)

                val_loss += loss_val_batch.item()

                probabilities = torch.softmax(outputs_val, dim=1)
                preds = torch.argmax(outputs, dim=1, keepdim=True)
                dice_metric(preds, labels_val_single)

            final_dice = dice_metric.aggregate().item()

        print(
            f"Epoch {epoch + 1}/{num_epochs}, Train Loss: {epoch_loss / len(train_loader)}, Val Loss:{val_loss / len(val_loader)} ")
        print(f"Validation dice = {final_dice}")
        writer.add_scalar('Loss/train', epoch_loss / len(train_loader), epoch)
        writer.add_scalar('Loss/validate', val_loss / len(val_loader), epoch)

        if epoch % save_interval == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
            }, os.path.join(checkpoint_dir, f"unet_model_{epoch}.pth"))


    torch.save(model, os.path.join(checkpoint_dir, "unet_model.pth"))

