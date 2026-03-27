import torch
import torch.optim as optim
from tqdm import tqdm
from dataloader import get_dataloaders
from probabilisticUNet import ProbabilisticUnet3D
import os


def convert_labels(labels):
    """Convert multi-channel labels to single channel efficiently"""
    labels_single = torch.zeros_like(labels[:, 0:1])
    labels_single[labels[:, 0:1] > 0] = 1
    labels_single[labels[:, 1:2] > 0] = 2
    labels_single[labels[:, 2:3] > 0] = 3
    return labels_single


if __name__ == '__main__':
    batch_size = 1
    num_epochs = 500
    learning_rate = 1e-5
    num_workers = 8

    checkpoint_dir = "checkpoints"
    os.makedirs(checkpoint_dir, exist_ok=True)

    root_dir = r"F:\dataset\LundProbe\lund-probe"

    train_loader, val_loader = get_dataloaders(
        root_dir=root_dir,
        batch_size=batch_size,
        num_workers=num_workers,
        dataset_type="basePart",
        min_annotations=2,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = ProbabilisticUnet3D(
        input_channels=1,
        num_classes=4,
        num_filters=[16, 32, 64, 128],
        latent_dim=6,
        no_convs_fcomb=4,
        beta=10.0
    ).to(device)

    if device.type == 'cuda':
        scaler = torch.amp.GradScaler('cuda')
    else:
        scaler = None

    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=50,
        gamma=0.5
    )
    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{num_epochs} [Train]",
                    position=0, leave=True)

        for batch in pbar:
            images = batch["image"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True)

            labels_single = convert_labels(labels)

            optimizer.zero_grad(set_to_none=True)

            if scaler:
                with torch.amp.autocast('cuda'):
                    model.forward(images, labels_single, training=True)
                    loss = model.elbo(labels_single, analytic_kl=True)

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                model.forward(images, labels_single, training=True)
                loss = model.elbo(labels_single, analytic_kl=True)
                loss.backward()
                optimizer.step()

            train_loss += loss.item() * images.size(0)

            pbar.set_postfix({'loss': f'{loss.item():.4f}'})

        train_loss /= len(train_loader.dataset)
        scheduler.step()
        # --- Validation ---
        model.eval()
        val_loss = 0.0

        with torch.no_grad():
            pbar_val = tqdm(val_loader, desc=f"Epoch {epoch + 1}/{num_epochs} [Val]",
                            position=0, leave=True)

            for batch in pbar_val:
                images = batch["image"].to(device, non_blocking=True)
                labels = batch["label"].to(device, non_blocking=True)

                labels_single = convert_labels(labels)

                if scaler:
                    with torch.amp.autocast('cuda'):
                        model.forward(images, labels_single, training=False)
                        loss = model.elbo(labels_single, analytic_kl=True)
                else:
                    model.forward(images, labels_single, training=False)
                    loss = model.elbo(labels_single, analytic_kl=True)

                val_loss += loss.item() * images.size(0)
                pbar_val.set_postfix({'loss': f'{loss.item():.4f}'})

        val_loss /= len(val_loader.dataset)

        print(f"Epoch {epoch + 1} - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")

        if (epoch + 1) % 5 == 0:
            checkpoint_path = os.path.join(
                checkpoint_dir,
                f"probunet3d_epoch_{epoch + 1}.pth"
            )


            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "train_loss": train_loss,
                "val_loss": val_loss,
            }, checkpoint_path)

            print(f"Checkpoint saved at epoch {epoch + 1}")