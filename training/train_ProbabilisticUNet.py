"""
Probabilistic U-Net (probabilisticUNet.ProbabilisticUnet3D) for one organ,
trained on dataloader_crop with soft targets. Model selection, the LR schedule
and early stopping follow the validation loss (the ELBO at the full beta).

Run from the repository root (multirun_probunet.py runs the configuration used):
    python -m training.train_ProbabilisticUNet --organ prostate --lr 1e-4 --beta 1 --latent 8
"""
import argparse
import json
import os
from datetime import datetime

import torch
import torch.optim as optim
from comet_ml import ExistingExperiment, Experiment
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from uq import dataloader_crop
from uq.organ_labels import NUM_CLASSES, ORGAN_CHOICES, exp_tag, to_class_index, to_soft_target
from uq.networks.probabilisticUNet import ProbabilisticUnet3D
from training.train_UNet import append_metrics_row


class DiceStats:
    """Dice of the foreground (class 1), pooled over the validation set."""

    def __init__(self):
        self.inter = self.denom = 0.0

    def update(self, pred, target):
        p, t = pred == 1, target == 1
        self.inter += (p & t).sum().item()
        self.denom += p.sum().item() + t.sum().item()

    def dice(self, eps=1e-6):
        return (2.0 * self.inter + eps) / (self.denom + eps)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--organ", type=str, default=None, choices=ORGAN_CHOICES,
                        help="Required unless resuming.")
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--beta", type=float, default=5)
    parser.add_argument("--latent", type=int, default=20)
    parser.add_argument("--convs_fcomb", type=int, default=12)
    parser.add_argument("--channels", type=str, default="16,32,64,128,256",
                        help="Filters per level.")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--run_id", type=str, default=None)
    parser.add_argument("--metrics_dir", type=str, default=None)
    parser.add_argument("--tensorboard_dir", type=str, default=None)
    parser.add_argument("--no_amp", action="store_true",
                        help="Disable bf16 autocast (on by default on CUDA).")
    parser.add_argument("--kl_warmup", type=float, default=10,
                        help="Epochs over which beta rises linearly from 0 to --beta, "
                             "so the posterior can start encoding annotation differences "
                             "before the KL pulls it onto the prior. 0 disables it.")
    parser.add_argument("--run_stamp", type=str, default=None,
                        help="Names this run's checkpoint subfolder and metrics files. "
                             "Defaults to the current date and time, so every run "
                             "gets its own folder.")
    parser.add_argument("--resume", type=str, default=None,
                        help="Checkpoint (.pth) to continue from, e.g. <run folder>/last.pth. "
                             "All other arguments except --root_dir are taken from the "
                             "checkpoint and the run continues in the same folder.")
    parser.add_argument("--root_dir", type=str,
                        default=os.environ.get("LUNDPROBE_ROOT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "lund-probe")),
                        help="Folder with basePart/. Defaults to $LUNDPROBE_ROOT. The cache "
                             "folder follows $LUNDPROBE_CACHE.")

    args = parser.parse_args()
    if args.organ is None and not args.resume:
        parser.error("--organ is required (unless --resume)")
    root_dir = args.root_dir          # machine-specific: never taken from a checkpoint

    resume_ckpt = None
    if args.resume:
        resume_path = args.resume
        resume_ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        args = argparse.Namespace(**resume_ckpt["args"])
        args.resume = resume_path
        args.root_dir = root_dir
    elif args.run_stamp is None:
        args.run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    batch_size = args.batch
    num_epochs = args.epochs
    learning_rate = args.lr
    beta = args.beta
    kl_warmup = args.kl_warmup
    latent_dim = args.latent
    convs_fcomb = args.convs_fcomb
    num_filters = [int(c) for c in args.channels.split(",")]
    patience = args.patience
    run_id = args.run_id

    num_workers = 8
    grad_clip_max_norm = 1.0
    val_samples = 8

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and not args.no_amp

    # -------------------------------------------------
    # Experiment folder and logging
    # -------------------------------------------------
    ch_str = "x".join(map(str, num_filters))
    exp_name = (
        f"probunet_crop{exp_tag(args.organ)}"
        f"_lr{learning_rate}_beta{beta}_latent{latent_dim}"
        f"_fcomb{convs_fcomb}_ch{ch_str}_ce"
    )
    run_stamp = args.run_stamp
    if args.resume:
        checkpoint_dir = os.path.dirname(os.path.abspath(args.resume))
    else:
        checkpoint_dir = os.path.join("checkpoints", exp_name, run_stamp)
    os.makedirs(checkpoint_dir, exist_ok=True)
    print("Checkpoints:", checkpoint_dir)

    if resume_ckpt is not None and resume_ckpt.get("comet_key"):
        experiment = ExistingExperiment(
            api_key=os.getenv("COMET_API_KEY"),
            previous_experiment=resume_ckpt["comet_key"],
        )
    else:
        experiment = Experiment(
            api_key=os.getenv("COMET_API_KEY"),
            project_name=os.getenv("COMET_PROJECT_NAME"),
            workspace=os.getenv("COMET_WORKSPACE"),
            disabled=not os.getenv("COMET_API_KEY"),   # no key: train without logging
        )
    print("COMET:", experiment.url)

    experiment.set_name(run_id or exp_name)

    experiment.log_parameters({
        "learning_rate": learning_rate,
        "beta": beta,
        "kl_warmup_epochs": kl_warmup,
        "latent_dim": latent_dim,
        "convs_fcomb": convs_fcomb,
        "channels": args.channels,
        "batch_size": batch_size,
        "epochs": num_epochs,
        "patience": patience,
        "organ": args.organ,
        "loss": "ce_sum + beta*kl",
        "amp": "bf16" if use_amp else "off",
        "scheduler": "ReduceLROnPlateau(min val loss)",
        "scheduler_factor": 0.5,
        "scheduler_patience": 10,
        "selection_metric": "val loss (ELBO at full beta)",
    })

    metrics_dir = args.metrics_dir or checkpoint_dir
    os.makedirs(metrics_dir, exist_ok=True)

    metrics_path = os.path.join(metrics_dir, f"{exp_name}_{run_stamp}_metrics.csv")
    best_metrics_path = os.path.join(metrics_dir, f"{exp_name}_{run_stamp}_best_metrics.json")

    if args.tensorboard_dir:
        tensorboard_dir = os.path.join(args.tensorboard_dir, run_stamp)
    else:
        tensorboard_dir = os.path.join(checkpoint_dir, "tensorboard")
    os.makedirs(tensorboard_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=tensorboard_dir)

    metrics_fieldnames = [
        "run_id", "experiment", "epoch",
        "lr", "beta", "latent", "convs_fcomb", "channels",
        "train_loss", "val_loss", "dice",
        "val_kl", "val_kl_spread", "prior_mu_spread", "post_mu_spread", "prior_sigma",
        "is_best",
    ]

    # -------------------------------------------------
    # Data and model
    # -------------------------------------------------
    train_loader, val_loader = dataloader_crop.get_dataloaders(
        root_dir=root_dir,
        batch_size=batch_size,
        num_workers=num_workers,
        dataset_type="basePart",
        min_annotations=1,
        target_class=args.organ,
    )

    model_config = dict(
        input_channels=1,
        num_classes=NUM_CLASSES,
        num_filters=num_filters,
        latent_dim=latent_dim,
        no_convs_fcomb=convs_fcomb,
        beta=beta,
    )
    model = ProbabilisticUnet3D(**model_config).to(device)

    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=0.5,
        patience=10,
        min_lr=1e-7,
    )

    # -------------------------------------------------
    # Model selection and early stopping on the validation loss (the ELBO).
    # Dice of the prior samples is only logged.
    # -------------------------------------------------
    best_val_loss = float("inf")
    best_dice = -1.0
    epochs_without_improve = 0
    global_step = 0
    start_epoch = 0

    if resume_ckpt is not None:
        model.load_state_dict(resume_ckpt["model_state_dict"])
        optimizer.load_state_dict(resume_ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(resume_ckpt["scheduler_state_dict"])
        start_epoch = resume_ckpt["epoch"]
        best_dice = resume_ckpt["best_dice"]
        best_val_loss = resume_ckpt["best_val_loss"]
        epochs_without_improve = resume_ckpt["epochs_without_improve"]
        global_step = resume_ckpt["global_step"]
        print(f"Resumed from {args.resume} at epoch {start_epoch} "
              f"(best val loss {best_val_loss:.4f})")
        del resume_ckpt

    def save_checkpoint(path, epoch, train_loss, val_loss, dice):
        torch.save({
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "model_config": model_config,
            "args": {k: v for k, v in vars(args).items() if k != "resume"},
            "comet_key": experiment.get_key(),
            "best_dice": best_dice,
            "best_val_loss": best_val_loss,
            "epochs_without_improve": epochs_without_improve,
            "global_step": global_step,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "dice": dice,
        }, path)

    warmup_steps = kl_warmup * len(train_loader)

    def beta_at(step):
        if warmup_steps <= 0:
            return beta
        return beta * min(1.0, step / warmup_steps)

    # -------------------------------------------------
    # Training loop
    # -------------------------------------------------
    try:
        for epoch in range(start_epoch, num_epochs):
            model.train()
            train_loss = 0.0

            pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Train]")
            for batch in pbar:
                images = batch["image"].to(device, non_blocking=True)
                labels = batch["label"].to(device, non_blocking=True)
                target = to_soft_target(labels)   # soft CE target and posterior input

                optimizer.zero_grad(set_to_none=True)
                model.beta = beta_at(global_step)

                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    model.forward(images, target, training=True)
                    loss = model.elbo(target)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_max_norm)
                optimizer.step()

                experiment.log_metrics({
                    "train_batch_loss": loss.item(),
                    "train_kl": model.kl.item(),
                    "train_reconstruction": model.reconstruction_loss.item(),
                    "beta_effective": model.beta,
                }, step=global_step)

                global_step += 1
                train_loss += loss.item() * images.size(0)

                pbar.set_postfix({
                    "loss": f"{loss.item():.4f}",
                    "kl": f"{model.kl.item():.4f}",
                    "recon": f"{model.reconstruction_loss.item():.4f}",
                })

            train_loss /= len(train_loader.dataset)

            # ---------------- VALIDATION ----------------
            model.eval()
            model.beta = beta
            val_loss = 0.0
            val_kls, prior_mus, post_mus, prior_sigmas = [], [], [], []
            dice_stats = DiceStats()

            with torch.no_grad():
                pbar_val = tqdm(val_loader, desc=f"Epoch {epoch + 1}/{num_epochs} [Val]")
                for batch in pbar_val:
                    images = batch["image"].to(device, non_blocking=True)
                    labels = batch["label"].to(device, non_blocking=True)
                    target = to_soft_target(labels)

                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                        model.forward(images, target, training=True)
                        loss = model.elbo(target)
                        val_loss += loss.item() * images.size(0)

                        val_kls.append(model.kl.item())
                        prior_dist = model.prior_latent_space.base_dist
                        prior_mus.append(prior_dist.loc.cpu())
                        prior_sigmas.append(prior_dist.scale.cpu())
                        post_mus.append(model.posterior_latent_space.base_dist.loc.cpu())

                        sample_preds = torch.stack([
                            torch.softmax(model.sample().float(), dim=1)
                            for _ in range(val_samples)
                        ], dim=0).mean(dim=0)

                    pred = torch.argmax(sample_preds, dim=1, keepdim=True)
                    dice_stats.update(pred, to_class_index(labels))

                    pbar_val.set_postfix({
                        "loss": f"{loss.item():.4f}",
                        "kl": f"{model.kl.item():.4f}",
                        "recon": f"{model.reconstruction_loss.item():.4f}",
                    })

            val_loss /= len(val_loader.dataset)

            val_kl_t = torch.tensor(val_kls)
            latent_stats = {
                "val_kl": val_kl_t.mean().item(),
                "val_kl_spread": val_kl_t.std().item(),
                "prior_mu_spread": torch.cat(prior_mus).std(dim=0).mean().item(),
                "post_mu_spread": torch.cat(post_mus).std(dim=0).mean().item(),
                "prior_sigma": torch.cat(prior_sigmas).mean().item(),
            }
            dice = dice_stats.dice()

            scheduler.step(val_loss)

            writer.add_scalar("Loss/train", train_loss, epoch)
            writer.add_scalar("Loss/validate", val_loss, epoch)
            writer.add_scalar("Dice/val", dice, epoch)
            for name, value in latent_stats.items():
                writer.add_scalar(f"Latent/{name}", value, epoch)
            writer.flush()

            experiment.log_metrics({
                "train_loss": train_loss,
                "val_loss": val_loss,
                "dice": dice,
                "learning_rate": optimizer.param_groups[0]["lr"],
                **latent_stats,
            }, step=epoch)

            metrics_row = {
                "run_id": run_id or exp_name,
                "experiment": exp_name,
                "epoch": epoch + 1,
                "lr": learning_rate,
                "beta": beta,
                "latent": latent_dim,
                "convs_fcomb": convs_fcomb,
                "channels": args.channels,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "dice": dice,
                **latent_stats,
                "is_best": False,
            }

            print(f"Epoch {epoch+1} | Train {train_loss:.4f} | Val {val_loss:.4f} | Dice {dice:.4f}")
            print(
                f"  Latent | KL {latent_stats['val_kl']:.3f} "
                f"(spread {latent_stats['val_kl_spread']:.3f}) | "
                f"mu spread prior {latent_stats['prior_mu_spread']:.4f} / "
                f"post {latent_stats['post_mu_spread']:.4f} | "
                f"prior sigma {latent_stats['prior_sigma']:.3f} | "
                f"beta {beta_at(global_step):.3g}"
            )

            best_dice = max(best_dice, dice)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                epochs_without_improve = 0
                metrics_row["is_best"] = True
                save_checkpoint(os.path.join(checkpoint_dir, "best_model.pth"),
                                epoch, train_loss, val_loss, dice)
                with open(best_metrics_path, "w") as f:
                    json.dump(metrics_row, f, indent=2)
                print("New best model saved.")
            else:
                epochs_without_improve += 1
                print(f"No improvement for {epochs_without_improve}/{patience} epochs")

            append_metrics_row(metrics_path, metrics_row, metrics_fieldnames)

            # Latest state every epoch (what --resume should normally use), plus a
            # regular checkpoint every 5 epochs.
            save_checkpoint(os.path.join(checkpoint_dir, "last.pth"),
                            epoch, train_loss, val_loss, dice)
            if (epoch + 1) % 5 == 0:
                save_checkpoint(os.path.join(checkpoint_dir, f"epoch_{epoch+1}.pth"),
                                epoch, train_loss, val_loss, dice)

            if epochs_without_improve >= patience:
                print("Early stopping triggered.")
                break

    finally:
        writer.close()
