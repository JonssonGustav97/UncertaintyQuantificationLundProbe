import os
import argparse
import csv
import json
from datetime import datetime
import torch
import torch.optim as optim
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
import dataloaderV2
import dataloader_crop
from probabilisticUNet import ProbabilisticUnet3D
from organ_labels import (ORGAN_CHOICES, ALL_ORGANS, num_classes, loader_target, exp_tag,
                          to_class_index, to_soft_target, class_names as organ_class_names)
from comet_ml import Experiment, ExistingExperiment


def convert_labels(labels):
    # dataloader concatenates as ["prostate", "urethra", "rectum"] → channels 0, 1, 2
    prostate = labels[:, 0:1] > 0
    urethra  = labels[:, 1:2] > 0
    rectum   = labels[:, 2:3] > 0

    prostate = prostate & (~urethra)

    labels_single = torch.zeros_like(labels[:, 0:1], dtype=torch.long)

    labels_single[prostate] = 1
    labels_single[rectum]   = 2
    labels_single[urethra]  = 3

    return labels_single


def update_dice_stats(stats, pred, target, class_ids):
    for class_id in class_ids:
        pred_mask = (pred == class_id)
        target_mask = (target == class_id)

        stats[class_id]["intersection"] += (pred_mask & target_mask).sum().item()
        stats[class_id]["denominator"] += (
            pred_mask.sum().item() + target_mask.sum().item()
        )


def compute_dice_from_stats(stats, class_id, eps=1e-6):
    intersection = stats[class_id]["intersection"]
    denominator = stats[class_id]["denominator"]
    return (2.0 * intersection + eps) / (denominator + eps)


def append_metrics_row(metrics_path, row, fieldnames):
    file_exists = os.path.exists(metrics_path)

    with open(metrics_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)

        if not file_exists:
            writer.writeheader()

        writer.writerow(row)

if __name__ == "__main__":

    # -------------------------------------------------
    # Arguments
    # -------------------------------------------------
    parser = argparse.ArgumentParser()

    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--beta", type=float, default=5)
    parser.add_argument("--latent", type=int, default=20)
    parser.add_argument("--convs_fcomb", type=int, default=12)
    parser.add_argument("--channels", type=str, default="16,32,64,128,256",
                        help="Filters per level; the default matches the UNet.")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--run_id", type=str, default=None)
    parser.add_argument("--metrics_dir", type=str, default=None)
    parser.add_argument("--tensorboard_dir", type=str, default=None)
    parser.add_argument("--data", type=str, default="crop",
                        choices=["resize", "crop"],
                        help="resize: dataloaderV2, volumes resampled to 256x256x64. "
                             "crop: dataloader_crop, resampled to 1x1x2.5 mm and "
                             "centre-cropped to 256x256x64.")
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
    parser.add_argument("--organ", type=str, default="multiclass", choices=ORGAN_CHOICES,
                        help="multiclass: 4-class network (prostate without urethra). "
                             "prostate / urethra / rectum: binary network for that organ "
                             "(the prostate whole). See organ_labels.py.")
    parser.add_argument("--root_dir", type=str,
                        default=os.environ.get("LUNDPROBE_ROOT", r"F:\dataset\LundProbe\lund-probe"),
                        help="Folder with basePart/. Defaults to $LUNDPROBE_ROOT. The cache "
                             "folder follows $LUNDPROBE_CACHE.")

    args = parser.parse_args()
    root_dir = args.root_dir          # machine-specific: never taken from a checkpoint

    resume_ckpt = None
    if args.resume:
        resume_path = args.resume
        resume_ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        if "args" not in resume_ckpt:
            raise ValueError(
                f"{resume_path} was saved before resume support was added "
                "and has no training state; it cannot be resumed."
            )
        # Runs from before --organ existed were multiclass.
        args = argparse.Namespace(**{"organ": "multiclass", **resume_ckpt["args"]})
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
    # Experiment folder
    # -------------------------------------------------
    ch_str = "x".join(map(str, num_filters))
    exp_name = (
        f"probunet{'_crop' if args.data == 'crop' else ''}{exp_tag(args.organ)}"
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
        "data": args.data,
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
        "run_id",
        "experiment",
        "epoch",
        "lr",
        "beta",
        "latent",
        "convs_fcomb",
        "channels",
        "train_loss",
        "val_loss",
        "dice_prostate",
        "dice_rectum",
        "dice_urethra",
        "dice_mean",
        "val_kl",
        "val_kl_spread",
        "prior_mu_spread",
        "post_mu_spread",
        "prior_sigma",
        "is_best",
    ]

    # -------------------------------------------------
    # Data
    # -------------------------------------------------
    get_dataloaders = (dataloader_crop if args.data == "crop"
                       else dataloaderV2).get_dataloaders
    train_loader, val_loader = get_dataloaders(
        root_dir=root_dir,
        batch_size=batch_size,
        num_workers=num_workers,
        dataset_type="basePart",
        min_annotations=1,
        target_class=loader_target(args.organ),
    )

    # -------------------------------------------------
    # Model
    # -------------------------------------------------
    model_config = dict(
        input_channels=1,
        num_classes=num_classes(args.organ),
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

    class_names = organ_class_names(args.organ)

    # -------------------------------------------------
    # Early stopping / model selection: validation loss (the ELBO, a proper
    # objective), as the U-Nets use theirs. Dice of the prior samples is only
    # logged: selecting on it favoured sharp, low-diversity checkpoints.
    # -------------------------------------------------
    best_val_loss = float("inf")
    best_dice = -1.0          # logged only
    epochs_without_improve = 0
    global_step = 0
    start_epoch = 0

    if resume_ckpt is not None:
        model.load_state_dict(resume_ckpt["model_state_dict"])
        optimizer.load_state_dict(resume_ckpt["optimizer_state_dict"])
        start_epoch = resume_ckpt["epoch"]
        best_dice = resume_ckpt["best_dice"]
        global_step = resume_ckpt["global_step"]
        if "best_val_loss" in resume_ckpt:
            scheduler.load_state_dict(resume_ckpt["scheduler_state_dict"])
            best_val_loss = resume_ckpt["best_val_loss"]
            epochs_without_improve = resume_ckpt["epochs_without_improve"]
        else:
            # Run selected on Dice so far: its scheduler state and patience
            # counter refer to Dice, so both start over on the loss.
            print("Checkpoint selected on Dice; selection restarts on val loss.")
        print(f"Resumed from {args.resume} at epoch {start_epoch} "
              f"(best val loss {best_val_loss:.4f})")
        del resume_ckpt

    def save_checkpoint(path, epoch, train_loss, val_loss, dice_mean):
        torch.save({
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "model_config": model_config,
            "data": args.data,
            "args": {k: v for k, v in vars(args).items() if k != "resume"},
            "comet_key": experiment.get_key(),
            "best_dice": best_dice,
            "best_val_loss": best_val_loss,
            "epochs_without_improve": epochs_without_improve,
            "global_step": global_step,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "dice_mean": dice_mean,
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

            # ---------------- TRAIN ----------------
            model.train()
            train_loss = 0.0

            pbar = tqdm(
                train_loader,
                desc=f"Epoch {epoch+1}/{num_epochs} [Train]"
            )

            for batch in pbar:
                images = batch["image"].to(device, non_blocking=True)
                labels = batch["label"].to(device, non_blocking=True)

                labels_single = to_class_index(labels, args.organ)
                target = to_soft_target(labels, args.organ)   # soft CE target / posterior input

                optimizer.zero_grad(set_to_none=True)

                model.beta = beta_at(global_step)

                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    model.forward(images, target, training=True)
                    loss = model.elbo(target)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    grad_clip_max_norm
                )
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

            dice_stats = {
                class_id: {"intersection": 0.0, "denominator": 0.0}
                for class_id in class_names
            }

            with torch.no_grad():
                pbar_val = tqdm(
                    val_loader,
                    desc=f"Epoch {epoch + 1}/{num_epochs} [Val]"
                )

                for batch in pbar_val:
                    images = batch["image"].to(device, non_blocking=True)
                    labels = batch["label"].to(device, non_blocking=True)
                    labels_single = to_class_index(labels, args.organ)
                    target = to_soft_target(labels, args.organ)   # soft CE target / posterior input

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

                    update_dice_stats(
                        dice_stats,
                        pred,
                        labels_single,
                        class_names.keys()
                    )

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

            dice_per_class = {
                cid: compute_dice_from_stats(dice_stats, cid)
                for cid in class_names
            }
            dice_mean = sum(dice_per_class.values()) / len(dice_per_class)
            # By organ name; organs this run does not segment are NaN.
            dice_by_organ = {o: float("nan") for o in ALL_ORGANS}
            dice_by_organ.update({class_names[c]: d for c, d in dice_per_class.items()})

            scheduler.step(val_loss)

            writer.add_scalar("Loss/train", train_loss, epoch)
            writer.add_scalar("Loss/validate", val_loss, epoch)
            writer.add_scalar("Dice/val_mean", dice_mean, epoch)
            for name, value in latent_stats.items():
                writer.add_scalar(f"Latent/{name}", value, epoch)
            writer.flush()

            experiment.log_metrics({
                "train_loss": train_loss,
                "val_loss": val_loss,
                **{f"dice_{class_names[c]}": d for c, d in dice_per_class.items()},
                "dice_mean": dice_mean,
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
                "dice_prostate": dice_by_organ["prostate"],
                "dice_rectum": dice_by_organ["rectum"],
                "dice_urethra": dice_by_organ["urethra"],
                "dice_mean": dice_mean,
                **latent_stats,
                "is_best": False,
            }

            print(
                f"Epoch {epoch+1} | "
                f"Train {train_loss:.4f} | "
                f"Val {val_loss:.4f} | "
                f"Dice P/R/U: "
                f"{dice_by_organ['prostate']:.4f} / "
                f"{dice_by_organ['rectum']:.4f} / "
                f"{dice_by_organ['urethra']:.4f} | "
                f"mean {dice_mean:.4f}"
            )
            print(
                f"  Latent | KL {latent_stats['val_kl']:.3f} "
                f"(spread {latent_stats['val_kl_spread']:.3f}) | "
                f"mu spread prior {latent_stats['prior_mu_spread']:.4f} / "
                f"post {latent_stats['post_mu_spread']:.4f} | "
                f"prior sigma {latent_stats['prior_sigma']:.3f} | "
                f"beta {beta_at(global_step):.3g}"
            )

            # -------------------------------------------------
            # Save best model
            # -------------------------------------------------
            best_dice = max(best_dice, dice_mean)
            if val_loss < best_val_loss:

                best_val_loss = val_loss
                epochs_without_improve = 0
                metrics_row["is_best"] = True

                best_path = os.path.join(checkpoint_dir, "best_model.pth")
                save_checkpoint(best_path, epoch, train_loss, val_loss, dice_mean)

                with open(best_metrics_path, "w") as f:
                    json.dump(metrics_row, f, indent=2)

                print("New best model saved.")

            else:
                epochs_without_improve += 1
                print(
                    f"No improvement for "
                    f"{epochs_without_improve}/{patience} epochs"
                )

            append_metrics_row(metrics_path, metrics_row, metrics_fieldnames)

            save_checkpoint(
                os.path.join(checkpoint_dir, "last.pth"),
                epoch, train_loss, val_loss, dice_mean,
            )

            if (epoch + 1) % 5 == 0:
                save_checkpoint(
                    os.path.join(checkpoint_dir, f"epoch_{epoch+1}.pth"),
                    epoch, train_loss, val_loss, dice_mean,
                )

            # -------------------------------------------------
            # Early stopping
            # -------------------------------------------------
            if epochs_without_improve >= patience:
                print("Early stopping triggered.")
                break

    finally:
        writer.close()
