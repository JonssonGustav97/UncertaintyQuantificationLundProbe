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
from phiseg3D import PHiSeg3D
from organ_labels import (ORGAN_CHOICES, ALL_ORGANS, num_classes, loader_target, exp_tag,
                          to_class_index, to_soft_target, class_names as organ_class_names)
from train_multiclass_ProbUnet import (
    convert_labels, update_dice_stats, compute_dice_from_stats, append_metrics_row,
)
from comet_ml import Experiment, ExistingExperiment


def mean_pairwise_dice(masks, eps=1e-6):
    """Mean Dice over all pairs of binary masks (N, ...); 1 = all identical."""
    flat = masks.flatten(1).float()
    inter = flat @ flat.T
    sizes = flat.sum(1)
    dice = (2 * inter + eps) / (sizes[:, None] + sizes[None, :] + eps)
    iu = torch.triu_indices(len(flat), len(flat), offset=1)
    return dice[iu[0], iu[1]].mean().item()


def ged_iou(samples, observers, eps=1e-6):
    """D^2_GED between binary masks (S, ...) and (N, ...) with d = 1 - IoU and
    self-pairs left out of the within-set terms - the estimator of
    evaluate_all.generalized_energy_distance (two empty masks: distance 0)."""
    def dist(x, y):
        inter = x @ y.T
        union = x.sum(1)[:, None] + y.sum(1)[None, :] - inter
        return 1 - (inter + eps) / (union + eps)

    def within(x):
        if len(x) < 2:
            return 0.0
        d = dist(x, x)
        return ((d.sum() - d.diagonal().sum()) / (len(x) * (len(x) - 1))).item()

    a, b = samples.flatten(1).float(), observers.flatten(1).float()
    return 2 * dist(a, b).mean().item() - within(a) - within(b)


@torch.no_grad()
def validate_ged(model, loader, organ, n_samples, device, use_amp):
    """Mean GED over the validation patients: n_samples prior samples against
    every annotator of the patient, both binarised at 0.5 (as evaluate_all).
    This is the selection criterion of the original PHiSeg
    (baumgach/PHiSeg-code: model_best_ged, the checkpoint its test script loads)."""
    model.eval()
    geds = []
    for batch in tqdm(loader, desc="          [Val GED]"):
        images = batch["image"].to(device, non_blocking=True)
        observers = batch[organ][0, :, 0].to(device) >= 0.5          # (N, H, W, D)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            model.forward(images, training=False)
            samples = torch.stack([
                torch.softmax(model.sample().float(), dim=1)[0, 1] >= 0.5
                for _ in range(n_samples)
            ])                                                        # (S, H, W, D)
        geds.append(ged_iou(samples, observers))
    return sum(geds) / len(geds)


def upgrade_metrics_header(path, fieldnames):
    """A metrics CSV written before new columns existed (resumed run): rewrite
    it with the current header, new columns empty, so appended rows line up."""
    if not os.path.exists(path):
        return
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if rows and set(fieldnames) <= set(rows[0]):
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":

    # -------------------------------------------------
    # Arguments
    # -------------------------------------------------
    parser = argparse.ArgumentParser()

    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--layout", type=str, default="original",
                        choices=["original", "finest"],
                        help="original: as baumgach/PHiSeg-code (latents on the coarsest "
                             "levels, learned z upsampling, full-resolution deep supervision). "
                             "finest: the first version (latents on the finest levels).")
    parser.add_argument("--latent_levels", type=int, default=3,
                        help="Number of latent levels (at most the number of channel entries). "
                             "original layout: the coarsest levels; finest layout: the finest.")
    parser.add_argument("--kl_level_base", type=float, default=1.0,
                        help="KL of latent level l (0 = finest latent) is weighted base**l. "
                             "The original uses 4 (2D), which penalises the coarse levels (global "
                             "size/shape) most and gave too little sample diversity here; 1 = "
                             "all levels equal.")
    parser.add_argument("--zdim", type=int, default=2,
                        help="Latent channels per level.")
    parser.add_argument("--channels", type=str, default="16,32,64,128,256",
                        help="Filters per resolution level, the same as the other methods. "
                             "With 3 latent levels the latents span 64x64x16 to 16x16x4: "
                             "like the original (5 latent levels on 7 resolution levels) "
                             "the two finest levels have no latents.")
    parser.add_argument("--no_deep_sup", action="store_true",
                        help="Only supervise the full-resolution output.")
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
    parser.add_argument("--kl_warmup", type=float, default=0,
                        help="Epochs over which beta rises linearly from 0 to --beta. "
                             "Off by default: the decoder only sees the image through z, "
                             "so the latents cannot collapse the way the ProbUNet's did.")
    parser.add_argument("--run_stamp", type=str, default=None,
                        help="Names this run's checkpoint subfolder and metrics files. "
                             "Defaults to the current date and time.")
    parser.add_argument("--resume", type=str, default=None,
                        help="Checkpoint (.pth) to continue from, e.g. <run folder>/last.pth. "
                             "All other arguments except --root_dir and --cache_dir are "
                             "taken from the checkpoint.")
    parser.add_argument("--root_dir", type=str,
                        default=os.environ.get("LUNDPROBE_ROOT", r"F:\dataset\LundProbe\lund-probe"),
                        help="Dataset folder containing basePart/ and extendedPart/. "
                             "Defaults to $LUNDPROBE_ROOT, else the local Windows path.")
    parser.add_argument("--cache_dir", type=str, default=None,
                        help="Folder for the preprocessed-volume cache. "
                             "Defaults to $LUNDPROBE_CACHE, else the local Windows path.")
    parser.add_argument("--organ", type=str, default="multiclass", choices=ORGAN_CHOICES,
                        help="multiclass: 4-class network (prostate without urethra). "
                             "prostate / urethra / rectum: binary network for that organ "
                             "(the prostate whole). See organ_labels.py.")
    parser.add_argument("--select", type=str, default="ged", choices=["ged", "loss"],
                        help="What early stopping follows. ged (default, as the original "
                             "PHiSeg): GED of prior samples against all annotators of each "
                             "validation patient. loss: the validation ELBO. Both best "
                             "checkpoints are always kept: best_ged_model.pth and "
                             "best_model.pth (val loss). GED needs a binary --organ.")
    parser.add_argument("--ged_samples", type=int, default=9,
                        help="Prior samples per validation patient for the GED "
                             "(9, as in the evaluation).")

    args = parser.parse_args()
    # Machine-specific locations: always from this invocation, never from a checkpoint.
    locations = {"root_dir": args.root_dir, "cache_dir": args.cache_dir}

    resume_ckpt = None
    if args.resume:
        resume_path = args.resume
        resume_ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        # Runs from before --layout / --organ / --select existed: "finest" layout,
        # unweighted KL, multiclass, early stopping on the val loss.
        args = argparse.Namespace(**{"layout": "finest", "kl_level_base": 1.0,
                                     "organ": "multiclass", "select": "loss",
                                     "ged_samples": 9, **resume_ckpt["args"]})
        args.resume = resume_path
        vars(args).update(locations)
    elif args.run_stamp is None:
        args.run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    batch_size = args.batch
    num_epochs = args.epochs
    learning_rate = args.lr
    beta = args.beta
    kl_warmup = args.kl_warmup
    num_filters = [int(c) for c in args.channels.split(",")]
    patience = args.patience
    run_id = args.run_id

    # GED is computed per organ against that organ's annotators: binary networks only.
    use_ged = args.organ != "multiclass"
    if args.select == "ged" and not use_ged:
        print("--select ged needs a binary --organ; early stopping follows the val loss.")
        args.select = "loss"

    num_workers = 8
    grad_clip_max_norm = 1.0
    val_samples = 8           # prior samples per validation case

    root_dir = args.root_dir
    if not os.path.isdir(os.path.join(root_dir, "basePart")):
        raise FileNotFoundError(
            f"No basePart/ folder under {root_dir}. Pass --root_dir or set LUNDPROBE_ROOT.")
    print("Data:", root_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and not args.no_amp
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)} | torch {torch.__version__}")
        # bf16 needs Ampere (A100, RTX 30xx) or newer; older GPUs fail in cuBLAS.
        if use_amp and not torch.cuda.is_bf16_supported():
            print("bf16 not supported on this GPU - training in float32 instead.")
            use_amp = False
    print("AMP:", "bf16" if use_amp else "off (float32)")

    # -------------------------------------------------
    # Experiment folder
    # -------------------------------------------------
    ch_str = "x".join(map(str, num_filters))
    exp_name = (
        f"phiseg{'_crop' if args.data == 'crop' else ''}{exp_tag(args.organ)}"
        f"_lr{learning_rate}_beta{beta}_L{args.latent_levels}_z{args.zdim}"
        f"_ch{ch_str}{'' if args.no_deep_sup else '_ds'}"
        f"{f'_orig_klb{args.kl_level_base:g}' if args.layout == 'original' else ''}"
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
        "model": "phiseg3d",
        "learning_rate": learning_rate,
        "beta": beta,
        "kl_warmup_epochs": kl_warmup,
        "layout": args.layout,
        "kl_level_base": args.kl_level_base,
        "latent_levels": args.latent_levels,
        "zdim": args.zdim,
        "deep_supervision": not args.no_deep_sup,
        "channels": args.channels,
        "batch_size": batch_size,
        "epochs": num_epochs,
        "patience": patience,
        "data": args.data,
        "organ": args.organ,
        "loss": "ce_sum + deep_sup_ce_sum + beta*sum_l base**l * kl_l",
        "amp": "bf16" if use_amp else "off",
        "scheduler": "ReduceLROnPlateau(min val loss)",
        "scheduler_factor": 0.5,
        "scheduler_patience": 10,
        "selection_metric": ("val GED (1 - IoU, prior samples vs all annotators)"
                             if args.select == "ged" else "val loss (ELBO at full beta)"),
        "ged_samples": args.ged_samples,
    })

    metrics_dir = args.metrics_dir or checkpoint_dir
    os.makedirs(metrics_dir, exist_ok=True)

    metrics_path = os.path.join(metrics_dir, f"{exp_name}_{run_stamp}_metrics.csv")
    best_metrics_path = os.path.join(metrics_dir, f"{exp_name}_{run_stamp}_best_metrics.json")
    best_ged_metrics_path = os.path.join(metrics_dir, f"{exp_name}_{run_stamp}_best_ged_metrics.json")

    if args.tensorboard_dir:
        tensorboard_dir = os.path.join(args.tensorboard_dir, run_stamp)
    else:
        tensorboard_dir = os.path.join(checkpoint_dir, "tensorboard")
    os.makedirs(tensorboard_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=tensorboard_dir)

    kl_level_names = [f"val_kl_L{l}" for l in range(args.latent_levels)]
    metrics_fieldnames = [
        "run_id", "experiment", "epoch",
        "lr", "beta", "latent_levels", "zdim", "channels",
        "train_loss", "val_loss",
        "dice_prostate", "dice_rectum", "dice_urethra", "dice_mean",
        "val_kl", "val_kl_spread", *kl_level_names,
        *[f"sample_div_{o}" for o in ALL_ORGANS],
        "is_best",
        "val_ged", "is_best_ged",
    ]
    upgrade_metrics_header(metrics_path, metrics_fieldnames)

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
        cache_root=args.cache_dir,
    )
    # One item per validation patient with every annotator's mask, for the GED.
    ged_loader = None
    if use_ged:
        ged_loader = (dataloader_crop if args.data == "crop" else dataloaderV2).get_val_patient_loader(
            root_dir, organs=(args.organ,), cache_root=args.cache_dir, num_workers=num_workers)

    # -------------------------------------------------
    # Model
    # -------------------------------------------------
    model_config = dict(
        input_channels=1,
        num_classes=num_classes(args.organ),
        num_filters=num_filters,
        latent_levels=args.latent_levels,
        zdim=args.zdim,
        beta=beta,
        deep_supervision=not args.no_deep_sup,
        layout=args.layout,
        kl_level_base=args.kl_level_base,
    )
    model = PHiSeg3D(**model_config).to(device)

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
    # Model selection: two best checkpoints are kept.
    #   best_ged_model.pth  lowest val GED (binary organs), as the original
    #                       PHiSeg selects its model - the one to evaluate.
    #   best_model.pth      lowest val loss (the ELBO). Dominated by the summed
    #                       CE, it keeps improving the segmentation while the
    #                       samples converge (L4 run: sample diversity 0.13 at
    #                       epoch 41 -> 0.085 at 153, uncertainty metrics worse).
    # Early stopping follows --select; the LR schedule follows the val loss
    # (smooth, where the GED is noisy). Dice of the prior samples is logged only.
    # -------------------------------------------------
    best_val_loss = float("inf")
    best_val_ged = float("inf")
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
        best_val_ged = resume_ckpt.get("best_val_ged", float("inf"))
        if "best_val_loss" in resume_ckpt:
            scheduler.load_state_dict(resume_ckpt["scheduler_state_dict"])
            best_val_loss = resume_ckpt["best_val_loss"]
            epochs_without_improve = resume_ckpt["epochs_without_improve"]
        else:
            # Run selected on Dice so far: its scheduler state and patience
            # counter refer to Dice, so both start over on the loss.
            print("Checkpoint selected on Dice; selection restarts on val loss.")
        if resume_ckpt.get("select", "loss") != args.select:
            # The patience counter refers to the other criterion.
            epochs_without_improve = 0
        print(f"Resumed from {args.resume} at epoch {start_epoch} "
              f"(best val loss {best_val_loss:.4f}, best val GED {best_val_ged:.4f})")
        del resume_ckpt

    def save_checkpoint(path, epoch, train_loss, val_loss, dice_mean, val_ged=float("nan")):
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
            "best_val_ged": best_val_ged,
            "select": args.select,
            "epochs_without_improve": epochs_without_improve,
            "global_step": global_step,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_ged": val_ged,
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
                    "train_deep_sup": model.deep_sup_loss.item(),
                    "beta_effective": model.beta,
                    **{f"train_kl_L{l}": k.item() for l, k in enumerate(model.kl_levels)},
                }, step=global_step)

                global_step += 1

                train_loss += loss.item() * images.size(0)

                pbar.set_postfix({
                    "loss": f"{loss.item():.1f}",
                    "kl": f"{model.kl.item():.2f}",
                    "recon": f"{model.reconstruction_loss.item():.1f}",
                })

            train_loss /= len(train_loader.dataset)

            # ---------------- VALIDATION ----------------
            # The ELBO (with the posterior, at the full beta) drives model
            # selection, the LR schedule and early stopping; Dice of the mean
            # of prior samples is logged.
            # sample_div_* = 1 - mean pairwise Dice between the prior samples;
            # compare with the annotators' disagreement (prostate ~0.17).
            model.eval()
            model.beta = beta
            val_loss = 0.0
            val_kls, val_kl_levels = [], []
            sample_div = {cid: [] for cid in class_names}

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
                        # training=True also builds the prior features, so the
                        # prior samples below reuse this single encoder pass.
                        model.forward(images, target, training=True)
                        loss = model.elbo(target)
                        val_loss += loss.item() * images.size(0)

                        val_kls.append(model.kl.item())
                        val_kl_levels.append([k.item() for k in model.kl_levels])

                        sample_probs = torch.stack([
                            torch.softmax(model.sample().float(), dim=1)
                            for _ in range(val_samples)
                        ], dim=0)                                   # (S, B, C, D, H, W)

                    sample_labels = sample_probs.argmax(dim=2)      # (S, B, D, H, W)
                    for cid in sample_div:
                        for b in range(sample_labels.shape[1]):
                            masks = sample_labels[:, b] == cid
                            if masks.any():
                                sample_div[cid].append(1 - mean_pairwise_dice(masks))

                    pred = torch.argmax(sample_probs.mean(dim=0), dim=1, keepdim=True)

                    update_dice_stats(
                        dice_stats,
                        pred,
                        labels_single,
                        class_names.keys()
                    )

                    pbar_val.set_postfix({
                        "loss": f"{loss.item():.1f}",
                        "kl": f"{model.kl.item():.2f}",
                        "recon": f"{model.reconstruction_loss.item():.1f}",
                    })

            val_loss /= len(val_loader.dataset)
            val_ged = (validate_ged(model, ged_loader, args.organ, args.ged_samples, device, use_amp)
                       if use_ged else float("nan"))

            val_kl_t = torch.tensor(val_kls)
            kl_levels_mean = torch.tensor(val_kl_levels).mean(dim=0).tolist()
            latent_stats = {
                "val_kl": val_kl_t.mean().item(),
                "val_kl_spread": val_kl_t.std().item(),
                **dict(zip(kl_level_names, kl_levels_mean)),
                # Organs this run does not segment are NaN.
                **{f"sample_div_{o}": float("nan") for o in ALL_ORGANS},
                **{f"sample_div_{class_names[c]}": (sum(v) / len(v) if v else 0.0)
                   for c, v in sample_div.items()},
            }

            dice_per_class = {
                cid: compute_dice_from_stats(dice_stats, cid)
                for cid in class_names
            }
            dice_mean = sum(dice_per_class.values()) / len(dice_per_class)
            dice_by_organ = {o: float("nan") for o in ALL_ORGANS}
            dice_by_organ.update({class_names[c]: d for c, d in dice_per_class.items()})

            scheduler.step(val_loss)

            writer.add_scalar("Loss/train", train_loss, epoch)
            writer.add_scalar("Loss/validate", val_loss, epoch)
            writer.add_scalar("Dice/val_mean", dice_mean, epoch)
            if use_ged:
                writer.add_scalar("GED/val", val_ged, epoch)
            present = {k: v for k, v in latent_stats.items() if v == v}     # drop NaN
            for name, value in present.items():
                writer.add_scalar(f"Latent/{name}", value, epoch)
            writer.flush()

            experiment.log_metrics({
                "train_loss": train_loss,
                "val_loss": val_loss,
                **{f"dice_{class_names[c]}": d for c, d in dice_per_class.items()},
                "dice_mean": dice_mean,
                "learning_rate": optimizer.param_groups[0]["lr"],
                **present,
                **({"val_ged": val_ged} if use_ged else {}),
            }, step=epoch)

            metrics_row = {
                "run_id": run_id or exp_name,
                "experiment": exp_name,
                "epoch": epoch + 1,
                "lr": learning_rate,
                "beta": beta,
                "latent_levels": args.latent_levels,
                "zdim": args.zdim,
                "channels": args.channels,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "dice_prostate": dice_by_organ["prostate"],
                "dice_rectum": dice_by_organ["rectum"],
                "dice_urethra": dice_by_organ["urethra"],
                "dice_mean": dice_mean,
                **latent_stats,
                "is_best": False,
                "val_ged": val_ged,
                "is_best_ged": False,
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
                + (f" | GED {val_ged:.4f}" if use_ged else "")
            )
            print(
                f"  Latent | KL {latent_stats['val_kl']:.2f} "
                f"(spread {latent_stats['val_kl_spread']:.2f}) | per level "
                + " / ".join(f"{k:.2f}" for k in kl_levels_mean)
                + " | sample div "
                + " / ".join(f"{class_names[c][0].upper()} {latent_stats[f'sample_div_{class_names[c]}']:.4f}"
                             for c in class_names)
                + f" | beta {beta_at(global_step):.3g}"
            )

            # -------------------------------------------------
            # Save best model
            # -------------------------------------------------
            best_dice = max(best_dice, dice_mean)
            loss_improved = val_loss < best_val_loss
            ged_improved = use_ged and val_ged < best_val_ged
            if loss_improved:
                best_val_loss = val_loss
                metrics_row["is_best"] = True
            if ged_improved:
                best_val_ged = val_ged
                metrics_row["is_best_ged"] = True
            improved = ged_improved if args.select == "ged" else loss_improved
            epochs_without_improve = 0 if improved else epochs_without_improve + 1

            if loss_improved:
                save_checkpoint(os.path.join(checkpoint_dir, "best_model.pth"),
                                epoch, train_loss, val_loss, dice_mean, val_ged)
                with open(best_metrics_path, "w") as f:
                    json.dump(metrics_row, f, indent=2)
                print("New best val loss: best_model.pth saved.")
            if ged_improved:
                save_checkpoint(os.path.join(checkpoint_dir, "best_ged_model.pth"),
                                epoch, train_loss, val_loss, dice_mean, val_ged)
                with open(best_ged_metrics_path, "w") as f:
                    json.dump(metrics_row, f, indent=2)
                print("New best val GED: best_ged_model.pth saved.")
            if not improved:
                print(
                    f"No improvement of the val {args.select} for "
                    f"{epochs_without_improve}/{patience} epochs"
                )

            append_metrics_row(metrics_path, metrics_row, metrics_fieldnames)

            # -------------------------------------------------
            # Latest state every epoch (what --resume should normally use),
            # plus a regular checkpoint every 5 epochs
            # -------------------------------------------------
            save_checkpoint(
                os.path.join(checkpoint_dir, "last.pth"),
                epoch, train_loss, val_loss, dice_mean, val_ged,
            )

            if (epoch + 1) % 5 == 0:
                save_checkpoint(
                    os.path.join(checkpoint_dir, f"epoch_{epoch+1}.pth"),
                    epoch, train_loss, val_loss, dice_mean, val_ged,
                )

            # -------------------------------------------------
            # Early stopping
            # -------------------------------------------------
            if epochs_without_improve >= patience:
                print("Early stopping triggered.")
                break

    finally:
        writer.close()
