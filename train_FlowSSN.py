"""
Continuous Flow-SSN (Ribeiro et al., ICCV 2025) as implemented in DrDryg's
lundprobe-uncertainty, trained on this repository's data pipeline.

Model, loss and training settings come unchanged from his configs, loaded with
his own code (lpu.utils.config.load_config: configs/base.toml merged with the
Flow-SSN config): the base and flow networks, the soft two-class objective,
AdamW over the model's parameter groups with a cosine schedule, bf16 autocast,
batch size, epochs, validation interval and patience. What is this repo's:
  - data: dataloader_crop (one annotator's mask per sample, as voxel fractions,
    T2 / median body intensity, 1 x 1 x 2.5 mm, central 256 x 256 x 64), the
    same volumes the other methods here train on;
  - validation: train_common.validate_patients on the deterministic sample
    (u = mu(x), his "plain" validation) against the rater mean, BCE as the
    selection metric (his select_on = "bce");
  - checkpoints / metrics as train_UNet.py, so predict_v2.py --methods flowssn
    and evaluate_all.py work on the result.

Needs his repository (with Flow-SSN, i.e. from 2026-10-12 on): $LPU_SRC, or
lundprobe-uncertainty/ next to this repository or inside its parent folder.

Run from scripts/:  python train_FlowSSN.py --organ prostate
                    python train_FlowSSN.py --organ urethra
"""
import os
import sys

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(SCRIPTS_DIR)
sys.path.insert(0, REPO_DIR)

import argparse
import json
import torch
from tqdm import tqdm
from comet_ml import Experiment

import dataloader_crop
from organ_labels import ALL_ORGANS, loader_target
from train_common import make_optimizer, is_val_epoch, validate_patients
from train_UNet import append_metrics_row

# Flow-SSN config per organ. His repository has the prostate one; the urethra
# one (identical apart from the structure) lives in this repository.
FLOWSSN_CONFIGS = {
    "prostate": "prostate_t2_1mm_flowssn.toml",          # resolved in his configs/
    "urethra":  os.path.join(SCRIPTS_DIR, "jobs_template", "flowssn", "urethra_t2_1mm_flowssn.toml"),
}


def import_lpu():
    """Put DrDryg's src/ on sys.path ($LPU_SRC, else lundprobe-uncertainty/ next
    to or inside this repository's folder) and return it."""
    candidates = [os.environ.get("LPU_SRC"),
                  os.path.join(os.path.dirname(REPO_DIR), "lundprobe-uncertainty", "src"),
                  os.path.join(REPO_DIR, "lundprobe-uncertainty", "src")]
    for c in candidates:
        if c and os.path.isdir(os.path.join(c, "lpu")):
            if c not in sys.path:
                sys.path.insert(0, c)
            return c
    raise FileNotFoundError("DrDryg's lundprobe-uncertainty/src not found; set LPU_SRC. Tried: "
                            + ", ".join(c for c in candidates if c))


def build_flowssn(model_cfg):
    """The Flow-SSN network from his (resolved) model config."""
    import_lpu()
    from lpu.models import build_model
    return build_model(model_cfg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--organ", type=str, required=True, choices=["prostate", "urethra"])
    parser.add_argument("--config", type=str, default=None,
                        help="Flow-SSN config (default: FLOWSSN_CONFIGS[organ]).")
    parser.add_argument("--root_dir", type=str,
                        default=os.environ.get("LUNDPROBE_ROOT", r"F:\dataset\LundProbe\lund-probe"),
                        help="Folder with basePart/ and extendedPart/. Defaults to $LUNDPROBE_ROOT.")
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--run_id", type=str, default=None)
    parser.add_argument("--metrics_dir", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=500,
                        help="Maximum epochs, replacing the config's 60 (also the length of the cosine "
                             "lr schedule). An epoch here is 368 steps against his 736, and with 60 the "
                             "validation was still improving at the end. Early stopping (the config's "
                             "patience, in validations) still applies. The run name gets _ep<N>.")
    parser.add_argument("--gpu_mem_fraction", type=float, default=0.9,
                        help="Cap on PyTorch's share of the GPU memory (see train_UNet.py).")
    args = parser.parse_args()

    try:
        from comet_settings import COMET_ENV
        for key, value in COMET_ENV.items():
            os.environ.setdefault(key, value)
    except ImportError:
        print("No comet_settings.py; using COMET_* from the environment.")

    print("lpu:", import_lpu())
    from lpu.utils.config import load_config
    from lpu.losses import build_loss

    cfg = load_config(args.config or FLOWSSN_CONFIGS[args.organ])
    if cfg["data"]["structure"] != args.organ:
        raise ValueError(f"{cfg['run']['config_file']} is for {cfg['data']['structure']}, not {args.organ}")
    tcfg = cfg["training"]
    epochs_note = ""
    if args.epochs != tcfg["epochs"]:
        epochs_note = f"_ep{args.epochs}"
        print(f"Epochs: {args.epochs} (config: {tcfg['epochs']})")
        tcfg["epochs"] = args.epochs
    print(json.dumps({"model": cfg["model"], "loss": cfg["loss"], "training": tcfg}, indent=1))

    if not os.path.isdir(os.path.join(args.root_dir, "basePart")):
        raise FileNotFoundError(
            f"No basePart/ folder under {args.root_dir}. Pass --root_dir or set LUNDPROBE_ROOT.")
    print("Data:", args.root_dir)

    exp_name = f"flowssn_crop_{args.organ}_{cfg['run']['name']}{epochs_note}"
    checkpoint_dir = os.path.join("checkpoints", exp_name)
    os.makedirs(checkpoint_dir, exist_ok=True)
    metrics_dir = args.metrics_dir or checkpoint_dir
    os.makedirs(metrics_dir, exist_ok=True)
    metrics_path      = os.path.join(metrics_dir, f"{exp_name}_metrics.csv")
    best_metrics_path = os.path.join(metrics_dir, f"{exp_name}_best_metrics.json")

    experiment = Experiment(
        api_key=os.getenv("COMET_API_KEY"),
        project_name=os.getenv("COMET_PROJECT_NAME"),
        workspace=os.getenv("COMET_WORKSPACE"),
    )
    print("COMET:", experiment.url)
    experiment.set_name(args.run_id or exp_name)
    experiment.log_parameters({"flowssn_config": cfg["run"]["config_file"], "organ": args.organ,
                               **{f"model.{k}": v for k, v in cfg["model"].items()},
                               **{f"loss.{k}": v for k, v in cfg["loss"].items()},
                               **{f"training.{k}": v for k, v in tcfg.items()},
                               "data": "dataloader_crop (this repo)"})

    # Data: training samples per (patient, annotator); validation per patient
    # against the mean of its annotators (as train_UNet.py).
    train_loader, _ = dataloader_crop.get_dataloaders(
        root_dir=args.root_dir, batch_size=tcfg["batch_size"], num_workers=args.num_workers,
        dataset_type="basePart", min_annotations=1, target_class=loader_target(args.organ))
    val_loader = dataloader_crop.get_val_patient_loader(args.root_dir, num_workers=args.num_workers)
    print(f"Validation: {len(val_loader.dataset)} patients, every {tcfg['val_every']} epochs")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(args.gpu_mem_fraction)
    use_amp = device.type == "cuda" and bool(tcfg.get("amp", True)) and torch.cuda.is_bf16_supported()
    print("AMP:", "bf16" if use_amp else "off (float32)")

    model = build_flowssn(cfg["model"]).to(device)
    loss_fn = build_loss(cfg["loss"])
    optimizer, scheduler = make_optimizer(model.optimizer_groups(tcfg["lr"]), tcfg["lr"],
                                          tcfg["weight_decay"], tcfg["epochs"])
    print(f"Parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M")

    def predict_softmax(images):
        """[1 - p, p] of the deterministic sample u = mu(x) (his "plain" validation).
        The transported field itself is the probability (channels sum to 1); the
        model's to_probs would binarise it for two classes (see predict_v2.py)."""
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            d = model.base_dist(images)
            y = model.solve(d.loc, images if model.cond_flow else None)
        p = y[:, 1:2].float().clamp(0, 1)
        return torch.cat([1 - p, p], dim=1)

    fieldnames = ["run_id", "experiment", "epoch", "train_loss", "val_loss", "val_bce", "val_mse",
                  "dice_prostate", "dice_rectum", "dice_urethra", "is_best"]

    def save(path, epoch, **extra):
        torch.save({"epoch": epoch, "model_state_dict": model.state_dict(), "organ": args.organ,
                    "flowssn_config": cfg, **extra}, path)

    best_val, no_improve, global_step = float("inf"), 0, 0
    try:
        for epoch in range(1, tcfg["epochs"] + 1):
            model.train()
            train_loss = 0.0
            pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{tcfg['epochs']} [Train]")
            for batch in pbar:
                images = batch["image"].to(device, non_blocking=True)
                # The annotator's coverage fraction of the organ, (B, 1, H, W, D).
                target = batch["label"][:, 0:1].to(device, non_blocking=True).float().clamp(0, 1)

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    loss, terms = loss_fn(model, images, target, {})
                loss.backward()
                optimizer.step()

                train_loss += loss.item() * images.size(0)
                experiment.log_metric("train_batch_loss", loss.item(), step=global_step)
                global_step += 1
                pbar.set_postfix({"loss": f"{loss.item():.4f}", "sigma": f"{terms.get('sigma', 0):.2f}"})

            train_loss /= len(train_loader.dataset)
            lr_now = optimizer.param_groups[0]["lr"]
            scheduler.step()

            if not is_val_epoch(epoch, tcfg["epochs"], tcfg["val_every"]):
                experiment.log_metrics({"train_loss": train_loss, "learning_rate": lr_now}, step=epoch)
                print(f"Epoch {epoch} | Train {train_loss:.5f} | lr {lr_now:.2e}")
                continue

            model.eval()
            with torch.no_grad():
                val = validate_patients(predict_softmax, tqdm(val_loader, desc=f"Epoch {epoch} [Val]"),
                                        args.organ, device)
            dice = {o: val.get(f"dice_{o}", float("nan")) for o in ALL_ORGANS}
            val_loss = val["bce"]                                   # his select_on = "bce"
            experiment.log_metrics({"train_loss": train_loss, "val_bce": val["bce"], "val_mse": val["mse"],
                                    "val_loss": val_loss, "learning_rate": lr_now,
                                    **{f"dice_{o}": d for o, d in dice.items() if d == d}}, step=epoch)
            row = {"run_id": args.run_id or exp_name, "experiment": exp_name, "epoch": epoch,
                   "train_loss": train_loss, "val_loss": val_loss, "val_bce": val["bce"],
                   "val_mse": val["mse"], "dice_prostate": dice["prostate"],
                   "dice_rectum": dice["rectum"], "dice_urethra": dice["urethra"], "is_best": False}
            print(f"Epoch {epoch} | Train {train_loss:.5f} | val BCE {val['bce']:.6f} | "
                  f"MSE {val['mse']:.6f} | Dice {dice[args.organ]:.4f} | lr {lr_now:.2e}")

            save(os.path.join(checkpoint_dir, "last_model.pth"), epoch, val_bce=val["bce"])
            if val_loss < best_val:
                best_val, no_improve, row["is_best"] = val_loss, 0, True
                save(os.path.join(checkpoint_dir, "best_model.pth"), epoch, val_bce=val["bce"],
                     val_mse=val["mse"], **{f"dice_{o}": d for o, d in dice.items()})
                with open(best_metrics_path, "w") as f:
                    json.dump(row, f, indent=2)
                print(f"  New best model saved (val BCE {best_val:.6f}).")
            else:
                no_improve += 1
                print(f"  No improvement {no_improve}/{tcfg['patience']} validations")
            append_metrics_row(metrics_path, row, fieldnames)

            if no_improve >= tcfg["patience"]:
                print("Early stopping.")
                break
    finally:
        experiment.end()
