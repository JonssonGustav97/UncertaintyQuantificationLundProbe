"""
Flow-SSN (Ribeiro et al., ICCV 2025; uq/networks/flowssn.py) for one organ.

Model, loss and optimiser settings are in configs/flowssn_<organ>.toml. Data,
validation and checkpoints are as for the other methods: dataloader_crop with soft
targets, validation of the deterministic sample (u = mu(x)) against the rater mean
with BCE as the selection metric (train_common.validate_patients), and checkpoints
that predict_v2.py --methods flowssn reads.

Run from the repository root:
    python -m training.train_FlowSSN --organ prostate --epochs 200
    python -m training.train_FlowSSN --organ urethra --epochs 200
"""
import argparse
import json
import os
import tomllib

import torch
from comet_ml import Experiment
from tqdm import tqdm

from uq import dataloader_crop
from uq.networks.flowssn import build_flowssn, build_flowssn_loss
from uq.train_common import is_val_epoch, make_optimizer, validate_patients
from training.train_UNet import append_metrics_row

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FLOWSSN_CONFIGS = {o: os.path.join(REPO_ROOT, "configs", f"flowssn_{o}.toml")
                   for o in ("prostate", "urethra")}


def load_config(path):
    with open(path, "rb") as f:
        cfg = tomllib.load(f)
    cfg["run"]["config_file"] = os.path.relpath(path, REPO_ROOT)
    return cfg


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--organ", type=str, required=True, choices=["prostate", "urethra"])
    parser.add_argument("--config", type=str, default=None,
                        help="Flow-SSN config (default: FLOWSSN_CONFIGS[organ]).")
    parser.add_argument("--root_dir", type=str,
                        default=os.environ.get("LUNDPROBE_ROOT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "lund-probe")),
                        help="Folder with basePart/ and extendedPart/. Defaults to $LUNDPROBE_ROOT.")
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--run_id", type=str, default=None)
    parser.add_argument("--metrics_dir", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=200,
                        help="Maximum epochs, replacing the config's (also the length of the cosine "
                             "lr schedule). Early stopping (the config's patience, in validations) "
                             "still applies. The run name gets _ep<N>.")
    parser.add_argument("--gpu_mem_fraction", type=float, default=0.9,
                        help="Cap on PyTorch's share of the GPU memory (see train_UNet.py).")
    args = parser.parse_args()

    try:
        from comet_settings import COMET_ENV
        for key, value in COMET_ENV.items():
            os.environ.setdefault(key, value)
    except ImportError:
        print("No comet_settings.py; using COMET_* from the environment.")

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
        disabled=not os.getenv("COMET_API_KEY"),   # no key: train without logging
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
        dataset_type="basePart", min_annotations=1, target_class=args.organ)
    val_loader = dataloader_crop.get_val_patient_loader(args.root_dir, num_workers=args.num_workers)
    print(f"Validation: {len(val_loader.dataset)} patients, every {tcfg['val_every']} epochs")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(args.gpu_mem_fraction)
    use_amp = device.type == "cuda" and bool(tcfg.get("amp", True)) and torch.cuda.is_bf16_supported()
    print("AMP:", "bf16" if use_amp else "off (float32)")

    model = build_flowssn(cfg["model"]).to(device)
    loss_fn = build_flowssn_loss(cfg["loss"])
    optimizer, scheduler = make_optimizer(model.optimizer_groups(tcfg["lr"]), tcfg["lr"],
                                          tcfg["weight_decay"], tcfg["epochs"])
    print(f"Parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M")

    def predict_softmax(images):
        """[1 - p, p] of the deterministic sample u = mu(x).
        The transported field itself is the probability (channels sum to 1); the
        model's to_probs would binarise it for two classes (see predict_v2.py)."""
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            d = model.base_dist(images)
            y = model.solve(d.loc, images if model.cond_flow else None)
        p = y[:, 1:2].float().clamp(0, 1)
        return torch.cat([1 - p, p], dim=1)

    fieldnames = ["run_id", "experiment", "epoch", "train_loss", "val_loss", "val_bce", "val_mse",
                  "dice", "is_best"]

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
            val_loss = val["bce"]
            experiment.log_metrics({"train_loss": train_loss, "val_bce": val["bce"], "val_mse": val["mse"],
                                    "val_loss": val_loss, "learning_rate": lr_now, "dice": val["dice"]},
                                   step=epoch)
            row = {"run_id": args.run_id or exp_name, "experiment": exp_name, "epoch": epoch,
                   "train_loss": train_loss, "val_loss": val_loss, "val_bce": val["bce"],
                   "val_mse": val["mse"], "dice": val["dice"], "is_best": False}
            print(f"Epoch {epoch} | Train {train_loss:.5f} | val BCE {val['bce']:.6f} | "
                  f"MSE {val['mse']:.6f} | Dice {val['dice']:.4f} | lr {lr_now:.2e}")

            save(os.path.join(checkpoint_dir, "last_model.pth"), epoch, val_bce=val["bce"])
            if val_loss < best_val:
                best_val, no_improve, row["is_best"] = val_loss, 0, True
                save(os.path.join(checkpoint_dir, "best_model.pth"), epoch, val_bce=val["bce"],
                     val_mse=val["mse"], dice=val["dice"])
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
