"""
Test-set predictions for every uncertainty method, from the checkpoints in
scripts/models/<method>/ (see each folder's source.json for where it came from).

    baseline  the deterministic U-Nets (models/baseline/<organ>/), one pass
              stored N times (no spread; GED / HM against the N observers)
    condunet  rater-conditioned U-Nets (models/condunet/<organ>/), one
              prediction per annotator = 9 samples
    mcd       binary U-Nets, dropout 0.1 active at test time, N stochastic passes
              (models/mcd/<organ>/); BasicUNet only in its blocks at 1/4
              resolution and below (BASICUNET_MCD_BLOCKS)
    tta       the deterministic binary U-Nets (models/baseline/<organ>/), N
              transforms as the training augmentation: LR flip (every other
              sample) + in-plane rotation from U(-15, 15) degrees (tta_params)
    ensemble  one pass per annotator-fine-tuned U-Net (models/ensemble/*/)
    probunet  N prior samples of ProbabilisticUnet3D (models/probunet/<organ>/)
    phiseg    N prior samples of PHiSeg3D (models/phiseg/<organ>/)

mcd, tta, probunet and phiseg use one binary network per organ (prostate
whole, urethra); the ensemble is still multiclass (class 1 = prostate without
the urethra, 2 = rectum, 3 = urethra). The old multiclass mcd/tta/baseline
U-Nets, ProbUNet and PHiSeg are kept in models/multiclass/.

All models are trained on the crop geometry, so the test set is loaded with
dataloader_crop (1 x 1 x 2.5 mm, central 256 x 256 x 64). Output per case:
predictionsV2/<method>/case_<i>_b0.npz, each array (N, H, W, D) probabilities
(float16 by default, see --dtype) — the format evaluate_all.py / method_io.py read:

    prostate_samples        the whole prostate (urethra included)
    urethra_samples
    rectum_samples          multiclass methods only

For the multiclass networks the whole prostate is P(class 1) + P(class 3).
(Files written before the switch to the whole prostate held prostate minus
urethra in prostate_samples and the whole prostate in prostate_whole_samples;
method_io reads the latter from them.)

Run from scripts/:  python predict_v2.py            (all methods)
                    python predict_v2.py --methods tta phiseg --max_cases 2
"""
import argparse
import glob
import json
import os
import sys
from datetime import datetime

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPTS_DIR)
sys.path.insert(0, os.path.dirname(SCRIPTS_DIR))      # for engine.TTA

import numpy as np
import torch
from tqdm import tqdm

import dataloader_crop
from engine.TTA import MONAITTAPredictor
from method_io import case_patient_id
from phiseg3D import PHiSeg3D
from probabilisticUNet import ProbabilisticUnet3D
from train_common import build_seg_net
from train_conditioned_ensemble import RATERS, predict_all_raters

METHODS = ["baseline", "mcd", "tta", "ensemble", "condunet", "probunet", "phiseg", "flowssn"]
ORGAN_CHANNEL = {"prostate": 1, "rectum": 2, "urethra": 3}
# Per-organ binary networks: method -> models/ subfolder(s) holding <organ>/best_model.pth,
# the first that exists is used. TTA runs the deterministic baseline U-Net.
BINARY_METHODS = {"baseline": ("baseline",), "mcd": ("mcd",), "tta": ("TTA", "tta", "baseline"),
                  "condunet": ("condunet", "CondEnsemble"), "probunet": ("probunet",),
                  "phiseg": ("phiseg",), "flowssn": ("flowssn",)}
LATENT_METHODS = ("probunet", "phiseg")
BINARY_ORGANS = ["prostate", "urethra"]

# TTA as the training augmentation (dataloader_crop): LR flip with probability
# 0.5 and an in-plane rotation of at most 15 degrees. Every sample has its own
# angle, so any number of distinct samples; half of them flipped.
TTA_MAX_ANGLE = 15.0
TTA_SEED = 0


def tta_params(n, max_angle=TTA_MAX_ANGLE, seed=TTA_SEED):
    """[(flip, angle in degrees)] of the n TTA samples: flip alternating, angle
    drawn uniformly from [-max_angle, max_angle] with a fixed seed."""
    angles = np.random.default_rng(seed).uniform(-max_angle, max_angle, n)
    return [(bool(i % 2), float(a)) for i, a in enumerate(angles)]


def tta_transforms(n):
    """Readable names of the TTA samples, for the manifest."""
    return [f"{'flip+' if f else ''}rot{a:+.2f}" for f, a in tta_params(n)]


def build_unet(channels=(16, 32, 64, 128, 256), out_channels=4, dropout=0.3, in_channels=1,
               norm="batch", num_res_units=2, arch="unet"):
    # Same configuration as train_UNet.py / train_ensemble_UNet.py; the
    # defaults are the multiclass crop U-Net the ensemble starts from. New runs
    # use instance norm and record it in the checkpoint ("norm"), as they do
    # num_res_units (2 in every checkpoint from before it was recorded) and
    # arch ("unet" before it was recorded).
    return build_seg_net(arch, in_channels, out_channels, channels, dropout, norm=norm,
                         num_res_units=num_res_units)


def load_state(path, device):
    return torch.load(path, map_location=device, weights_only=False)


def load_unet(path, device):
    ckpt = load_state(path, device)
    if "channels" in ckpt:                      # newer members record their set-up
        channels = [int(c) for c in str(ckpt["channels"]).split(",")]
        m = build_unet(channels, ckpt.get("out_channels", 4), ckpt.get("dropout", 0.3),
                       norm=ckpt.get("norm", "batch"), num_res_units=ckpt.get("num_res_units", 2),
                       arch=ckpt.get("arch", "unet"))
    else:
        m = build_unet()
    m.load_state_dict(ckpt["model_state_dict"])
    return m.to(device).eval()


def load_binary_unet(folder, device):
    """models/<method>/<organ>/: best_model.pth (+ source.json). Newer
    checkpoints record dropout and norm; older ones take the dropout from
    source.json and used batch norm."""
    path = os.path.join(folder, "best_model.pth")
    src = {}
    if os.path.exists(os.path.join(folder, "source.json")):
        with open(os.path.join(folder, "source.json")) as f:
            src = json.load(f)
    ckpt = load_state(path, device)
    channels = [int(c) for c in str(ckpt.get("channels", src.get("channels"))).split(",")]
    dropout = ckpt.get("dropout", src.get("dropout"))
    if dropout is None:
        raise ValueError(f"{folder}: dropout neither in the checkpoint nor in source.json")
    m = build_unet(channels, ckpt.get("out_channels", 2), dropout, ckpt.get("in_channels", 1),
                   norm=ckpt.get("norm", "batch"), num_res_units=ckpt.get("num_res_units", 2),
                   arch=ckpt.get("arch", "unet"))
    m.load_state_dict(ckpt["model_state_dict"])
    return m.to(device).eval(), path


# MC dropout in BasicUNet: only the blocks at 1/4 resolution and below. Its
# element-wise dropout at full and 1/2 resolution makes the per-voxel noise that
# shows up as grain in the std maps (case 5: 0.028 -> 0.002); in the deeper
# blocks it varies whole regions once upsampled (cf. Bayesian SegNet, which
# kept dropout to the central layers). The network and weights are unchanged.
BASICUNET_MCD_BLOCKS = ("down_2", "down_3", "down_4", "upcat_4", "upcat_3")


def enable_dropout(m, blocks=None):
    """Dropout layers in train mode for MC sampling: all of them, or with
    `blocks` only those in these top-level submodules."""
    for name, mod in m.named_modules():
        if (isinstance(mod, (torch.nn.Dropout, torch.nn.Dropout2d, torch.nn.Dropout3d))
                and (blocks is None or name.split(".")[0] in blocks)):
            mod.train()


def mcd_blocks(model):
    """The blocks MC dropout runs in for this network (None = all)."""
    return BASICUNET_MCD_BLOCKS if type(model).__name__ == "BasicUNet" else None


# ---------------------------------------------------------------
# Samplers: each returns (N, C, H, W, D) softmax probabilities for one image
# ---------------------------------------------------------------

def load_latent_model(method, path, device):
    """ProbUNet / PHiSeg from a checkpoint that carries its model_config."""
    ckpt = load_state(path, device)
    cls = ProbabilisticUnet3D if method == "probunet" else PHiSeg3D
    model = cls(**ckpt["model_config"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    return model.eval()


def load_flowssn(path, device):
    """Flow-SSN from train_FlowSSN.py: DrDryg's network, built from the config
    stored in the checkpoint (needs his lundprobe-uncertainty/src, see there)."""
    from train_FlowSSN import build_flowssn
    ckpt = load_state(path, device)
    model = build_flowssn(ckpt["flowssn_config"]["model"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    return model.eval()


def make_binary_sampler(method, models_dir, n_samples, device):
    """mcd / tta / probunet / phiseg with one binary network per organ. The
    sample function returns {organ: (N, H, W, D)} foreground probabilities."""
    models, paths = {}, []
    for organ in BINARY_ORGANS:
        folder = next((os.path.join(models_dir, d, organ) for d in BINARY_METHODS[method]
                       if os.path.exists(os.path.join(models_dir, d, organ, "best_model.pth"))), None)
        if folder is None:
            print(f"[{method}] no {organ} network in {models_dir}/{'|'.join(BINARY_METHODS[method])} "
                  f"- predicting without {organ}")
            continue
        if method in LATENT_METHODS:
            path = os.path.join(folder, "best_model.pth")
            model = load_latent_model(method, path, device)
        elif method == "flowssn":
            path = os.path.join(folder, "best_model.pth")
            model = load_flowssn(path, device)
        else:
            model, path = load_binary_unet(folder, device)
        if method == "mcd":
            enable_dropout(model, mcd_blocks(model))
        models[organ] = model
        paths.append(path)
    if not models:
        raise FileNotFoundError(f"[{method}] no networks found under {models_dir}")

    if method in LATENT_METHODS:
        def sample(x):
            out = {}
            for o, m in models.items():
                m.forward(x, training=False)
                out[o] = torch.stack([torch.softmax(m.sample(), dim=1)[0, 1] for _ in range(n_samples)])
            return out
    elif method == "flowssn":
        # N draws u ~ N(mu(x), 1), each transported by the flow (eval_T Euler steps).
        # The transported field is already a probability (the two channels sum to 1,
        # each in [0, 1]), so its foreground channel is the sample. Not the model's
        # to_probs: for two classes, "shift to a minimum of 0, renormalise" gives
        # exactly 0 or 1, i.e. thresholds every sample at 0.5.
        def sample(x):
            out = {}
            for o, m in models.items():
                d = m.base_dist(x)
                ctx = x if m.cond_flow else None
                out[o] = torch.stack([m.solve(d.sample(), ctx)[0, 1].clamp(0, 1)
                                      for _ in range(n_samples)])
            return out
    elif method == "baseline":
        # One deterministic pass, repeated N times so that GED and Hungarian
        # matching see N (identical) samples against the N observers.
        def sample(x):
            return {o: torch.softmax(m(x), dim=1)[0, 1].expand(n_samples, *x.shape[2:])
                    for o, m in models.items()}
    elif method == "condunet":
        # One prediction per modelled annotator (RATERS order) = the samples.
        if n_samples != len(RATERS):
            raise ValueError(f"condunet gives one sample per annotator ({len(RATERS)}), "
                             f"not {n_samples}")

        def sample(x):
            return {o: predict_all_raters(m, x)[:, 0, 1] for o, m in models.items()}
    elif method == "mcd":
        def sample(x):
            return {o: torch.stack([torch.softmax(m(x), dim=1)[0, 1] for _ in range(n_samples)])
                    for o, m in models.items()}
    else:
        # Sample i: LR flip or not (alternating), then an in-plane rotation drawn
        # from U(-TTA_MAX_ANGLE, +TTA_MAX_ANGLE); predicted, then rotated back and
        # unflipped. The same N transforms for every case (fixed seed).
        params = tta_params(n_samples)

        def one(model, x, flip, angle):
            t = MONAITTAPredictor._flip_lr(x) if flip else x
            y = model(MONAITTAPredictor._rotate(t, angle))
            y = MONAITTAPredictor._rotate(y, -angle)
            return torch.softmax(MONAITTAPredictor._flip_lr(y) if flip else y, dim=1)[0, 1]

        def sample(x):
            return {o: torch.stack([one(m, x, f, a) for f, a in params]) for o, m in models.items()}
    return sample, paths


def organ_arrays(probs):
    """Sampler output -> {npz key: (N, H, W, D) tensor}. prostate_samples is
    the whole prostate (urethra included)."""
    if isinstance(probs, dict):                       # binary networks
        return {f"{o}_samples": p for o, p in probs.items()}
    # Multiclass: class 1 is the prostate without the urethra, so the whole
    # prostate is P(class 1) + P(class 3).
    out = {f"{o}_samples": probs[:, ch] for o, ch in ORGAN_CHANNEL.items()}
    out["prostate_samples"] = probs[:, ORGAN_CHANNEL["prostate"]] + probs[:, ORGAN_CHANNEL["urethra"]]
    return out


def make_sampler(method, models_dir, n_samples, device):
    """Load the method's model(s); return (sample_fn, list of checkpoint paths)."""
    if method in BINARY_METHODS:
        return make_binary_sampler(method, models_dir, n_samples, device)

    if method == "ensemble":
        paths = sorted(glob.glob(os.path.join(models_dir, "ensemble", "*", "best_model.pth")))
        if len(paths) != n_samples:
            raise ValueError(f"Ensemble has {len(paths)} members in {models_dir}/ensemble, "
                             f"but {n_samples} samples were requested (one per member).")
        members = [load_unet(p, device) for p in paths]

        def sample(x):
            return torch.stack([torch.softmax(m(x), dim=1)[0] for m in members])
        return sample, paths

    raise ValueError(f"Unknown method {method}")


# ---------------------------------------------------------------
# Main
# ---------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    parser.add_argument("--n_samples", type=int, default=9)
    parser.add_argument("--models_dir", default=os.path.join(SCRIPTS_DIR, "models"))
    parser.add_argument("--out_dir", default=os.path.join(SCRIPTS_DIR, "predictionsV2"))
    parser.add_argument("--root_dir",
                        default=os.environ.get("LUNDPROBE_ROOT", r"F:\dataset\LundProbe\lund-probe"))
    parser.add_argument("--max_cases", type=int, default=None,
                        help="Only the first N test cases (for a quick check).")
    parser.add_argument("--patients", nargs="+", default=None,
                        help="Only these patient ids (folder names, e.g. newAcq_250d6075dd465a1a). "
                             "Files keep their case_<i> index in the full test set.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Redo cases whose .npz already exists (default: skip them).")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dtype", default="float16", choices=["float16", "float32"],
                        help="Storage type of the probabilities. float16 files are ~200x "
                             "smaller (tiny float32 probabilities do not compress) with a "
                             "max error of ~2.5e-4; method_io reads them back as float32.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_loader = dataloader_crop.get_dataloaders(
        root_dir=args.root_dir, batch_size=1, num_workers=0, dataset_type="extendedPart")
    patient_ids = [case_patient_id(s) for s in test_loader.dataset.data]
    n_cases = len(patient_ids) if args.max_cases is None else min(args.max_cases, len(patient_ids))
    if args.patients:
        missing = set(args.patients) - set(patient_ids)
        if missing:
            raise ValueError(f"Not in the test set: {sorted(missing)}")
    # Only the selected cases are loaded; files keep the index in the full test set.
    case_indices = [i for i in range(n_cases) if not args.patients or patient_ids[i] in args.patients]

    manifest_path = os.path.join(args.out_dir, "manifest.json")
    manifest = {}
    if os.path.exists(manifest_path):
        with open(manifest_path) as f:
            manifest = json.load(f)

    for method in args.methods:
        out_dir = os.path.join(args.out_dir, method)
        os.makedirs(out_dir, exist_ok=True)
        sample_fn, sources = make_sampler(method, args.models_dir, args.n_samples, device)
        torch.manual_seed(args.seed)

        for case_idx in tqdm(case_indices, desc=method):
            case_name = f"case_{case_idx}_b0"
            out_path = os.path.join(out_dir, f"{case_name}.npz")
            if os.path.exists(out_path) and not args.overwrite:
                continue

            image = torch.as_tensor(np.asarray(test_loader.dataset[case_idx]["image"]))[None]
            with torch.no_grad():
                # (N, C, H, W, D), or {organ: (N, H, W, D)} for binary networks
                probs = sample_fn(image.to(device))

            np.savez_compressed(
                out_path,
                patient_id=np.array(patient_ids[case_idx]),
                **{key: arr.float().cpu().numpy().astype(args.dtype)
                   for key, arr in organ_arrays(probs).items()},
            )

        manifest[method] = {
            "checkpoints": [os.path.relpath(p, SCRIPTS_DIR) for p in sources],
            "networks": "binary per organ" if method in BINARY_METHODS else "multiclass",
            "n_samples": args.n_samples,
            **({"tta_transforms": tta_transforms(args.n_samples)} if method == "tta" else {}),
            # Which dropout blocks MC sampling used (BasicUNet: 1/4 resolution and below).
            **({"mcd_dropout_blocks": "BasicUNet: " + ", ".join(BASICUNET_MCD_BLOCKS)
                                      + "; UNet: all"} if method == "mcd" else {}),
            "geometry": "dataloader_crop: 1x1x2.5 mm, central 256x256x64",
            "seed": args.seed,
            "dtype": args.dtype,
            "created": datetime.now().isoformat(timespec="seconds"),
        }
        with open(manifest_path, "w") as f:
            json.dump(manifest, f, indent=2)

        del sample_fn
        torch.cuda.empty_cache()
        print(f"[{method}] saved to {out_dir}")
