"""
Test-set predictions for every uncertainty method, from the checkpoints in
<models_dir>/<method>/<organ>/best_model.pth (one binary network per organ).

    baseline  the deterministic U-Net, one pass stored N times (no spread)
    mcd       the U-Net trained with dropout 0.1, dropout active at test time,
              N stochastic passes; BasicUNet only in its blocks at 1/4
              resolution and below (BASICUNET_MCD_BLOCKS)
    tta       the deterministic U-Net (models/baseline/), N transforms: LR flip
              (every other sample) + axial rotation from U(-15, 15) degrees (tta_params)
    condunet  the rater-conditioned U-Net, one prediction per annotator = 9 samples
    probunet  N prior samples of ProbabilisticUnet3D
    phiseg    N prior samples of PHiSeg3D
    flowssn   N samples of Flow-SSN

The test set is loaded with dataloader_crop (1 x 1 x 2.5 mm, central
256 x 256 x 64). Output per case: <out_dir>/<method>/case_<i>_b0.npz with
prostate_samples (the whole prostate, urethra included) and urethra_samples,
each (N, H, W, D) probabilities (float16 by default, see --dtype), and patient_id.

Run from the repository root (README.md lists the command for every method):
    python -m prediction.predict_v2 --methods probunet --models_dir models/probunet/models
                         --out_dir results/probabilistic/predictions --n_samples 50
"""
import argparse
import json
import os
import sys
from datetime import datetime

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from uq import dataloader_crop
from uq.method_io import DEV_PATIENTS, case_patient_id
from uq.networks.phiseg3D import PHiSeg3D
from uq.networks.probabilisticUNet import ProbabilisticUnet3D
from uq.train_common import build_seg_net
from training.train_conditioned_ensemble import RATERS, predict_all_raters

METHODS = ["baseline", "mcd", "tta", "condunet", "probunet", "phiseg", "flowssn"]
# The models/ subfolder of each method; TTA runs the deterministic baseline U-Net.
MODEL_FOLDER = {m: m for m in METHODS} | {"tta": "baseline"}
LATENT_METHODS = ("probunet", "phiseg")
ORGANS = ["prostate", "urethra"]

# TTA: LR flip on every other sample and a rotation of at most 15 degrees, each
# sample with its own angle.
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


def flip_lr(x):
    """Flip (B, C, H, W, D) along H."""
    return torch.flip(x, dims=(2,))


def rotate(x, angle_deg):
    """Rotate (B, C, H, W, D) by angle_deg degrees in the axial (H-W) plane, each
    slice on its own. The grid coordinates of affine_grid are ordered (D, W, H),
    so the rotation acts on the second and third; H and W are both 256 voxels of
    1 mm, so the normalised coordinates keep the angles."""
    angle = float(np.radians(angle_deg))
    cos_a, sin_a = float(np.cos(angle)), float(np.sin(angle))
    theta = torch.tensor(
        [[1, 0,      0,     0],
         [0, cos_a,  sin_a, 0],
         [0, -sin_a, cos_a, 0]],
        dtype=x.dtype, device=x.device,
    ).unsqueeze(0).expand(x.shape[0], -1, -1)
    grid = F.affine_grid(theta.contiguous(), x.size(), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)


def load_state(path, device):
    return torch.load(path, map_location=device, weights_only=False)


def load_unet(path, device):
    """A U-Net from train_UNet.py / train_conditioned_ensemble.py, built from the
    set-up recorded in its checkpoint."""
    ckpt = load_state(path, device)
    channels = [int(c) for c in str(ckpt["channels"]).split(",")]
    m = build_seg_net(ckpt["arch"], ckpt.get("in_channels", 1), ckpt["out_channels"], channels,
                      ckpt["dropout"], norm=ckpt["norm"], num_res_units=ckpt["num_res_units"])
    m.load_state_dict(ckpt["model_state_dict"])
    return m.to(device).eval()


# MC dropout in BasicUNet: only the blocks at 1/4 resolution and below. Element-wise
# dropout at full and 1/2 resolution gives per-voxel noise (grain in the std maps);
# in the deeper blocks it varies whole regions once upsampled (cf. Bayesian SegNet,
# which kept dropout to the central layers).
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
# Samplers: each returns {organ: (N, H, W, D)} foreground probabilities for one image
# ---------------------------------------------------------------

def load_latent_model(method, path, device):
    """ProbUNet / PHiSeg from a checkpoint that carries its model_config."""
    ckpt = load_state(path, device)
    cls = ProbabilisticUnet3D if method == "probunet" else PHiSeg3D
    model = cls(**ckpt["model_config"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    return model.eval()


def load_flowssn(path, device):
    """Flow-SSN from train_FlowSSN.py, built from the config stored in the checkpoint."""
    from uq.networks.flowssn import build_flowssn
    ckpt = load_state(path, device)
    model = build_flowssn(ckpt["flowssn_config"]["model"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    return model.eval()


def make_sampler(method, models_dir, n_samples, device):
    """Load the method's network per organ; return (sample_fn, checkpoint paths)."""
    models, paths = {}, []
    for organ in ORGANS:
        path = os.path.join(models_dir, MODEL_FOLDER[method], organ, "best_model.pth")
        if not os.path.exists(path):
            print(f"[{method}] no {organ} network ({path}) - predicting without {organ}")
            continue
        if method in LATENT_METHODS:
            model = load_latent_model(method, path, device)
        elif method == "flowssn":
            model = load_flowssn(path, device)
        else:
            model = load_unet(path, device)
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
        # The transported field is a probability (the two channels sum to 1), so its
        # foreground channel is the sample. The model's to_probs is not used: for two
        # classes it gives exactly 0 or 1, i.e. thresholds every sample at 0.5.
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
        # Sample i: flip or not (alternating), then a rotation drawn from
        # U(-TTA_MAX_ANGLE, +TTA_MAX_ANGLE); predicted, then rotated back and
        # unflipped. The same N transforms for every case (fixed seed).
        params = tta_params(n_samples)

        def one(model, x, flip, angle):
            t = flip_lr(x) if flip else x
            y = rotate(model(rotate(t, angle)), -angle)
            return torch.softmax(flip_lr(y) if flip else y, dim=1)[0, 1]

        def sample(x):
            return {o: torch.stack([one(m, x, f, a) for f, a in params]) for o, m in models.items()}
    return sample, paths


# ---------------------------------------------------------------
# Main
# ---------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    parser.add_argument("--n_samples", type=int, default=9)
    parser.add_argument("--models_dir", required=True,
                        help="Folder with <method>/<organ>/best_model.pth, e.g. models/probunet/models.")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--root_dir",
                        default=os.environ.get("LUNDPROBE_ROOT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "lund-probe")))
    parser.add_argument("--max_cases", type=int, default=None,
                        help="Only the first N test cases (for a quick check).")
    parser.add_argument("--patients", nargs="+", default=None,
                        help="Only these patient ids (folder names, e.g. newAcq_250d6075dd465a1a). "
                             "Files keep their case_<i> index in the full test set.")
    parser.add_argument("--set", default="all", choices=["test", "dev", "all"],
                        help="Patient set when --patients is not given: 'test' = the 30 final test "
                             "patients, 'dev' = the five development patients (method_io.DEV_PATIENTS), "
                             "'all' = all 35 (default).")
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
    if not args.patients and args.set != "all":
        dev = set(DEV_PATIENTS)
        case_indices = [i for i in case_indices if (patient_ids[i] in dev) == (args.set == "dev")]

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
                probs = sample_fn(image.to(device))

            np.savez_compressed(
                out_path,
                patient_id=np.array(patient_ids[case_idx]),
                **{f"{o}_samples": p.float().cpu().numpy().astype(args.dtype) for o, p in probs.items()},
            )

        manifest[method] = {
            "checkpoints": [os.path.relpath(p, REPO_ROOT) for p in sources],
            "n_samples": args.n_samples,
            **({"tta_transforms": tta_transforms(args.n_samples)} if method == "tta" else {}),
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
