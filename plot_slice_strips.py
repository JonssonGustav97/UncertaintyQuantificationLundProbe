"""Per-patient figures on axial slices, overlaid on the T2 image:

  slice strips   one figure per organ and map: the mean probability P ("mean")
                 or the Bernoulli std sqrt(P(1 - P)) ("std"; "var" = its square)
                 on evenly spaced slices through the
                 prostate, one row per method with the annotators on top. The
                 overlay's opacity rises with its value. P is the annotators' mean
                 t (as in evaluate_all.py) or the mean over a method's samples,
                 so a deterministic baseline has one too.
  sample strips  both organs in one figure: the individual samples of the
                 sample-based methods (SAMPLE_METHODS) next to the individual
                 annotators, on the organ's central slice.

evaluate_all.py draws both for every evaluated patient. Standalone, from scripts/:
    python plot_slice_strips.py --case 5
    python plot_slice_strips.py --case 5 --n_slices 7 --stats var --methods mcd phiseg
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import dataloader_crop
from method_io import (METHODS, ORGANS, annotator_variance, case_patient_id, load_method_case,
                       predicted_variance, root_dir)
from plot_utils import SLOT_TITLES, ordered_slots
# The conditioned ensemble's samples come out in this annotator order; the
# annotators' row of the sample strips is put in the same order so that each
# annotator stands above the sample conditioned on them.
from train_conditioned_ensemble import RATERS


def annotator_names(paths, organ):
    """mask_<organ>_<annotator>.nii(.gz) paths -> annotator names."""
    pre = f"mask_{organ}_"
    return [os.path.basename(p).lower()[len(pre):].split(".nii")[0] for p in paths]


# Map: (function of the mean probability P and the variance map V, colour map,
# colour-scale max, the value below which the overlay is transparent so the image
# shows, name). V is the article's variance map (method_io.annotator_variance /
# predicted_variance); with the n/(n-1) factor it can exceed 0.25, so the scales
# reach 0.3 (variance) and 0.55 (std). The std / var cut-offs hide the same voxels.
STATS = {
    "std":  (lambda p, v: np.sqrt(v), "inferno", 0.55, 0.02, "Std"),
    "var":  (lambda p, v: v, "inferno", 0.3, 0.0004, "Variance"),
    "mean": (lambda p, v: p, "viridis", 1.0, 0.02, "Mean probability"),
}

# Methods whose samples are draws from a distribution over segmentations (one per
# modelled annotator for the conditioned ensemble), shown in the sample strips.
SAMPLE_METHODS = ("condunet", "probunet", "phiseg", "flowssn")
N_SHOWN_SAMPLES = 9          # as many as there are annotators


def slice_positions(gt_prostate_mean, n_slices):
    """n_slices evenly spaced z indices from the first to the last slice that
    any annotator's prostate covers."""
    zs = np.where((gt_prostate_mean >= 0.5 / 9).any(axis=(0, 1)))[0]
    return np.unique(np.round(np.linspace(zs[0], zs[-1], n_slices)).astype(int))


def crop_box(gt_mean, margin=12):
    """In-plane box around every annotator's organ, square, with a margin."""
    ys, xs = np.where((gt_mean > 0).any(axis=2))
    cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
    half = max(ys.max() - ys.min(), xs.max() - xs.min()) / 2 + margin
    H, W = gt_mean.shape[:2]
    y0, x0 = int(max(cy - half, 0)), int(max(cx - half, 0))
    return slice(y0, int(min(cy + half, H))), slice(x0, int(min(cx + half, W)))


def _window(image, box, zs):
    return np.percentile(image[box[0], box[1]][..., list(zs)], (1, 99))


FS_SMALL, FS_LABEL = 10, 12   # tick labels and notes; row, slice and colour-bar labels

ALPHA_MAX  = 0.85   # opacity of the overlay at its strongest
ALPHA_RAMP = 0.35   # ... reached at this fraction of the colour-scale max; below it the
                    # overlay fades out linearly, so the low (dark) end of the colour map
                    # shows the image through it instead of a black halo


def _overlay(ax, image, overlay, box, z, lo, hi, cmap, vmax, show):
    """T2 slice with the map on top, its opacity rising with the value. Returns a
    ScalarMappable for the colour bar. The two are blended here into one opaque RGB
    image, since EPS (PostScript) cannot draw transparent images."""
    g = np.clip((image[box[0], box[1], z].T - lo) / max(hi - lo, 1e-8), 0, 1)[..., None]
    v = overlay[box[0], box[1], z].T
    norm = matplotlib.colors.Normalize(0, vmax)
    rgb = plt.get_cmap(cmap)(norm(v))[..., :3]
    a = np.where(v < show, 0, ALPHA_MAX * np.clip(v / (ALPHA_RAMP * vmax), 0, 1))[..., None]
    ax.imshow((1 - a) * g + a * rgb, interpolation="none")
    ax.set_xticks([])
    ax.set_yticks([])
    return matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap)


def plot_organ_strip(image, rows, zs, box, out, stats=("mean", "var"), tile=0.85, notes=None):
    """rows: [(label, mean probability map P, variance map V)], each (H, W, D). One
    block of columns per map in `stats` (STATS[stat] of P, V on the slices zs), side by side, each
    with its colour bar below. notes: one text per row (or None), written to the
    right of the row."""
    lo, hi = _window(image, box, zs)
    n = len(zs)
    # A narrow empty column between the blocks.
    widths = [w for i in range(len(stats)) for w in ([0.12] if i else []) + [1] * n]
    fig, axes = plt.subplots(len(rows), len(widths), squeeze=False, layout="constrained",
                             gridspec_kw={"width_ratios": widths},
                             figsize=(tile * sum(widths) + 1.6, tile * len(rows) + 1.3))
    fig.get_layout_engine().set(w_pad=0.01, h_pad=0.01, wspace=0.01, hspace=0.01)
    for i, stat in enumerate(stats):
        stat_fn, cmap, vmax, show, stat_name = STATS[stat]
        c0 = i * (n + 1)
        if i:
            for ax in axes[:, c0 - 1]:
                ax.axis("off")
        for r, (label, p, v) in enumerate(rows):
            m = stat_fn(p, v)
            for c, z in enumerate(zs):
                ax = axes[r, c0 + c]
                sm = _overlay(ax, image, m, box, z, lo, hi, cmap, vmax, show)
                if r == 0:
                    # Low z is the apex, high z the base (bladder side) in this crop.
                    end = "Apex" if c == 0 else "Base" if c == n - 1 else ""
                    if end:
                        ax.set_title(end, fontsize=FS_LABEL)
                if c == 0 and i == 0:
                    ax.set_ylabel(label, fontsize=FS_LABEL, rotation=0, ha="right", va="center", labelpad=4)
        cb = fig.colorbar(sm, ax=axes[:, c0:c0 + n], location="bottom", shrink=1.0, aspect=40,
                          pad=0.01)
        cb.set_label(stat_name, fontsize=FS_LABEL)
        cb.ax.tick_params(labelsize=FS_SMALL)
    _write_notes(axes[:, -1], notes)
    _save(fig, out)


def _write_notes(last_col_axes, notes):
    """Each row's text to the right of its last tile (the saved figure's tight
    bounding box takes it in)."""
    for ax, note in zip(last_col_axes, notes or []):
        if note:
            ax.text(1.06, 0.5, note, transform=ax.transAxes, ha="left", va="center",
                    fontsize=FS_SMALL, linespacing=1.4)


def map_scores(p, t, u, v):
    """The whole-volume scores of a method against the annotators, as in
    evaluate_all.py: Soft Dice of the mean map p against the annotators' mean t,
    and on the variance maps u (method) and v (annotators) the bias (total
    predicted / total annotator variance), CoS and J_w."""
    p, t = p.astype(np.float64).ravel(), t.astype(np.float64).ravel()
    u, v = u.astype(np.float64).ravel(), v.astype(np.float64).ravel()
    return {"soft_dice": 2 * np.minimum(p, t).sum() / (p.sum() + t.sum()),
            "bias": u.sum() / v.sum(),
            "cos": (u * v).sum() / np.sqrt((u ** 2).sum() * (v ** 2).sum()),
            "wjac": np.minimum(u, v).sum() / np.maximum(u, v).sum()}


def set_scores(samples, obs, thr=0.5, eps=1e-6):
    """GED (D^2, d = 1 - IoU, self-pairs left out) and Hungarian-matched IoU of the
    samples against the annotators, both binarised at thr, as in evaluate_all.py."""
    from scipy.optimize import linear_sum_assignment
    a = (samples.reshape(len(samples), -1) >= thr).astype(np.float32)
    b = (obs.reshape(len(obs), -1) >= thr).astype(np.float32)

    def dist(x, y):
        inter = x @ y.T
        return 1 - (inter + eps) / (x.sum(1)[:, None] + y.sum(1)[None, :] - inter + eps)

    off = lambda d: d[~np.eye(len(d), dtype=bool)].mean() if len(d) > 1 else 0.0
    d_ab = dist(a, b)
    r, c = linear_sum_assignment(d_ab)
    return {"ged": 2 * d_ab.mean() - off(dist(a, a)) - off(dist(b, b)), "hm": 1 - d_ab[r, c].mean()}


def plot_sample_strip(image, gt_obs, method_samples, organs, out,
                      n_show=N_SHOWN_SAMPLES, tile=0.8, annotators=None):
    """Both organs in one figure: per organ a block with the annotators' masks and
    each method's first n_show samples (foreground probability) on the organ's
    central slice, cropped to the organ.

    gt_obs         : {organ: (N, H, W, D)} the annotators' masks (voxel fractions)
    method_samples : {method: {organ: (S, H, W, D)}}
    annotators     : {organ: [annotator name of each mask in gt_obs]}. When given,
                     the annotators are put in RATERS order (the conditioned
                     ensemble's sample order, so each annotator stands above the
                     sample conditioned on them). Columns are not labelled.
    """
    cmap, show = "viridis", 0.02
    methods = [m for m in ordered_slots(method_samples) if m in SAMPLE_METHODS]
    if annotators:
        gt_obs = dict(gt_obs)
        for organ in organs:
            names = annotators[organ]
            order = sorted(range(len(names)), key=lambda i: RATERS.index(names[i])
                           if names[i] in RATERS else len(RATERS) + i)
            gt_obs[organ] = gt_obs[organ][order]
    blocks = []
    for organ in organs:
        rows = [("Annotators", gt_obs[organ])] + \
               [(SLOT_TITLES.get(m, m).replace(". ", ".\n"), method_samples[m][organ])
                for m in methods if organ in method_samples[m]]
        blocks.append((organ, rows))
    # One grid for both organs (so every tile has the same size), with a thin
    # empty row between the organ blocks.
    heights = []
    for i, (_, rows) in enumerate(blocks):
        heights += ([0.25] if i else []) + [1] * len(rows)
    fig, axes = plt.subplots(len(heights), n_show, squeeze=False, layout="constrained",
                             gridspec_kw={"height_ratios": heights},
                             figsize=(tile * n_show + 1.4, tile * sum(heights) + 1.0))
    fig.get_layout_engine().set(w_pad=0.01, h_pad=0.01, wspace=0.01, hspace=0.01)
    im, row0 = None, 0
    for i, (organ, rows) in enumerate(blocks):
        if i:
            for ax in axes[row0]:
                ax.axis("off")
            row0 += 1
        t = gt_obs[organ].mean(axis=0)
        zs = np.where((t >= 0.5 / len(gt_obs[organ])).any(axis=(0, 1)))[0]
        z = int(zs[len(zs) // 2])
        box = crop_box(t, margin=12 if organ == "prostate" else 10)
        lo, hi = _window(image, box, [z])
        for r, (label, samples) in enumerate(rows):
            for c in range(n_show):
                ax = axes[row0 + r, c]
                if c < len(samples):
                    im = _overlay(ax, image, samples[c], box, z, lo, hi, cmap, 1.0, show)
                else:
                    ax.axis("off")
                if c == 0:
                    ax.set_ylabel(label, fontsize=FS_LABEL, rotation=0, ha="right", va="center", labelpad=4)
            if r:   # the method's GED / HM-IoU over the whole volume, on the shown samples
                s = set_scores(samples, gt_obs[organ])
                _write_notes([axes[row0 + r, n_show - 1]],
                             [f"GED {s['ged']:.3f}\nHM-IoU {s['hm']:.3f}"])
        axes[row0, n_show // 2].set_title(organ.capitalize(), fontsize=FS_LABEL + 1, fontweight="bold")
        row0 += len(rows)
    if im is not None:
        cb = fig.colorbar(im, ax=axes, location="bottom", shrink=1.0, aspect=50, pad=0.01)
        cb.set_label("Foreground probability", fontsize=FS_LABEL)
        cb.ax.tick_params(labelsize=FS_SMALL)
    _save(fig, out)


def _save(fig, out):
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    fig.savefig(out.replace(".png", ".pdf"), bbox_inches="tight")
    fig.savefig(out.replace(".png", ".eps"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_patient(image, gt_obs, method_means, method_vars, method_samples, case_name, out_dir, organs=ORGANS, n_slices=7, stats=("mean", "std"), annotators=None):
    """All the per-patient figures.

    image          : (H, W, D) T2
    gt_obs         : {organ: (N, H, W, D)} annotators' masks
    annotators     : {organ: [annotator of each mask]} (see plot_sample_strip)
    method_means   : {method: {organ: (H, W, D)}} mean probability over the samples
    method_vars    : {method: {organ: (H, W, D)}} variance map (method_io.predicted_variance)
    method_samples : {method: {organ: (S, H, W, D)}} samples of SAMPLE_METHODS (>= the shown ones)
    """
    gt_mean = {o: gt_obs[o].mean(axis=0) for o in organs}
    gt_var = {o: annotator_variance(gt_obs[o]) for o in organs}
    n_obs = len(gt_obs[organs[0]])
    zs = slice_positions(gt_obs["prostate"].mean(axis=0), n_slices)
    box = crop_box(gt_obs["prostate"].mean(axis=0))
    for organ in organs:
        rows = [(f"Annotators\n(n = {n_obs})", gt_mean[organ], gt_var[organ])]
        rows += [(SLOT_TITLES.get(m, m).replace(". ", ".\n"), method_means[m][organ],
                  method_vars[m][organ])
                 for m in ordered_slots(method_means) if organ in method_means[m]]
        # Whole-volume scores of each method against the annotators.
        scores = [None] + [map_scores(p, gt_mean[organ], u, gt_var[organ]) for _, p, u in rows[1:]]
        for stat in stats:      # one figure per map
            if stat == "mean":
                notes = [s and f"Soft Dice\n{s['soft_dice']:.3f}" for s in scores]
            else:
                notes = [s and f"Bias {s['bias']:.2f}\nCoS {s['cos']:.2f}\n$J_w$ {s['wjac']:.2f}"
                         for s in scores]
            plot_organ_strip(image, rows, zs, box,
                             os.path.join(out_dir, "slice_strips", f"{case_name}_{stat}_{organ}.png"),
                             (stat,), tile=0.95, notes=notes)
    if any(m in SAMPLE_METHODS for m in method_samples):
        plot_sample_strip(image, gt_obs, method_samples, list(organs),
                          os.path.join(out_dir, "sample_strips", f"{case_name}_samples.png"),
                          annotators=annotators)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--case", type=int, default=5, help="Index in the test set (case_<i>_b0).")
    p.add_argument("--n_slices", type=int, default=7)
    p.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    p.add_argument("--organs", nargs="+", default=ORGANS, choices=ORGANS)
    p.add_argument("--stats", nargs="+", default=["mean", "std"], choices=list(STATS))
    p.add_argument("--out_dir", default="figures")
    args = p.parse_args()

    test_loader = dataloader_crop.get_dataloaders(
        root_dir=os.environ.get("LUNDPROBE_ROOT", root_dir), batch_size=1,
        num_workers=0, dataset_type="extendedPart")
    ds = test_loader.dataset
    patient_id = case_patient_id(ds.data[args.case])
    item = ds[args.case]
    image = item["image"][0].numpy()                                      # (H, W, D)
    gt_obs = {o: item[o][:, 0].numpy() for o in ORGANS}                   # (N, H, W, D)

    case_name = f"case_{args.case}_b0"
    means, variances, samples = {}, {}, {}
    for m in ordered_slots(args.methods):
        s = load_method_case(METHODS[m], case_name, patient_id)
        if s is None:
            print(f"[{m}] no predictions for {case_name} - skipped")
            continue
        means[m] = {o: v.mean(axis=0) for o, v in s.items()}
        variances[m] = {o: predicted_variance(m, v) for o, v in s.items()}
        if m in SAMPLE_METHODS:
            samples[m] = {o: v[:N_SHOWN_SAMPLES] for o, v in s.items()}
    plot_patient(image, gt_obs, means, variances, samples, case_name, args.out_dir,
                 organs=args.organs, n_slices=args.n_slices, stats=args.stats,
                 annotators={o: annotator_names(ds.data[args.case][o], o) for o in ORGANS})


if __name__ == "__main__":
    main()
