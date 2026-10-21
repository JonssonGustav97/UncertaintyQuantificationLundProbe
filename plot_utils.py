import os
import numpy as np
import matplotlib.pyplot as plt
import torch

# ── crop settings ─────────────────────────────────────────────────────────────
CROP_PAD  = 15
CROP_SIZE = 48

ORGAN_FIXED_WINDOW = {
    "prostate": (31, 32,  100, 157, 108, 165),
    "rectum":   (34, 35,   97, 157, 128, 188),
    "urethra":  (18, 39,   88, 168,  97, 177),
}


# ── public helpers ────────────────────────────────────────────────────────────

def reference_crop(gt_vol: np.ndarray,
                   pad: int = CROP_PAD,
                   min_size: int = CROP_SIZE):

    z    = _best_z(gt_vol > 0.5)
    crop = _organ_crop(gt_vol[:, :, z], pad=pad, min_size=min_size)
    return z, crop


def _best_z(volume_3d: np.ndarray, fallback: int = 32) -> int:
    counts = (volume_3d > 0).sum(axis=(0, 1))
    return int(np.argmax(counts)) if counts.max() > 0 else min(fallback, volume_3d.shape[-1] - 1)


def _organ_crop(ref_2d: np.ndarray,
                pad: int = CROP_PAD,
                min_size: int = CROP_SIZE):
    H, W  = ref_2d.shape
    fg_r  = np.where(np.any(ref_2d > 0, axis=1))[0]
    fg_c  = np.where(np.any(ref_2d > 0, axis=0))[0]

    if len(fg_r) == 0:
        cr, cc = H // 2, W // 2
        r0, r1 = cr - min_size // 2, cr + min_size // 2
        c0, c1 = cc - min_size // 2, cc + min_size // 2
    else:
        r0, r1 = fg_r[0] - pad, fg_r[-1] + pad + 1
        c0, c1 = fg_c[0] - pad, fg_c[-1] + pad + 1
        cr, cc = (r0 + r1) // 2, (c0 + c1) // 2
        if r1 - r0 < min_size:
            r0, r1 = cr - min_size // 2, cr + min_size // 2
        if c1 - c0 < min_size:
            c0, c1 = cc - min_size // 2, cc + min_size // 2

    return max(0, r0), min(H, r1), max(0, c0), min(W, c1)


def _apply(arr_2d: np.ndarray, crop) -> np.ndarray:
    r0, r1, c0, c1 = crop
    return np.rot90(arr_2d[r0:r1, c0:c1], k=1)

CASE_WINDOW_PAD      = 8
CASE_WINDOW_MIN_SIDE = 28


def case_z_range(organ, ref_vols, thr=0.5):
    """(z_start, z_end) for an organ in this case: as many slices as its
    ORGAN_FIXED_WINDOW (one for prostate/rectum, a slab for the urethra), but
    centred on where the organ is in ref_vols — the slice with the most
    foreground for a single slice, the foreground's centre of mass for a slab.
    The fixed windows were tuned for the resize geometry and miss organs in
    the crop geometry. Returns the fixed range if ref_vols hold no foreground."""
    win  = ORGAN_FIXED_WINDOW.get(organ)
    span = (win[1] - win[0]) if win is not None else 1
    fg   = None
    for vol in ref_vols:
        counts = (np.asarray(vol) >= thr).sum(axis=(0, 1))
        fg = counts if fg is None else fg + counts
    if fg is None or fg.max() == 0:
        return (win[0], win[1]) if win is not None else None
    D = len(fg)
    if span == 1:
        zc = int(np.argmax(fg))
    else:
        zc = int(round(float((np.arange(D) * fg).sum() / fg.sum())))
    z0 = max(0, min(zc - span // 2, D - span))
    return z0, z0 + span


def case_window(vols, z_start, z_end, thr=0.5,
                pad=CASE_WINDOW_PAD, min_side=CASE_WINDOW_MIN_SIDE,
                pct=(0.5, 99.5)):

    rows, cols, shape = [], [], None
    for vol in vols:
        shape = vol.shape
        proj  = vol[:, :, z_start:z_end].max(axis=2) >= thr
        if not proj.any():
            continue
        rr, cc = np.where(proj)
        rows.append(rr)
        cols.append(cc)

    if not rows or shape is None:
        return None

    rr = np.concatenate(rows)
    cc = np.concatenate(cols)
    r_lo, r_hi = np.percentile(rr, pct)
    c_lo, c_hi = np.percentile(cc, pct)

    side = max(r_hi - r_lo, c_hi - c_lo) + 2 * pad
    side = int(max(side, min_side))

    H, W   = shape[0], shape[1]
    cr, cc_= (r_lo + r_hi) / 2, (c_lo + c_hi) / 2
    r0     = int(round(cr - side / 2))
    c0     = int(round(cc_ - side / 2))
    r0     = max(0, min(r0, H - side))
    c0     = max(0, min(c0, W - side))
    return r0, r0 + side, c0, c0 + side


def plot_case_results(image, gt_mask, pred_mask, organ_name, case_name,
                      save_dir, *, z=None, crop=None):
    os.makedirs(save_dir, exist_ok=True)
    if z is None:
        fg = np.where(gt_mask > 0)
        z  = int(np.median(fg[2])) if len(fg[2]) > 0 else image.shape[2] // 2
    if crop is None:
        crop = _organ_crop(gt_mask[:, :, z])

    def p(a): return _apply(a[:, :, z], crop)

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    axes[0].imshow(p(image),   cmap="gray")
    axes[0].imshow(p(gt_mask), cmap="Reds",  alpha=0.45)
    axes[0].set_title(f"{organ_name}: GT (mean)")
    axes[0].axis("off")
    axes[1].imshow(p(image),     cmap="gray")
    axes[1].imshow(p(pred_mask), cmap="Blues", alpha=0.45)
    axes[1].set_title(f"{organ_name}: Mean Prediction")
    axes[1].axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{case_name}_{organ_name}.pdf"),
                dpi=200, bbox_inches="tight")
    plt.close()


def plot_entropy_results(image, pred_entropy, gt_entropy, case_name,
                         organ_name, save_dir, title_prefix="",
                         *, z=None, crop=None):
    os.makedirs(save_dir, exist_ok=True)
    if z is None:
        z = image.shape[2] // 2
    if crop is None:
        crop = _organ_crop(pred_entropy[:, :, z])

    def p(a): return _apply(a[:, :, z], crop)

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    axes[0].imshow(p(image),        cmap="gray")
    axes[0].imshow(p(pred_entropy), cmap="hot", alpha=0.65)
    axes[0].set_title(f"{title_prefix}Entropy")
    axes[0].axis("off")
    axes[1].imshow(p(image),      cmap="gray")
    axes[1].imshow(p(gt_entropy), cmap="hot", alpha=0.65)
    axes[1].set_title("GT Entropy")
    axes[1].axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{case_name}_{organ_name}_entropy.pdf"),
                dpi=200, bbox_inches="tight")
    plt.close()


def plot_sample_slices(image, samples, case_name, organ, save_dir, thr=0.5,
                       sample_label_prefix="S", *, z=None, crop=None):
    """
    Grid of up to 8 binary samples.  Pass z and crop from reference_crop()
    so all panels share the same fixed window — shifts between samples remain
    visible rather than being re-centred.
    """
    os.makedirs(save_dir, exist_ok=True)
    if z is None:
        mean_vol = np.mean(np.stack(samples, axis=0), axis=0)
        z        = _best_z(mean_vol > thr)
    if crop is None:
        mean_vol = np.mean(np.stack(samples, axis=0), axis=0)
        crop     = _organ_crop(mean_vol[:, :, z])

    # samples[i] is (H,W,D) — slice first, then crop+flip the 2D result
    def p(a2d): return _apply(a2d, crop)

    n    = min(len(samples), 8)
    fig, axes = plt.subplots(1, n, figsize=(2.5 * n, 3))
    if n == 1:
        axes = [axes]
    for i in range(n):
        binary = (samples[i][:, :, z] >= thr).astype(np.float32)
        axes[i].imshow(p(binary), cmap="gray", vmin=0, vmax=1)
        axes[i].set_title(f"{sample_label_prefix}{i+1}", fontsize=8)
        axes[i].axis("off")

    plt.suptitle(f"{organ}  |  {case_name}  |  z={z}", fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{case_name}_{organ}_samples.pdf"),
                dpi=150, bbox_inches="tight")
    plt.close()


# Canonical organ order for every figure — rows, columns and legend entries
# all follow this so the reader sees the same sequence in each plot.
ORGAN_PLOT_ORDER = ("prostate", "urethra", "rectum")

_ORGAN_ROW_ORDER = ORGAN_PLOT_ORDER


def _ordered_organs(organs):
    """Canonical order first, then anything else, preserving the caller's order."""
    known = [o for o in ORGAN_PLOT_ORDER if o in organs]
    extra = [o for o in organs if o not in ORGAN_PLOT_ORDER]
    return known + extra


def plot_sample_slices_multi_organ(
    image, organ_data, case_name, save_dir, thr=0.5,
    sample_label_prefix="S",
    organs=_ORGAN_ROW_ORDER,
    filename_suffix="samples",
):
    """
    3 × n_samples grid: one row per organ (prostate / urethra / rectum),
    one column per sample.  Each row uses the z-slice and crop computed from
    its own GT so structures stay correctly framed.

    organ_data : dict  organ_name -> {
                     "samples" : list of (H, W, D) np.ndarray,
                     "z"       : int,
                     "crop"    : (r0, r1, c0, c1),
                 }
    """
    os.makedirs(save_dir, exist_ok=True)
    present = [o for o in _ordered_organs(organs) if o in organ_data]
    if not present:
        return

    n_cols = min(max(len(organ_data[o]["samples"]) for o in present), 8)
    n_rows = len(present)

    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(2.5 * n_cols, 2.8 * n_rows),
                             squeeze=False)

    # Derive a consistent fallback from the image shape (same for every patient).
    _s = organ_data[present[0]]["samples"][0]   # (H, W, D)
    H, W, D = _s.shape
    _default_crop = (H // 4, 3 * H // 4, W // 4, 3 * W // 4)

    for row_idx, organ in enumerate(present):
        samples = organ_data[organ]["samples"]
        win     = ORGAN_FIXED_WINDOW.get(organ)
        if win is not None:
            z_start, z_end, r0, r1, c0, c1 = win
            crop = (r0, r1, c0, c1)
        else:
            z_start, z_end = D // 2, D // 2 + 1
            crop = _default_crop

        # organ label to the left of the row
        axes[row_idx, 0].text(
            -0.12, 0.5, organ.capitalize(),
            transform=axes[row_idx, 0].transAxes,
            fontsize=9, va="center", ha="right",
            rotation=90, fontweight="bold",
        )

        for col_idx in range(n_cols):
            ax = axes[row_idx, col_idx]
            if col_idx < len(samples):
                proj   = samples[col_idx][:, :, z_start:z_end].max(axis=2)
                binary = (proj >= thr).astype(np.float32)
                ax.imshow(_apply(binary, crop), cmap="gray", vmin=0, vmax=1)
            if row_idx == 0:
                ax.set_title(f"{sample_label_prefix}{col_idx + 1}", fontsize=8)
            ax.axis("off")

    plt.suptitle(case_name, fontsize=9, y=1.01)
    plt.tight_layout()
    plt.savefig(
        os.path.join(save_dir, f"{case_name}_organs_{filename_suffix}.pdf"),
        dpi=150, bbox_inches="tight",
    )
    plt.close()


def plot_mean_std(image, mean_prob, std_prob, gt_mean, gt_std,
                  case_name, organ, save_dir, *, z=None, crop=None):
    """
    4-panel: GT mean | GT std | Mean prediction | Pred std.
    Pass z and crop from reference_crop() to share the window with all other
    plots for the same organ/case.
    """
    os.makedirs(save_dir, exist_ok=True)
    if isinstance(mean_prob, torch.Tensor): mean_prob = mean_prob.cpu().numpy()
    if isinstance(std_prob,  torch.Tensor): std_prob  = std_prob.cpu().numpy()
    if isinstance(gt_mean,   torch.Tensor): gt_mean   = gt_mean.cpu().numpy()
    if isinstance(gt_std,    torch.Tensor): gt_std    = gt_std.cpu().numpy()

    if z is None:
        z = _best_z(gt_mean > 0.5) if (gt_mean > 0.5).any() else _best_z(mean_prob > 0.5)
    if crop is None:
        crop = _organ_crop(gt_mean[:, :, z])

    def p(a): return _apply(a[:, :, z], crop)

    pred_vmax   = max(float(std_prob.max()),  1e-6)
    gt_std_vmax = max(float(gt_std.max()),    1e-6)

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    axes[0].imshow(p(gt_mean), cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("GT mean");  axes[0].axis("off")

    im_gstd = axes[1].imshow(p(gt_std), cmap="hot", vmin=0, vmax=gt_std_vmax)
    axes[1].set_title("GT std");   axes[1].axis("off")
    plt.colorbar(im_gstd, ax=axes[1], fraction=0.046, pad=0.04)

    im_mean = axes[2].imshow(p(mean_prob), cmap="gray", vmin=0, vmax=1)
    axes[2].set_title("Mean prediction"); axes[2].axis("off")
    plt.colorbar(im_mean, ax=axes[2], fraction=0.046, pad=0.04)

    im_std = axes[3].imshow(p(std_prob), cmap="hot", vmin=0, vmax=pred_vmax)
    axes[3].set_title("Pred std (uncertainty)"); axes[3].axis("off")
    plt.colorbar(im_std, ax=axes[3], fraction=0.046, pad=0.04)

    plt.suptitle(f"{organ}  |  {case_name}  |  z={z}", fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{case_name}_{organ}_mean_std.pdf"),
                dpi=200, bbox_inches="tight")
    plt.close()


def plot_mean_std_multi_organ(organ_data, case_name, save_dir,
                              organs=_ORGAN_ROW_ORDER):
    """
    3 rows × 4 cols: [GT mean | GT std | Mean prediction | Pred std] per organ.
    All rows share prostate's z-slice; each organ keeps its own crop.

    organ_data : dict  organ -> {
        "mean_np":    np.ndarray (H, W, D),
        "std_np":     np.ndarray (H, W, D),
        "gt_mean_np": np.ndarray (H, W, D),
        "gt_std_np":  np.ndarray (H, W, D),
        "z":          int,
        "crop":       (r0, r1, c0, c1),
    }
    """
    os.makedirs(save_dir, exist_ok=True)
    present = [o for o in _ordered_organs(organs) if o in organ_data]
    if not present:
        return

    n_rows = len(present)

    # Consistent fallback derived purely from array shape (same for every patient).
    _ref = organ_data[present[0]]["gt_mean_np"]
    H, W, D = _ref.shape
    _default_crop = (H // 4, 3 * H // 4, W // 4, 3 * W // 4)

    # 4 equal image columns + 1 narrow dedicated colorbar column so the
    # rightmost image is never shrunk to make room for the colorbar.
    from matplotlib.gridspec import GridSpec
    fig  = plt.figure(figsize=(21, 5 * n_rows))
    gs   = GridSpec(n_rows, 5, figure=fig,
                    width_ratios=[1, 1, 1, 1, 0.06],
                    wspace=0.04, hspace=0.08)
    axes  = [[fig.add_subplot(gs[r, c]) for c in range(4)] for r in range(n_rows)]
    cbaxs = [fig.add_subplot(gs[r, 4]) for r in range(n_rows)]

    col_titles = ["GT mean", "GT std", "Mean prediction", "Pred std (uncertainty)"]
    for ci, title in enumerate(col_titles):
        axes[0][ci].set_title(title, fontsize=10)

    for row_idx, organ in enumerate(present):
        d   = organ_data[organ]
        win = ORGAN_FIXED_WINDOW.get(organ)
        if win is not None:
            z_start, z_end, r0, r1, c0, c1 = win
            crop = (r0, r1, c0, c1)
        else:
            z_start, z_end = D // 2, D // 2 + 1
            crop = _default_crop

        def p(a): return _apply(a[:, :, z_start:z_end].max(axis=2), crop)

        gt_mean_np  = d["gt_mean_np"]
        gt_std_np   = d["gt_std_np"]
        mean_np     = d["mean_np"]
        std_np      = d["std_np"]
        pred_vmax   = max(float(std_np.max()),    1e-6)
        gt_std_vmax = max(float(gt_std_np.max()), 1e-6)

        axes[row_idx][0].text(
            -0.12, 0.5, organ.capitalize(),
            transform=axes[row_idx][0].transAxes,
            fontsize=9, va="center", ha="right",
            rotation=90, fontweight="bold",
        )

        axes[row_idx][0].imshow(p(gt_mean_np), cmap="gray", vmin=0, vmax=1)
        axes[row_idx][0].axis("off")

        axes[row_idx][1].imshow(p(gt_std_np), cmap="hot", vmin=0, vmax=gt_std_vmax)
        axes[row_idx][1].axis("off")

        axes[row_idx][2].imshow(p(mean_np), cmap="gray", vmin=0, vmax=1)
        axes[row_idx][2].axis("off")

        im_std = axes[row_idx][3].imshow(p(std_np), cmap="hot", vmin=0, vmax=pred_vmax)
        axes[row_idx][3].axis("off")
        fig.colorbar(im_std, cax=cbaxs[row_idx])

    plt.suptitle(case_name, fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{case_name}_organs_mean_std.pdf"),
                dpi=200, bbox_inches="tight")
    plt.close()


def plot_global_reliability(stats_dict, save_path, title="Global Reliability Diagram",
                            panel_label=None, show_title=False, show_ylabel=True):
    markers = {"prostate": "o", "urethra": "s", "rectum": "^"}
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.plot([0, 1], [0, 1], "--", color="black", linewidth=2,
            label="Perfect Calibration")
    for organ in _ordered_organs(stats_dict):
        xs, ys = stats_dict[organ]
        ax.plot(xs, ys, marker=markers.get(organ, "o"),
                linewidth=2, label=organ.capitalize())
    ax.set_xlabel("Mean Predicted Probability", fontsize=13)
    if show_ylabel:
        ax.set_ylabel("Observed Frequency", fontsize=13)
    if show_title:
        ax.set_title(title, fontsize=13)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=20)
    if panel_label is not None:
        ax.text(0.97, 0.04, panel_label,
                transform=ax.transAxes,
                fontsize=20, fontweight="bold", va="bottom", ha="right")
    plt.tight_layout()
    plt.savefig(save_path.replace('.png', '.pdf'), dpi=300)
    plt.close()


# Display titles drawn above each panel of the combined grids (panel letters
# were replaced by these).  "gt" is the human annotator consensus.
SLOT_TITLES = {
    "gt":        "Human",
    "baseline":  "Baseline U-Net",
    "condunet":  "Cond. Ensemble",
    "mcd":       "MCD",
    "ensemble":  "Deep Ensembles",
    "tta":       "TTA",
    "probunet":  "ProbUNet",
    "phiseg":    "PHiSeg",
    "flowssn":   "Flow-SSN",
    "diffusion": "Diffusion",
}

# Order of the method panels in every combined figure (PHiSeg between ProbUNet
# and Diffusion). A figure only gets panels for the methods it is given data
# for, so e.g. Diffusion appears as soon as its predictions are evaluated.
METHOD_SLOT_ORDER = ("baseline", "mcd", "ensemble", "tta", "condunet", "probunet", "phiseg",
                     "flowssn", "diffusion")


def ordered_slots(names, with_gt=False):
    """The given method names in METHOD_SLOT_ORDER (unknown ones last),
    optionally preceded by the "gt" (Human) slot."""
    names   = [n for n in names if n != "gt"]
    present = [m for m in METHOD_SLOT_ORDER if m in names]
    present += [m for m in names if m not in METHOD_SLOT_ORDER]
    return (["gt"] if with_gt else []) + present


def grid_layout(slots, n_cols):
    """[(slot, row, col, title)] placing `slots` row by row, n_cols per row."""
    return [(s, i // n_cols, i % n_cols, SLOT_TITLES.get(s, s))
            for i, s in enumerate(slots)]


def plot_global_reliability_grid(method_stats, save_path,
                                 axis_fontsize=18, tick_fontsize=15,
                                 legend_fontsize=22, title_fontsize=22,
                                 markersize=10, panel_in=5.5, n_cols=3, method_ace=None):
    """
    Combined reliability-diagram figure, one panel per method in
    METHOD_SLOT_ORDER, n_cols per row. A shorter last row is centred, e.g.

        MCD        Deep Ensembles   TTA
              ProbUNet      PHiSeg

    One shared legend sits in a single row above all panels, so it never
    covers data and does not depend on a free grid slot.
    Y-axis label and tick labels only on the first panel of each row; X-axis
    label and tick labels only on the bottom row.

    panel_in : panel size in inches.

    method_stats : dict  method_name -> stats_dict (organ -> (xs, ys) or
                   (xs, ys, yerr_lo, yerr_hi) to draw error bars).
                   Only methods in this dict get a panel.
    method_ace   : dict  method_name -> {organ: ACE}, written in each panel.
    """
    markers = {"prostate": "o", "urethra": "s", "rectum": "^"}
    methods = ordered_slots(method_stats)
    n_cols  = min(n_cols, max(len(methods), 1))
    n_rows  = max(1, -(-len(methods) // n_cols))
    legend_in = 2.2 * legend_fontsize / 72.0
    fig_h     = panel_in * n_rows + legend_in
    fig = plt.figure(figsize=(panel_in * n_cols, fig_h))
    # Two grid columns per panel, so a short last row can shift by half a panel.
    gs = fig.add_gridspec(n_rows, 2 * n_cols)

    # Handles for the one shared legend, collected in first-seen order and
    # deduplicated by label (organs repeat across panels).
    legend_handles, legend_labels = [], []

    def _collect(handle, label):
        if label not in legend_labels:
            legend_handles.append(handle)
            legend_labels.append(label)

    for idx, method_name in enumerate(methods):
        row, pos   = divmod(idx, n_cols)
        in_row     = min(n_cols, len(methods) - row * n_cols)
        start      = (n_cols - in_row) + 2 * pos
        ax         = fig.add_subplot(gs[row, start:start + 2])
        stats_dict = method_stats.get(method_name, {})
        panel_title = SLOT_TITLES.get(method_name, method_name)

        organ_colors = {}
        line, = ax.plot([0, 1], [0, 1], "--", color="black", linewidth=2,
                        label="Perfect Calibration")
        _collect(line, "Perfect Calibration")
        for organ in _ordered_organs(stats_dict):
            xs, ys = stats_dict[organ][:2]
            line, = ax.plot(xs, ys, marker=markers.get(organ, "o"),
                            markersize=markersize, linewidth=2,
                            label=organ.capitalize())
            _collect(line, organ.capitalize())
            # Optional (xs, ys, yerr_lo, yerr_hi): spread over patients.
            if len(stats_dict[organ]) == 4:
                err_lo, err_hi = stats_dict[organ][2:]
                ax.errorbar(xs, ys, yerr=[err_lo, err_hi], fmt="none",
                            ecolor=line.get_color(), elinewidth=1.5,
                            capsize=5, alpha=0.8)
            organ_colors[organ] = line.get_color()

        # ACE per organ (mean over patients) in the lower right, which the
        # curves leave free, in the organ's colour.
        aces = [(o, v) for o, v in (method_ace or {}).get(method_name, {}).items()
                if o in organ_colors and np.isfinite(v)]
        for k, (organ, v) in enumerate(reversed(aces)):
            ax.text(0.97, 0.04 + k * 0.085, f"ACE {organ} {v:.3f}", transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=tick_fontsize, color=organ_colors[organ],
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1.5))

        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.3)
        ax.tick_params(axis="both", labelsize=tick_fontsize)

        if pos == 0:
            ax.set_ylabel("Observed Frequency", fontsize=axis_fontsize)
        else:
            ax.tick_params(axis="y", labelleft=False)
        # x labels on every panel with no panel below it (the shorter, centred
        # last row leaves the outer panels of the row above uncovered).
        last_in_row = len(methods) - (n_rows - 1) * n_cols
        last_start  = n_cols - last_in_row
        covered     = row == n_rows - 2 and start < last_start + 2 * last_in_row \
            and start + 2 > last_start
        if row == n_rows - 1 or (row == n_rows - 2 and not covered):
            ax.set_xlabel("Mean Predicted Probability", fontsize=axis_fontsize)
        else:
            ax.tick_params(axis="x", labelbottom=False)
        ax.set_title(panel_title, fontsize=title_fontsize, fontweight="bold")

    fig.tight_layout(rect=(0, 0, 1, 1 - legend_in / fig_h), w_pad=0.8, h_pad=0.8)
    if legend_handles:
        fig.legend(legend_handles, legend_labels, loc="upper center",
                   bbox_to_anchor=(0.5, 1.0), ncol=len(legend_labels),
                   fontsize=legend_fontsize, frameon=False,
                   markerscale=1.4, handlelength=3.0, columnspacing=1.5)

    plt.savefig(save_path.replace('.png', '.pdf'), dpi=300)
    plt.savefig(save_path, dpi=150)       # and a PNG, like the other figures
    plt.close()


# Per-organ sample counts for the combined sample grid — rectum has fewer
# usable annotator samples than prostate/urethra, so the tail of its column is
# left blank.  Every tile is the same size, so the organs stay comparable.
SAMPLE_GRID_ORGANS    = ORGAN_PLOT_ORDER
SAMPLE_GRID_N_SAMPLES = {"prostate": 9, "urethra": 9, "rectum": 4}

# Columns of the combined sample grid. Each block is 9 samples wide, so two
# columns fill a page width; three would make the tiles tiny.
SAMPLE_GRID_COLS = 2


def plot_sample_grid_all_methods(panel_organ_samples, case_name, save_dir,
                                 organs=SAMPLE_GRID_ORGANS,
                                 n_samples=SAMPLE_GRID_N_SAMPLES,
                                 thr=0.5, title_fontsize=22, cell_size=1.5,
                                 per_case_window=True, label_fontsize=18,
                                 layout=None):
    """
    One combined figure with the GT organ x sample grid plus every method's,
    arranged via `layout` (default: Human first, then the given methods in
    METHOD_SLOT_ORDER, SAMPLE_GRID_COLS per row), e.g.

        Human           MCD
        Deep Ensembles  TTA
        ProbUNet        PHiSeg

    Per-block: rows = organs (prostate / urethra / rectum), columns = samples —
    samples run *across* each organ's row.  Every tile is the same size, so
    rectum's row (4 samples rather than 9) simply ends early and the rest of it
    is blank.  Each block is boxed and titled with its method name above the
    box, and the organ names are drawn to the left of the leftmost column's
    boxes, one per row (every column shares the same organ order).

    per_case_window : crop each organ to a box computed from this case's own
        data (shared by every panel, so shifts between methods stay visible)
        rather than the population ORGAN_FIXED_WINDOW.  The population box is
        several times larger than any single patient's organ, which is what
        makes structures look tiny in a dense grid.  Set False to go back to
        the fixed window.

    panel_organ_samples : dict  slot_name -> organ_data
        slot_name  : "gt" or a method name (see SLOT_TITLES)
        organ_data : dict  organ -> {"samples": list of (H, W, D) np.ndarray}
                     (same shape produced for organ_samples_pred in evaluate_all.py)
        Only the slots in this dict get a block.
    """
    from matplotlib.patches import Rectangle

    os.makedirs(save_dir, exist_ok=True)

    layout       = layout or grid_layout(
        ordered_slots(panel_organ_samples, with_gt="gt" in panel_organ_samples),
        SAMPLE_GRID_COLS)
    organs       = _ordered_organs(organs)
    n_rows_block = len(organs)                  # one row per organ
    n_cols_block = max(n_samples.values())      # samples run across
    outer_rows   = max(r for _, r, _, _ in layout) + 1
    outer_cols   = max(c for _, _, c, _ in layout) + 1

    # Fallback crop/shape if no fixed window is defined for an organ.
    ref_shape = None
    for organ_data in panel_organ_samples.values():
        for organ in organs:
            samples = organ_data.get(organ, {}).get("samples")
            if samples:
                ref_shape = samples[0].shape
                break
        if ref_shape is not None:
            break

    # z-range and in-plane crop per organ, resolved once so every block shares
    # exactly one window per organ.
    organ_window = {}
    for organ in organs:
        win = ORGAN_FIXED_WINDOW.get(organ)
        if win is not None:
            z_start, z_end, r0, r1, c0, c1 = win
            crop = (r0, r1, c0, c1)
        elif ref_shape is not None:
            H, W, D = ref_shape
            z_start, z_end = D // 2, D // 2 + 1
            crop = (H // 4, 3 * H // 4, W // 4, 3 * W // 4)
        else:
            z_start, z_end, crop = 0, 1, None

        if per_case_window:
            vols = [s
                    for d in panel_organ_samples.values()
                    for s in d.get(organ, {}).get("samples", [])[:n_samples.get(organ, n_cols_block)]]
            # Slices from the observers (Human panel) when present.
            ref = panel_organ_samples.get("gt", {}).get(organ, {}).get("samples") or vols
            zr = case_z_range(organ, ref, thr=thr) if ref else None
            if zr is not None:
                z_start, z_end = zr
            tight = case_window(vols, z_start, z_end, thr=thr) if vols else None
            if tight is not None:
                crop = tight

        organ_window[organ] = (z_start, z_end, crop)

    # Lay the figure out in inches first, then convert to the figure fractions
    # add_gridspec wants.  Doing it the other way round leaves the default
    # subplot margins in play, which squashes each block vertically and makes
    # the square tiles letterbox — i.e. spurious white gaps between samples.
    title_in = title_fontsize / 72.0
    # Reserve a strip on the left for the organ row labels, sized from the
    # longest organ name at the requested font size rather than hard-coded.
    label_in = 0.62 * label_fontsize / 72.0 * max(len(o.capitalize()) for o in organs)

    block_w = cell_size * n_cols_block          # one cell_size per sample
    block_h = cell_size * n_rows_block          # one cell_size per organ
    # ~2.2 title-heights between stacked blocks: the title sits just above its
    # own box, leaving a little clear space under the box above so each title
    # still reads as belonging to the box below it.
    gap_h   = 2.2 * title_in
    # Only the leftmost column carries organ labels, so columns can sit close.
    gap_w   = 0.04 * block_w
    top_in  = 1.6 * title_in                    # room for the first title
    bot_in  = 0.3 * title_in

    fig_w = label_in + block_w * outer_cols + gap_w * (outer_cols - 1) + 0.05
    fig_h = top_in + block_h * outer_rows + gap_h * (outer_rows - 1) + bot_in

    fig = plt.figure(figsize=(fig_w, fig_h))
    outer_gs = fig.add_gridspec(
        outer_rows, outer_cols,
        hspace=gap_h / block_h, wspace=gap_w / block_w,
        left=label_in / fig_w, right=1.0 - 0.05 / fig_w,
        top=1.0 - top_in / fig_h, bottom=bot_in / fig_h,
    )

    for slot_name, row, col, panel_title in layout:
        cell       = outer_gs[row, col]
        organ_data = panel_organ_samples.get(slot_name, {})
        inner_gs   = cell.subgridspec(n_rows_block, n_cols_block,
                                      wspace=0.04, hspace=0.04)

        for r_idx, organ in enumerate(organs):
            n_this  = n_samples.get(organ, n_cols_block)
            samples = organ_data.get(organ, {}).get("samples", [])
            z_start, z_end, crop = organ_window[organ]

            for c_idx in range(n_cols_block):
                ax = fig.add_subplot(inner_gs[r_idx, c_idx])
                ax.axis("off")
                if c_idx >= n_this:
                    continue
                if c_idx < len(samples) and crop is not None:
                    proj   = samples[c_idx][:, :, z_start:z_end].max(axis=2)
                    binary = (proj >= thr).astype(np.float32)
                    ax.imshow(_apply(binary, crop), cmap="gray", vmin=0, vmax=1)

        pos = cell.get_position(fig)
        pad = 0.004
        fig.add_artist(Rectangle(
            (pos.x0 - pad, pos.y0 - pad),
            pos.width + 2 * pad, pos.height + 2 * pad,
            transform=fig.transFigure, fill=False,
            edgecolor="black", linewidth=2.0, zorder=10,
        ))
        fig.text((pos.x0 + pos.x1) / 2, pos.y1 + pad + 0.004, panel_title,
                 ha="center", va="bottom",
                 fontsize=title_fontsize, fontweight="bold")

        # Organ names to the left of the leftmost boxes, centred on their row.
        if col != 0:
            continue
        row_h = pos.height / n_rows_block
        for r_idx, organ in enumerate(organs):
            fig.text(pos.x0 - pad - 0.004, pos.y1 - (r_idx + 0.5) * row_h,
                     organ.capitalize(), ha="right", va="center",
                     fontsize=label_fontsize)

    for ext in ("pdf", "png"):
        plt.savefig(os.path.join(save_dir, f"{case_name}_all_methods_samples.{ext}"),
                    dpi=200 if ext == "pdf" else 120, bbox_inches="tight")
    plt.close()


MEAN_STD_GRID_COLS = 3


def plot_mean_std_grid_all_methods(panel_organ_data, case_name, save_dir,
                                   organs=_ORGAN_ROW_ORDER, title_fontsize=22,
                                   label_fontsize=18, layout=None,
                                   per_case_window=True):
    """
    One combined figure: a dedicated GT panel plus every method's mean/std
    panel, arranged via `layout` (default: Human first, then the given methods
    in METHOD_SLOT_ORDER, MEAN_STD_GRID_COLS per row), e.g.

        Human      MCD        Deep Ensembles
        TTA        ProbUNet   PHiSeg

    Per-panel block: one row per organ, two columns — [mean | std], no column
    titles. Organ names are drawn to the left of every box, one per row. One
    colorbar for the whole figure, on the far right, spanning the full figure
    height (every panel shares one global vmax so this is valid). Method titles
    sit centred above each box, with blocks packed close together.

    panel_organ_data : dict  slot_name -> organ_data
        slot_name  : "gt" or a method name (see SLOT_TITLES)
        organ_data : dict  organ -> {"mean_np": ndarray, "std_np": ndarray}
                     (H, W, D) arrays — GT panel's are GT mean/std, method
                     panels' are prediction mean/std.
        Only the slots in this dict get a panel.
    per_case_window : centre each organ's slices on this case's organ and fit
        the crop to it (see case_z_range / case_window), shared by all panels,
        instead of the fixed ORGAN_FIXED_WINDOW.
    """
    from matplotlib.patches import Rectangle

    os.makedirs(save_dir, exist_ok=True)

    layout         = layout or grid_layout(
        ordered_slots(panel_organ_data, with_gt="gt" in panel_organ_data),
        MEAN_STD_GRID_COLS)
    organs         = _ordered_organs(organs)
    present_organs = [o for o in organs if any(
        o in d for d in panel_organ_data.values()
    )] or list(organs)
    n_rows_block = len(present_organs)
    outer_rows   = max(r for _, r, _, _ in layout) + 1
    outer_cols   = max(c for _, _, c, _ in layout) + 1

    # Fallback crop/shape if no fixed window is defined for an organ.
    ref_shape = None
    for organ_data in panel_organ_data.values():
        for organ in present_organs:
            arr = organ_data.get(organ, {}).get("mean_np")
            if arr is not None:
                ref_shape = arr.shape
                break
        if ref_shape is not None:
            break

    # Global std scale across every panel/organ so one colorbar is valid.
    std_vmax = max(
        (float(d[o]["std_np"].max())
         for d in panel_organ_data.values() for o in present_organs if o in d),
        default=1e-6,
    )
    std_vmax = max(std_vmax, 1e-6)

    # Lay out in inches, then convert to figure fractions, so the gap between
    # columns is genuinely wide enough for the organ labels of the block to its
    # right rather than whatever the default wspace happens to leave.
    title_in = title_fontsize / 72.0
    label_in = 0.62 * label_fontsize / 72.0 * max(
        len(o.capitalize()) for o in present_organs
    )

    block_w  = 5.0
    block_h  = 2.3 * n_rows_block
    # Only the leftmost column carries organ labels, so the gaps between blocks
    # can stay tight — just the left margin has to fit a label.
    gap_w    = 0.10 * block_w
    gap_h    = 3.4 * title_in           # room for the method title
    top_in   = 1.6 * title_in
    bot_in   = 0.3 * title_in
    cbar_gap = 0.35
    cbar_w   = 0.18

    fig_w = (label_in + outer_cols * block_w + (outer_cols - 1) * gap_w
             + cbar_gap + cbar_w + 0.05)
    fig_h = top_in + outer_rows * block_h + (outer_rows - 1) * gap_h + bot_in

    fig = plt.figure(figsize=(fig_w, fig_h))
    outer_gs = fig.add_gridspec(
        outer_rows, outer_cols,
        hspace=gap_h / block_h, wspace=gap_w / block_w,
        left=label_in / fig_w,
        right=(label_in + outer_cols * block_w + (outer_cols - 1) * gap_w) / fig_w,
        top=1.0 - top_in / fig_h, bottom=bot_in / fig_h,
    )

    # One window per organ, shared by every panel.
    organ_window = {}
    for organ in present_organs:
        win = ORGAN_FIXED_WINDOW.get(organ)
        if win is not None:
            z_start, z_end, r0, r1, c0, c1 = win
            crop = (r0, r1, c0, c1)
        elif ref_shape is not None:
            H, W, D = ref_shape
            z_start, z_end = D // 2, D // 2 + 1
            crop = (H // 4, 3 * H // 4, W // 4, 3 * W // 4)
        else:
            z_start, z_end, crop = 0, 1, None
        if per_case_window:
            vols = [d[organ]["mean_np"] for d in panel_organ_data.values() if organ in d]
            gt_d = panel_organ_data.get("gt", {}).get(organ)
            zr = case_z_range(organ, [gt_d["mean_np"]] if gt_d is not None else vols)
            if zr is not None:
                z_start, z_end = zr
            tight = case_window(vols, z_start, z_end) if vols else None
            if tight is not None:
                crop = tight
        organ_window[organ] = (z_start, z_end, crop)

    im_std = None
    for slot_name, row, col, panel_title in layout:
        cell       = outer_gs[row, col]
        organ_data = panel_organ_data.get(slot_name, {})
        inner_gs   = cell.subgridspec(n_rows_block, 2, wspace=0.06, hspace=0.08)

        for r_idx, organ in enumerate(present_organs):
            d        = organ_data.get(organ)
            z_start, z_end, crop = organ_window[organ]

            ax_mean = fig.add_subplot(inner_gs[r_idx, 0])
            ax_std  = fig.add_subplot(inner_gs[r_idx, 1])
            ax_mean.axis("off")
            ax_std.axis("off")

            if d is not None and crop is not None:
                def p(a): return _apply(a[:, :, z_start:z_end].max(axis=2), crop)
                ax_mean.imshow(p(d["mean_np"]), cmap="gray", vmin=0, vmax=1)
                im_std = ax_std.imshow(p(d["std_np"]), cmap="hot", vmin=0, vmax=std_vmax)

        pos = cell.get_position(fig)
        pad = 0.006
        fig.add_artist(Rectangle(
            (pos.x0 - pad, pos.y0 - pad),
            pos.width + 2 * pad, pos.height + 2 * pad,
            transform=fig.transFigure, fill=False,
            edgecolor="black", linewidth=2.0, zorder=10,
        ))
        fig.text((pos.x0 + pos.x1) / 2, pos.y1 + 0.008, panel_title,
                 ha="center", va="bottom", fontsize=title_fontsize, fontweight="bold")

        # Organ names on the leftmost column only — the rows line up across the
        # whole figure, so repeating them on every block adds nothing.
        if col == 0:
            row_h = pos.height / n_rows_block
            for r_idx, organ in enumerate(present_organs):
                fig.text(pos.x0 - pad - 0.004, pos.y1 - (r_idx + 0.5) * row_h,
                         organ.capitalize(), ha="right", va="center",
                         fontsize=label_fontsize)

    cax = fig.add_axes([
        (fig_w - 0.05 - cbar_w) / fig_w, bot_in / fig_h,
        cbar_w / fig_w, 1.0 - (top_in + bot_in) / fig_h,
    ])
    if im_std is not None:
        fig.colorbar(im_std, cax=cax)
    else:
        cax.axis("off")

    for ext in ("pdf", "png"):
        plt.savefig(os.path.join(save_dir, f"{case_name}_all_methods_mean_std.{ext}"),
                    dpi=200 if ext == "pdf" else 120, bbox_inches="tight")
    plt.close()


# ── annotator-equivalence curves ─────────────────────────────────────────────

# One colour per method, the same in every panel of the curve figure.
# tab10 for the first ten methods (their colours unchanged), then tab20's lighter shades.
_METHOD_PALETTE = list(plt.get_cmap("tab10").colors) + list(plt.get_cmap("tab20").colors[1::2])
METHOD_COLORS = {m: _METHOD_PALETTE[i] for i, m in enumerate(METHOD_SLOT_ORDER)}


def equivalent_k(ks, curve, value):
    """Where `value` crosses the annotator curve, linearly interpolated.

    Returns (k, flag): flag "" for a crossing, "<" when the value lies on the
    k = 1 side of the whole curve (worse than one annotator), ">" when it lies
    beyond the curve's last point. The first crossing is used if the curve is
    not monotone.
    """
    if np.isnan(value):
        return np.nan, ""
    ok = ~np.isnan(curve)
    ks, c = np.asarray(ks)[ok], np.asarray(curve)[ok]
    if len(c) == 0:
        return np.nan, ""
    for i in range(len(c) - 1):
        lo, hi = c[i] - value, c[i + 1] - value
        if lo == 0:
            return float(ks[i]), ""
        if lo * hi < 0 or hi == 0:
            return float(ks[i] + (ks[i + 1] - ks[i]) * lo / (lo - hi)), ""
    if c[-1] == value:
        return float(ks[-1]), ""
    first_side = np.sign(c[0] - c[-1]) == np.sign(value - c[-1])
    return (float(ks[0]), "<") if first_side else (float(ks[-1]), ">")


def plot_annotator_curves(curves, method_values, metric_info, n_observers, save_path,
                          panel_w=3.3, panel_h=1.75):
    """
    How many annotators' worth of agreement each method reaches: one row per
    metric, one column per organ, the legend below (fits a portrait page at
    \\textwidth).

    The black line is the score of a bootstrap panel of k annotators against an
    independent N-annotator reference panel (evaluate_all.annotator_case_curve),
    (no spread drawn; its patient-bootstrap SE is in annotator_curve.csv); k runs from 1 to the N annotators
    there are. Each method is a horizontal line at its value: where it crosses
    the curve is how many annotators' worth the method reaches (the equivalent
    k, see equivalent_k).

    curves        : organ -> {key: (ks, value, se)}
    method_values : organ -> {method: {key: value aggregated over cases}}
    metric_info   : [(key, display name, better)] in row order
    n_observers   : N, the annotators per patient
    """
    organs  = list(curves)
    metrics = [m for m in metric_info if any(m[0] in curves[o] for o in organs)]
    fig, axes = plt.subplots(len(metrics), len(organs), squeeze=False, layout="constrained",
                             figsize=(panel_w * len(organs), panel_h * len(metrics) + 0.6))
    arrows  = {"higher": r"$\uparrow$", "lower": r"$\downarrow$", "closest to 1": r"$\rightarrow 1$"}
    handles = {}
    for j, organ in enumerate(organs):
        axes[0, j].set_title(organ.capitalize(), fontsize=12, fontweight="bold")
        for i, (key, name, better) in enumerate(metrics):
            ax = axes[i, j]
            if key not in curves[organ]:
                ax.axis("off")
                continue
            ks, val, se = curves[organ][key]
            h, = ax.plot(ks, val, "-o", color="black", markersize=3.5, linewidth=2, zorder=3)
            handles.setdefault(f"Panel of k annotators (N = {n_observers})", h)
            if better == "closest to 1":
                ax.axhline(1.0, color="grey", linewidth=0.8, linestyle=":")
            for m in ordered_slots(method_values[organ]):
                v = method_values[organ][m].get(key, np.nan)
                if np.isnan(v):
                    continue
                h = ax.axhline(v, color=METHOD_COLORS.get(m), linewidth=1.6)
                handles.setdefault(SLOT_TITLES.get(m, m), h)
            if j == 0:
                ax.set_ylabel(f"{name} ({arrows.get(better, better)})", fontsize=10)
            ax.set_xlim(ks[0] - 0.3, ks[-1] + 0.3)
            ax.set_xticks(ks)
            ax.tick_params(labelsize=8)
            if i < len(metrics) - 1:
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel("Number of annotators, k", fontsize=9)
            ax.grid(True, alpha=0.3)

    fig.legend(handles.values(), handles.keys(), loc="outside lower center",
               ncol=4, frameon=False, fontsize=8.5)
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    plt.savefig(save_path.replace(".png", ".pdf"), dpi=300, bbox_inches="tight")
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()


# ── metrics against the Dice loss weight ─────────────────────────────────────

# (csv key, panel title, better); "bias" = the uncertainty bias (TUR) of each
# patient, averaged ("bias_pooled", sum upred / sum uobs over patients, is also
# understood by dice_weight_sweep_values).
SWEEP_METRICS = [
    ("dice",        "Dice",                                  "higher"),
    ("soft_dice",   "Soft Dice",                             "higher"),
    ("ace",         "ACE",                                   "lower"),
    ("cosNCC_std",  "CoS",                                   "higher"),
    ("wjac_std",    "$J_w$",                                 "higher"),
    # Bias (formerly TUR) per patient, averaged (as in the LaTeX table), so it has an SE.
    ("bias",        "Bias",                                  "closest to 1"),
]
# Metrics that depend on the std map, so have a sample-std and a Bernoulli value.
_SWEEP_STD_KEYS = {"cosNCC_std", "bias", "bias_pooled", "wjac_std"}


def dice_weight_sweep_values(sweep_root, methods, organs=("prostate", "urethra")):
    """Read <sweep_root>/dice<w>/eval/<method>[_bernoulli]/eval_results.csv of
    every Dice loss weight w that has been evaluated.

    Returns {(method, std_kind, organ, key): (weights, mean, se)}, std_kind
    "sample" or "bernoulli", mean and SE over cases (the pooled ratio: patient-bootstrap SE).
    """
    import glob
    import re
    import pandas as pd

    levels = []
    for d in glob.glob(os.path.join(sweep_root, "dice*")):
        m = re.fullmatch(r"dice([\d.]+)", os.path.basename(d))
        if m and os.path.isdir(os.path.join(d, "eval")):
            levels.append((float(m.group(1)), os.path.join(d, "eval")))
    levels.sort()

    out = {}
    for method in methods:
        for std_kind, suffix in (("sample", ""), ("bernoulli", "_bernoulli")):
            for organ in organs:
                for key, _, _ in SWEEP_METRICS:
                    ws, means, ses = [], [], []
                    for w, eval_dir in levels:
                        path = os.path.join(eval_dir, method + suffix, "eval_results.csv")
                        if not os.path.exists(path):
                            continue
                        df = pd.read_csv(path)
                        if key == "bias_pooled":
                            cols = (f"upred_{organ}", f"uobs_{organ}")
                            if not set(cols) <= set(df.columns):
                                continue
                            ok = df[list(cols)].dropna()
                            if ok.empty or ok[cols[1]].sum() <= 0:
                                continue
                            mean = ok[cols[0]].sum() / ok[cols[1]].sum()
                            # SE of the pooled ratio: patient bootstrap (resample the
                            # patients, recompute the ratio), fixed seed.
                            up, uo = ok[cols[0]].to_numpy(), ok[cols[1]].to_numpy()
                            idx = np.random.default_rng(0).integers(0, len(up), (2000, len(up)))
                            with np.errstate(invalid="ignore", divide="ignore"):
                                se = np.nanstd(up[idx].sum(1) / uo[idx].sum(1), ddof=1) \
                                    if len(up) > 1 else np.nan
                        else:
                            col = f"{key}_{organ}"
                            if col not in df.columns:
                                continue
                            v = pd.to_numeric(df[col], errors="coerce").dropna().to_numpy()
                            if v.size == 0:
                                continue
                            mean = v.mean()
                            se = v.std(ddof=1) / np.sqrt(v.size) if v.size > 1 else np.nan
                        ws.append(w)
                        means.append(mean)
                        ses.append(se)
                    if ws:
                        out[(method, std_kind, organ, key)] = (np.array(ws), np.array(means), np.array(ses))
    return out


def plot_dice_weight_sweep(values, save_path, organs=("prostate", "urethra"), n_cols=3,
                           panel_w=2.45, panel_h=2.05):
    """
    How segmentation, calibration and uncertainty change with the Dice loss
    weight w of the training loss (1 - w) * CE + w * Dice loss: one block per
    organ, the metrics (SWEEP_METRICS) n_cols per row, one colour per method;
    mean over cases with +-SE error bars. Sized for a portrait page (the
    explanation belongs in the figure caption). The std-map metrics use the
    Bernoulli std sqrt(P(1-P)) of the mean map (the _bernoulli variants; MCD:
    its aleatoric part), as the observers' std map.

    values: from dice_weight_sweep_values.
    """
    from matplotlib.lines import Line2D

    methods = ordered_slots({k[0] for k in values})
    organs  = [o for o in organs if any(k[2] == o for k in values)]
    if not organs:
        return
    n_rows = -(-len(SWEEP_METRICS) // n_cols)
    fig = plt.figure(figsize=(panel_w * n_cols, (panel_h * n_rows + 0.45) * len(organs) + 0.5),
                     layout="constrained")
    blocks = fig.subfigures(len(organs), 1, hspace=0.04)
    blocks = np.atleast_1d(blocks)
    all_w = sorted({w for ws, _, _ in values.values() for w in ws})
    for organ, block in zip(organs, blocks):
        block.suptitle(organ.capitalize(), fontsize=12, fontweight="bold")
        axes = block.subplots(n_rows, n_cols, squeeze=False)
        for i, (key, name, better) in enumerate(SWEEP_METRICS):
            ax = axes.flat[i]
            if better == "closest to 1":
                ax.axhline(1.0, color="grey", linewidth=0.8, linestyle=":")
            kind = "bernoulli" if key in _SWEEP_STD_KEYS else "sample"
            for j, m in enumerate(methods):
                if (m, kind, organ, key) not in values:
                    continue
                ws, mean, se = values[(m, kind, organ, key)]
                # Each method nudged sideways so the error bars at one w don't overlap.
                ws = np.asarray(ws, dtype=float) + (j - (len(methods) - 1) / 2) * 0.035
                ax.plot(ws, mean, "-", marker="o", markersize=3, linewidth=1.1,
                        color=METHOD_COLORS.get(m))
                if not np.all(np.isnan(se)):   # +- SE as capped error bars (as the reliability diagrams)
                    ax.errorbar(ws, mean, yerr=se, fmt="none", ecolor=METHOD_COLORS.get(m),
                                elinewidth=0.9, capsize=2, capthick=0.9, alpha=0.85)
            ax.set_xticks(all_w)
            ax.set_xticklabels([f"{w:g}" for w in all_w])
            ax.tick_params(labelsize=8)
            ax.grid(True, alpha=0.3)
            arrow = {"higher": r"$\uparrow$", "lower": r"$\downarrow$"}.get(better, r"$\rightarrow$ 1")
            ax.set_title(f"{name} ({arrow})", fontsize=10)
            if i // n_cols == n_rows - 1:
                ax.set_xlabel("Dice loss weight $w$", fontsize=9)
        for ax in list(axes.flat)[len(SWEEP_METRICS):]:
            ax.set_visible(False)

    handles = [Line2D([], [], color=METHOD_COLORS.get(m), linewidth=2.0, label=SLOT_TITLES.get(m, m))
               for m in methods]
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False,
               fontsize=9)
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    plt.savefig(save_path.replace(".png", ".pdf"), dpi=300, bbox_inches="tight")
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
