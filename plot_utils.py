"""Plotting helpers for evaluate_all.py: per-case segmentation and entropy plots,
the combined mean/std grid, the reliability grid, the annotator-equivalence curves
and the Dice-weight sweep."""
import glob
import json
import os
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CROP_PAD  = 15
CROP_SIZE = 48

# (z_start, z_end, r0, r1, c0, c1): the default slices and in-plane window per organ.
ORGAN_FIXED_WINDOW = {
    "prostate": (31, 32,  100, 157, 108, 165),
    "urethra":  (18, 39,   88, 168,  97, 177),
}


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
    ORGAN_FIXED_WINDOW (one for the prostate, a slab for the urethra), centred on
    where the organ is in ref_vols: the slice with the most foreground for a
    single slice, the foreground's centre of mass for a slab. Returns the fixed
    range if ref_vols hold no foreground."""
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


# Canonical organ order for every figure — rows, columns and legend entries
# all follow this so the reader sees the same sequence in each plot.
ORGAN_PLOT_ORDER = ("prostate", "urethra")


def _ordered_organs(organs):
    """Canonical order first, then anything else, preserving the caller's order."""
    known = [o for o in ORGAN_PLOT_ORDER if o in organs]
    extra = [o for o in organs if o not in ORGAN_PLOT_ORDER]
    return known + extra


# Display titles of the methods in every figure; "gt" is the human annotators.
SLOT_TITLES = {
    "gt":        "Human",
    "baseline":  "Baseline U-Net",
    "condunet":  "Cond. Ensemble",
    "mcd":       "MCD",
    "tta":       "TTA",
    "probunet":  "ProbUNet",
    "phiseg":    "PHiSeg",
    "flowssn":   "Flow-SSN",
}

# Order of the methods in every figure. A figure only gets panels for the methods
# it is given data for.
METHOD_SLOT_ORDER = ("baseline", "mcd", "tta", "condunet", "probunet", "phiseg", "flowssn")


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


def replot_reliability_grid(eval_dir, **kwargs):
    """Redraw <eval_dir>/global_reliability_grid.{png,pdf} from the bins that
    evaluate_all.py saved in <eval_dir>/reliability_bins.json."""
    with open(os.path.join(eval_dir, "reliability_bins.json")) as f:
        d = json.load(f)
    stats = {m: {o: tuple(np.array(a, dtype=float) for a in v) for o, v in od.items()}
             for m, od in d["stats"].items()}
    plot_global_reliability_grid(stats, os.path.join(eval_dir, "global_reliability_grid.png"),
                                 method_ace=d["ace"], **kwargs)


def plot_global_reliability_grid(method_stats, save_path,
                                 axis_fontsize=18, tick_fontsize=15,
                                 legend_fontsize=22, title_fontsize=22,
                                 markersize=10, panel_in=5.5, n_cols=2, method_ace=None,
                                 legend_in_free_slot=True):
    """
    Combined reliability-diagram figure, one panel per method in
    METHOD_SLOT_ORDER, n_cols per row, filled from the left; with seven methods
    and n_cols = 2 a 4 x 2 grid (rows x columns) whose free eighth slot holds
    the legend:

        Baseline         MCD
        TTA              Cond. Ensemble
        ProbUNet         PHiSeg
        Flow-SSN         [legend]

    Without a free slot (or legend_in_free_slot=False) a shorter last row is
    centred and the shared legend sits in a single row above all panels.
    Y-axis label and tick labels only on the first panel of each row; X-axis
    label and tick labels only on the bottom row.

    panel_in : panel size in inches.

    method_stats : dict  method_name -> stats_dict (organ -> (xs, ys) or
                   (xs, ys, yerr_lo, yerr_hi) to draw error bars).
                   Only methods in this dict get a panel.
    method_ace   : dict  method_name -> {organ: ACE}, written in each panel.
    """
    markers = {"prostate": "o", "urethra": "s"}
    methods = ordered_slots(method_stats)
    n_cols  = min(n_cols, max(len(methods), 1))
    n_rows  = max(1, -(-len(methods) // n_cols))
    last_in_row = len(methods) - (n_rows - 1) * n_cols
    in_slot   = legend_in_free_slot and last_in_row < n_cols
    legend_in = 0.0 if in_slot else 2.2 * legend_fontsize / 72.0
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
        # left-aligned when the legend fills the free slot, else a short row centred
        start      = 2 * pos if in_slot else (n_cols - in_row) + 2 * pos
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
        ax.grid(True, color="0.88")   # solid light grey: EPS has no transparency
        ax.tick_params(axis="both", labelsize=tick_fontsize)

        if pos == 0:
            ax.set_ylabel("Observed Frequency", fontsize=axis_fontsize)
        else:
            ax.tick_params(axis="y", labelleft=False)
        # x labels on every panel with no panel below it (a shorter last row
        # leaves panels of the row above uncovered).
        last_start  = 0 if in_slot else n_cols - last_in_row
        covered     = row == n_rows - 2 and start < last_start + 2 * last_in_row \
            and start + 2 > last_start
        if row == n_rows - 1 or (row == n_rows - 2 and not covered):
            ax.set_xlabel("Mean Predicted Probability", fontsize=axis_fontsize)
        else:
            ax.tick_params(axis="x", labelbottom=False)
        ax.set_title(panel_title, fontsize=title_fontsize, fontweight="bold")

    if in_slot and legend_handles:
        # the legend in the first free slot of the last row, stacked vertically
        s = 2 * last_in_row
        lax = fig.add_subplot(gs[n_rows - 1, s:s + 2])
        lax.axis("off")
        lax.legend(legend_handles, legend_labels, loc="center", fontsize=legend_fontsize,
                   frameon=False, markerscale=1.4, handlelength=3.0, labelspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 1 - legend_in / fig_h), w_pad=0.8, h_pad=0.8)
    if legend_handles and not in_slot:
        fig.legend(legend_handles, legend_labels, loc="upper center",
                   bbox_to_anchor=(0.5, 1.0), ncol=len(legend_labels),
                   fontsize=legend_fontsize, frameon=False,
                   markerscale=1.4, handlelength=3.0, columnspacing=1.5)

    plt.savefig(save_path.replace('.png', '.pdf'), dpi=300)
    plt.savefig(save_path.replace('.png', '.eps'), dpi=300)
    plt.savefig(save_path, dpi=150)
    plt.close()


# Method panels per row of the combined mean/std grid.
MEAN_STD_GRID_COLS = 3


def plot_mean_std_grid_all_methods(panel_organ_data, case_name, save_dir,
                                   organs=ORGAN_PLOT_ORDER, title_fontsize=22,
                                   label_fontsize=18, layout=None,
                                   per_case_window=True):
    """
    One combined figure: a dedicated GT panel plus every method's mean/std
    panel, arranged via `layout` (default: Human first, then the given methods
    in METHOD_SLOT_ORDER, MEAN_STD_GRID_COLS per row), e.g.

        Human      Baseline   MCD
        TTA        ...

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

# One tab10 colour per method, the same in every figure.
_TAB10 = plt.get_cmap("tab10").colors
METHOD_COLORS = {"baseline": _TAB10[0], "mcd": _TAB10[1], "tta": _TAB10[3], "condunet": _TAB10[4],
                 "probunet": _TAB10[5], "phiseg": _TAB10[6], "flowssn": _TAB10[7]}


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
    independent N-annotator reference panel (evaluate_all.annotator_case_curve);
    its patient-bootstrap SE is in annotator_curve.csv. Each method is a horizontal line at its value: where it crosses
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
            ax.grid(True, color="0.88")

    fig.legend(handles.values(), handles.keys(), loc="outside lower center",
               ncol=4, frameon=False, fontsize=8.5)
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    plt.savefig(save_path.replace(".png", ".pdf"), dpi=300, bbox_inches="tight")
    plt.savefig(save_path.replace(".png", ".eps"), dpi=300, bbox_inches="tight")
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()


# ── metrics against the Dice loss weight ─────────────────────────────────────

# (csv key, panel title, better); bias is the mean over patients, as in the tables.
SWEEP_METRICS = [
    ("dice",        "Dice",                                  "higher"),
    ("soft_dice",   "Soft Dice",                             "higher"),
    ("ace",         "ACE",                                   "lower"),
    ("cosNCC_std",  "CoS",                                   "higher"),
    ("wjac_std",    "$J_w$",                                 "higher"),
    ("bias",        "Bias",                                  "closest to 1"),
]
# Metrics that depend on the std map, so have a sample-std and a Bernoulli value.
_SWEEP_STD_KEYS = {"cosNCC_std", "bias", "wjac_std"}


def dice_weight_sweep_values(sweep_root, methods, organs=("prostate", "urethra"), eval_name="eval"):
    """Read <sweep_root>/dice<w>/<eval_name>/<method>[_bernoulli]/eval_results.csv of
    every Dice loss weight w that has been evaluated (eval_name: one folder per
    patient set, method_io.sweep_eval_name).

    Returns {(method, std_kind, organ, key): (weights, mean, se)}, std_kind
    "sample" or "bernoulli", mean and SE over cases.
    """
    levels = []
    for d in glob.glob(os.path.join(sweep_root, "dice*")):
        m = re.fullmatch(r"dice([\d.]+)", os.path.basename(d))
        if m and os.path.isdir(os.path.join(d, eval_name)):
            levels.append((float(m.group(1)), os.path.join(d, eval_name)))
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
    mean over cases with +-SE error bars. Sized for a portrait page. The
    variance-map metrics use the article's variance maps (the _bernoulli variants).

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
                if not np.all(np.isnan(se)):
                    ax.errorbar(ws, mean, yerr=se, fmt="none", ecolor=METHOD_COLORS.get(m),
                                elinewidth=0.9, capsize=2, capthick=0.9, alpha=0.85)
            ax.set_xticks(all_w)
            ax.set_xticklabels([f"{w:g}" for w in all_w])
            ax.tick_params(labelsize=8)
            ax.grid(True, color="0.88")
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
    plt.savefig(save_path.replace(".png", ".eps"), dpi=300, bbox_inches="tight")
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
