"""
Interactive viewer for the test-set predictions in predictionsV2/, adapted from
the viewer in DrDryg/lundprobe-uncertainty (src/lpu/viewer/viewer.py).

Per axial slice: MR image, observer probability (fraction of observers), the
method's mean probability, the observers' uncertainty and the method's, both as
a std, plus the patient's metrics from results_arrhenius/eval_all_methods/ (run evaluate_all.py first).

    python view_predictions.py --method phiseg --organ prostate
    python view_predictions.py --method mcd --organ urethra --case 17 --full

Predicted-uncertainty panel (key u), with p the mean of the samples p_t:
    total     sqrt(p(1-p))                    = the Bernoulli std
    within    sqrt(mean_t p_t(1-p_t))         uncertainty inside each sample
    between   sqrt(p(1-p) - within^2)         = the std across samples (sample std)
The observer panel is sqrt(q(1-q)) of the observer fraction q (= their std).

Keys: left/right or up/down = slice, PgUp/PgDn = patient, m = next method,
o = next organ, u = cycle the predicted-uncertainty panel, s = save the view.
By default the display is cut to a box around the organ and to its slices:
where any observer drew it or the method gives it >= 0.5, plus a margin
(--crop_mm, --full shows everything).
The prostate is the whole prostate (urethra included), as in the evaluation;
observer masks are voxel fractions, so q is the mean fraction.
"""
import argparse
import csv
import os
import sys

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPTS_DIR)

import matplotlib
matplotlib.use("TkAgg")  # interactive window
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.widgets import Slider  # noqa: E402

import dataloader_crop  # noqa: E402
from method_io import METHODS, ORGANS, case_patient_id, load_method_case  # noqa: E402

PROB_CMAP = "magma"
UNC_CMAP = "viridis"
U_MAX = 0.5                      # largest std of a binary label, at p = 0.5
INK, MUTED = "#1a1a19", "#5c5b55"
SLICE_MARGIN = 3
U_MODES = [("total", "predicted uncertainty, total  sqrt(p(1-p))"),
           ("within", "predicted uncertainty, within samples"),
           ("between", "predicted uncertainty, between samples (sample std)")]
TITLES = {"baseline": "Baseline U-Net", "mcd": "MCD", "ensemble": "Deep Ensembles", "tta": "TTA",
          "condunet": "Cond. Ensemble", "probunet": "ProbUNet", "phiseg": "PHiSeg"}


def show_slice(vol, z):
    """Same orientation as the evaluation plots (plot_utils._apply)."""
    return np.rot90(vol[:, :, z], k=1)


def read_metrics(eval_root):
    """{(method, std kind): {case_name: row}} from eval_resultsV2/<method>[_bernoulli]/."""
    out = {}
    for m in METHODS:
        for kind, folder in (("sample", m), ("bernoulli", f"{m}_bernoulli")):
            path = os.path.join(eval_root, folder, "eval_results.csv")
            if os.path.exists(path):
                with open(path, newline="") as f:
                    out[(m, kind)] = {r["case"]: r for r in csv.DictReader(f)}
    return out


class Data:
    """Loads one patient at a time (volumes are large); keeps the last few."""

    def __init__(self, root_dir):
        self.dataset = dataloader_crop.get_dataloaders(
            root_dir=root_dir, batch_size=1, num_workers=0, dataset_type="extendedPart").dataset
        self.pids = [case_patient_id(s) for s in self.dataset.data]
        self._gt, self._pred = {}, {}

    def gt(self, i):
        if i not in self._gt:
            it = self.dataset[i]
            masks = {o: np.asarray(it[o])[:, 0].astype(np.float32) for o in ORGANS}
            image = np.asarray(it["image"])[0].astype(np.float32)
            self._gt = {i: (image, masks)}
        return self._gt[i]

    def has_pred(self, method, i):
        return os.path.exists(os.path.join(METHODS[method]["pred_dir"], f"case_{i}_b0.npz"))

    def pred(self, method, i):
        key = (method, i)
        if key not in self._pred:
            case = load_method_case(METHODS[method], f"case_{i}_b0", self.pids[i])
            self._pred = {key: case}
        return self._pred[key]


class Viewer:
    def __init__(self, data, metrics, methods, organs, method, organ, case, full, crop_mm, cases):
        self.data, self.metrics = data, metrics
        self.methods, self.organs = methods, organs
        self.cases = cases                       # test case indices that have predictions
        self.mi, self.oi = methods.index(method), organs.index(organ)
        self.ki = cases.index(case) if case in cases else 0
        self.pi, self.si, self.ui = cases[self.ki], 0, 0
        self.full, self.crop_mm = full, crop_mm

        self.fig, self.axes = plt.subplots(2, 3, figsize=(12.5, 8.0))
        self.fig.subplots_adjust(left=0.04, right=0.97, top=0.90, bottom=0.14, wspace=0.12, hspace=0.18)
        specs = [((0, 0), "MR image", None, None, "gray"),
                 ((0, 1), "observers: fraction q", 0.0, 1.0, PROB_CMAP),
                 ((0, 2), "predicted p (mean of samples)", 0.0, 1.0, PROB_CMAP),
                 ((1, 0), None, None, None, None),
                 ((1, 1), "observer uncertainty  sqrt(q(1-q))", 0.0, U_MAX, UNC_CMAP),
                 ((1, 2), U_MODES[0][1], 0.0, U_MAX, UNC_CMAP)]
        self.images = {}
        for (r, c), label, vmin, vmax, cmap in specs:
            ax = self.axes[r, c]
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if label is None:
                ax.axis("off")
                self.text = ax.text(0.0, 0.97, "", transform=ax.transAxes, va="top", ha="left",
                                    fontsize=9, family="monospace", color=INK)
                continue
            im = ax.imshow(np.zeros((8, 8)), cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
            ax.set_title(label, fontsize=10, color=MUTED)
            self.images[(r, c)] = im
            if vmax is not None:
                cb = self.fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
                cb.ax.tick_params(labelsize=7, colors=MUTED)
                cb.outline.set_visible(False)

        ax_pat = self.fig.add_axes([0.10, 0.06, 0.80, 0.025])
        ax_sli = self.fig.add_axes([0.10, 0.02, 0.80, 0.025])
        self.s_patient = Slider(ax_pat, "patient", 0, max(len(cases) - 1, 1), valinit=self.ki, valstep=1)
        self.s_slice = Slider(ax_sli, "slice", 0, 1, valinit=0, valstep=1)
        self.s_patient.on_changed(self.on_patient)
        self.s_slice.on_changed(self.on_slice)
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.load()

    # -- data for the current patient / method / organ ------------------------
    def load(self):
        method, organ = self.methods[self.mi], self.organs[self.oi]
        self.fig.canvas.manager.set_window_title(f"{TITLES.get(method, method)} - {organ}")
        image, masks = self.data.gt(self.pi)
        samples = self.data.pred(method, self.pi)[organ]                 # (S, H, W, D)
        obs = masks[organ]
        q = obs.mean(0)
        p = samples.mean(0)
        within = (samples * (1 - samples)).mean(0)
        self.vols = {"image": image, "q": q, "p": p,
                     "u_obs": np.sqrt(q * (1 - q)),
                     "total": np.sqrt(np.clip(p * (1 - p), 0, None)),
                     "within": np.sqrt(np.clip(within, 0, None)),
                     "between": np.sqrt(np.clip(p * (1 - p) - within, 0, None))}
        D = image.shape[-1]
        if self.full:
            self.zs = np.arange(D)
            self.box = (slice(None), slice(None))
        else:
            # Where any observer drew the organ or the method gives it >= 0.5;
            # a low threshold would follow the probability tail of some methods.
            fg = (q > 0) | (p >= 0.5)
            zs = np.where(fg.any(axis=(0, 1)))[0]
            z0, z1 = (max(zs.min() - SLICE_MARGIN, 0), min(zs.max() + SLICE_MARGIN + 1, D)) if zs.size else (0, D)
            self.zs = np.arange(z0, z1)
            rows, cols = np.where(fg.any(axis=2))
            if rows.size:
                # Square box around the organ plus the margin (1 mm voxels in-plane).
                side = max(rows.max() - rows.min(), cols.max() - cols.min()) + 2 * self.crop_mm
                side = int(min(max(side, 48), min(image.shape[:2])))
                h = side // 2
                r = int(min(max((rows.min() + rows.max()) // 2, h), image.shape[0] - h))
                c = int(min(max((cols.min() + cols.max()) // 2, h), image.shape[1] - h))
                self.box = (slice(r - h, r + h), slice(c - h, c + h))
            else:
                self.box = (slice(None), slice(None))
        vals = image[self.box][image[self.box] > 0]
        self.window = tuple(np.percentile(vals, [1, 99])) if vals.size else (image.min(), image.max())
        n = len(self.zs)
        self.s_slice.valmax = n - 1
        self.s_slice.ax.set_xlim(0, max(n - 1, 1))
        self.si = min(self.si, n - 1)
        self.s_slice.set_val(self.si)
        self.draw()

    # -- events ------------------------------------------------------------
    def on_patient(self, val):
        k = min(int(val), len(self.cases) - 1)
        if k != self.ki:
            self.ki, self.pi = k, self.cases[k]
            self.load()

    def on_slice(self, val):
        self.si = int(val)
        self.draw()

    def on_key(self, event):
        n = len(self.zs)
        if event.key in ("right", "up"):
            self.s_slice.set_val(min(self.si + 1, n - 1))
        elif event.key in ("left", "down"):
            self.s_slice.set_val(max(self.si - 1, 0))
        elif event.key == "pagedown":
            self.s_patient.set_val(min(self.ki + 1, len(self.cases) - 1))
        elif event.key == "pageup":
            self.s_patient.set_val(max(self.ki - 1, 0))
        elif event.key == "m":
            self.mi = (self.mi + 1) % len(self.methods)
            self.load()
        elif event.key == "o":
            self.oi = (self.oi + 1) % len(self.organs)
            self.load()
        elif event.key == "u":
            self.ui = (self.ui + 1) % len(U_MODES)
            self.draw()
        elif event.key == "s":
            out = (f"view_{self.methods[self.mi]}_{self.organs[self.oi]}_case{self.pi}"
                   f"_z{self.zs[self.si]}.png")
            self.fig.savefig(out, dpi=150, bbox_inches="tight")
            print(f"saved {out}")

    # -- drawing -------------------------------------------------------------
    def crop(self, vol, z):
        return show_slice(vol[self.box[0], self.box[1], :], z)

    def draw(self):
        z = int(self.zs[min(self.si, len(self.zs) - 1)])
        v = self.vols
        self.images[(0, 0)].set_data(self.crop(v["image"], z))
        self.images[(0, 0)].set_clim(*self.window)
        self.images[(0, 1)].set_data(self.crop(v["q"], z))
        self.images[(0, 2)].set_data(self.crop(v["p"], z))
        self.images[(1, 1)].set_data(self.crop(v["u_obs"], z))
        mode, label = U_MODES[self.ui]
        self.images[(1, 2)].set_data(self.crop(v[mode], z))
        self.axes[1, 2].set_title(label, fontsize=10, color=MUTED)
        for im in self.images.values():
            im.set_extent((0, im.get_array().shape[1], im.get_array().shape[0], 0))
        for ax in self.axes.ravel():
            if ax.images:
                ax.set_xlim(0, ax.images[0].get_array().shape[1])
                ax.set_ylim(ax.images[0].get_array().shape[0], 0)

        method, organ = self.methods[self.mi], self.organs[self.oi]
        case_name = f"case_{self.pi}_b0"
        lines = [f"patient {self.ki + 1}/{len(self.cases)}  ({case_name})",
                 f"{self.data.pids[self.pi][:30]}",
                 f"method  {TITLES.get(method, method)}   organ {organ}",
                 f"slice   z = {z}  ({self.si + 1}/{len(self.zs)} shown)", ""]
        sample = self.metrics.get((method, "sample"), {}).get(case_name)
        bern = self.metrics.get((method, "bernoulli"), {}).get(case_name)
        if sample is None:
            lines.append("(no metrics: run evaluate_all.py)")
        else:
            f = lambda r, k: float(r[f"{k}_{organ}"]) if r and r.get(f"{k}_{organ}") not in (None, "") else float("nan")
            lines += ["patient metrics",
                      f"  Dice           {f(sample, 'dice'):.4f}",
                      f"  soft Dice      {f(sample, 'soft_dice'):.4f}",
                      f"  GED            {f(sample, 'ged'):.4f}",
                      f"  HM-IoU         {f(sample, 'hm'):.4f}",
                      f"  ACE            {f(sample, 'ace'):.4f}",
                      "",
                      "  std maps        sample  Bernoulli",
                      f"  cosine         {f(sample, 'cosNCC_std'):7.4f}  {f(bern, 'cosNCC_std'):7.4f}",
                      f"  wJaccard       {f(sample, 'wjac_std'):7.4f}  {f(bern, 'wjac_std'):7.4f}",
                      f"  bias (var)     {f(sample, 'bias'):7.3f}  {f(bern, 'bias'):7.3f}"]
        sl = (slice(None), slice(None), z)
        lines += ["", "this slice (sum of std)",
                  f"  predicted ({mode:<7}) {v[mode][sl].sum():8.1f}",
                  f"  observers         {v['u_obs'][sl].sum():8.1f}",
                  "", "keys: arrows slice, PgUp/PgDn patient,",
                  "      m method, o organ, u uncertainty, s save"]
        self.text.set_text("\n".join(lines))
        self.fig.suptitle(f"{TITLES.get(method, method)} - {organ} - {self.data.pids[self.pi]}   z = {z}",
                          fontsize=12, color=INK, x=0.04, ha="left")
        self.fig.canvas.draw_idle()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--method", default="phiseg", choices=list(METHODS))
    parser.add_argument("--organ", default="prostate", choices=ORGANS)
    parser.add_argument("--case", type=int, default=0, help="Test case index to start at.")
    parser.add_argument("--full", action="store_true", help="Show the whole volume instead of a crop.")
    parser.add_argument("--crop_mm", type=int, default=15,
                        help="Margin in mm around the organ in the displayed box (min. 48 mm box).")
    parser.add_argument("--eval_root",
                        default=os.path.join(SCRIPTS_DIR, "results_arrhenius", "eval_all_methods"),
                        help="Where the per-patient metrics are (default: evaluate_all.py's default output).")
    parser.add_argument("--root_dir",
                        default=os.environ.get("LUNDPROBE_ROOT", r"F:\dataset\LundProbe\lund-probe"))
    args = parser.parse_args()

    data = Data(args.root_dir)
    metrics = read_metrics(args.eval_root)
    # Only the methods and patients that have predictions in predictionsV2/.
    methods = [m for m in METHODS if any(data.has_pred(m, i) for i in range(len(data.pids)))]
    cases = [i for i in range(len(data.pids)) if any(data.has_pred(m, i) for m in methods)]
    if not cases:
        sys.exit("No predictions found (method_io.DEFAULT_PRED_DIRS, or $PREDICTIONS_ROOT; run predict_v2.py first).")
    method = args.method if args.method in methods else methods[0]
    print(f"{len(cases)} patients with predictions (test cases {cases}); methods {methods}")
    viewer = Viewer(data, metrics, methods, list(ORGANS), method, args.organ,
                    args.case, args.full, args.crop_mm, cases)  # noqa: F841
    plt.show(block=True)
