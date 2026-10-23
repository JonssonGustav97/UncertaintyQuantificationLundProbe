"""LaTeX results tables from the joint evaluation of a patient set (evaluate_all.py
--set; method_io.EVAL_SETS): per organ and metric, mean +- 1.96 standard error
over the evaluated test patients, the best mean in bold.

    results_table<suffix>.tex        uncertainty: CoS, Bias, J_w, GED, HM-IoU, ECE, ACE
    segmentation_table<suffix>.tex   segmentation: Soft Dice, Dice, sDice

(no suffix for the 30 final test patients, the default; _dev5 for the five
development patients)

GED, HM-IoU, ECE, ACE and the segmentation metrics from <method>/eval_results.csv;
CoS, J_w and Bias from <method>_bernoulli/ (Bernoulli variance maps; MCD:
aleatoric part). Bias here is the mean of the per-patient ratios, so that it has
a standard error (the other tables pool the variances over the patients).
Patients without a value (e.g. HD95 when no voxel reaches 0.5) are left out of
that method's mean.

Run from scripts/:  python results_arrhenius/make_latex_table.py [--set test|dev|all]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(R))
from method_io import EVAL_SETS, eval_dir  # noqa: E402

_p = argparse.ArgumentParser()
_p.add_argument("--set", default="test", choices=list(EVAL_SETS))
SET = _p.parse_args().set
SUFFIX = EVAL_SETS[SET][1]
E = eval_dir(SET)
METHODS = [("baseline", "Baseline"), ("mcd", "MC-Dropout"), ("tta", "TTA"),
           ("condunet", "Cond. Ensemble"), ("probunet", "Prob U-Net"), ("phiseg", "PHiSeg"),
           ("flowssn", "Flow-SSN")]
# (row label, csv key, from the Bernoulli evaluation?, better, scale)
UNCERTAINTY_ROWS = [("CoS", "cosNCC_std", True, "max", 1), ("Bias", "bias", True, "one", 1),
                    ("$J_w$", "wjac_std", True, "max", 1),
                    ("GED", "ged", False, "min", 1), ("HM-IoU", "hm", False, "max", 1),
                    (r"ECE ($\times10^{3}$)", "ece", False, "min", 1e3), ("ACE", "ace", False, "min", 1)]
SEGMENTATION_ROWS = [("Soft Dice", "soft_dice", False, "max", 1), ("Dice", "dice", False, "max", 1),
                     ("sDice", "surface_dice", False, "max", 1)]

data = {m: (pd.read_csv(os.path.join(E, m, "eval_results.csv")).set_index("case"),
            pd.read_csv(os.path.join(E, f"{m}_bernoulli", "eval_results.csv")).set_index("case"))
        for m, _ in METHODS}
n_cases = len(next(iter(data.values()))[0])

# ---------------------------------------------------------------
# Significance (as in the article's statistical analysis): per metric and organ,
# the method with the best mean (the bold value) against each other method with a
# paired Wilcoxon signed-rank test over the patients all compared methods have a
# value for, Holm-corrected within the metric. The best method gets a star when it
# is significantly better than ALL other methods at ALPHA. Bias (target 1) is
# tested on the per-patient distance |log2 Bias|, so that too much and too little
# uncertainty count alike. GED / HM-IoU: among the sample-based methods only.
# ---------------------------------------------------------------
ALPHA = 0.05
stat_rows = []


def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adj, running = np.empty_like(p), 0.0
    for i, k in enumerate(order):
        running = max(running, (len(p) - i) * p[k])
        adj[k] = min(running, 1.0)
    return adj


def per_case(m, key, bern, organ, scale):
    return pd.to_numeric(data[m][1 if bern else 0][f"{key}_{organ}"], errors="coerce") * scale


def significant(label_, key, bern, better, organ, scale, best_j):
    from scipy.stats import wilcoxon
    series = {j: per_case(m, key, bern, organ, scale) for j, (m, _) in enumerate(METHODS)}
    avail = [j for j, s in series.items() if s.notna().any()]
    if len(avail) < 2:
        return False
    frame = pd.DataFrame({j: series[j] for j in avail}).dropna()
    if better == "one":            # distance to the target 1, on a log scale
        frame = np.abs(np.log2(frame))
    others = [j for j in avail if j != best_j]
    raw = []
    for j in others:
        d = frame[best_j] - frame[j]
        raw.append(1.0 if (d == 0).all() else wilcoxon(frame[best_j], frame[j]).pvalue)
    adj = holm(raw)
    for j, p, q in zip(others, raw, adj):
        # better in the direction of the metric (the mean decides the best method, the
        # Wilcoxon test the significance; both directions agree for the starred values)
        stat_rows.append({"organ": organ, "metric": label_, "best": METHODS[best_j][1],
                          "compared_to": METHODS[j][1], "n_patients": len(frame),
                          "median_best": frame[best_j].median(), "median_other": frame[j].median(),
                          "p_raw": p, "p_holm": q, "significant": q < ALPHA})
    return bool(len(others)) and bool((adj < ALPHA).all())


def table(rows, caption, label):
    lines = [r"\begin{table*}[t]", r"\centering", r"\setlength{\tabcolsep}{4pt}",
             r"\renewcommand{\arraystretch}{1.15}",
             r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l" + "c" * len(METHODS) + "@{}}",
             r"    \toprule"]
    for i, organ in enumerate(("prostate", "urethra")):
        if i:
            lines.append(r"    \midrule")
        lines.append("    " + " & ".join([rf"\textbf{{{organ.capitalize()}}}"]
                                          + [rf"\textbf{{{name}}}" for _, name in METHODS]) + r" \\")
        lines.append(r"    \midrule")
        for label_, key, bern, better, scale in rows:
            stats = []
            for m, _ in METHODS:
                v = pd.to_numeric(data[m][1 if bern else 0][f"{key}_{organ}"], errors="coerce")
                v = v[np.isfinite(v)].to_numpy() * scale
                stats.append((v.mean(), 1.96 * v.std(ddof=1) / np.sqrt(len(v))) if len(v)
                             else (np.nan, np.nan))
            means = np.array([s[0] for s in stats])
            best = {"min": np.nanargmin(means), "max": np.nanargmax(means),
                    "one": np.nanargmin(np.abs(means - 1))}[better]
            star = "^{*}" if significant(label_, key, bern, better, organ, scale, best) else ""
            # Methods without the metric (GED / HM-IoU: only the sample-based ones): a dash.
            cells = [("--" if np.isnan(mu) else
                      rf"$\mathbf{{{mu:.3f}}}{star}\pm{{{se:.3f}}}$" if j == best
                      else rf"${mu:.3f}\pm{{{se:.3f}}}$")
                     for j, (mu, se) in enumerate(stats)]
            lines.append(f"    {label_} & " + " & ".join(cells) + r" \\[0.5ex]")
    lines += [r"    \bottomrule", r"\end{tabular*}", caption, rf"\label{{{label}}}", r"\end{table*}"]
    return "\n".join(lines) + "\n"


SIG_NOTE = (r" Bold: the best mean value; $^{*}$: significantly better than every other method (paired "
            r"Wilcoxon signed-rank test, Holm-corrected, $\alpha = 0.05$")
outputs = {
    f"results_table{SUFFIX}.tex": table(
        UNCERTAINTY_ROWS,
        r"\caption{Metrics of the uncertainty estimation methods for the prostate and the urethra, "
        rf"mean $\pm$ 1.96 standard error over {n_cases} test patients. GED: generalised energy "
        r"distance in its squared form $D^2_{\mathrm{GED}}$ (lower is better); HM-IoU: Hungarian-matched IoU (higher is better), both on 9 "
        r"samples and only for the sample-based methods; CoS: cosine "
        r"similarity and $J_w$: weighted Jaccard of the predicted and the annotators' variance maps "
        r"over the whole volume; Bias: total predicted over total annotator variance "
        r"(mean of the per-patient ratios; 1 is best); ECE / ACE: expected / average calibration "
        r"error against the annotators' mean, ECE multiplied by $10^{3}$." + SIG_NOTE + r"; for Bias on $|\log_2 \mathrm{Bias}|$).}",
        "results"),
    f"segmentation_table{SUFFIX}.tex": table(
        SEGMENTATION_ROWS,
        r"\caption{Segmentation performance for the prostate and the urethra, mean $\pm$ 1.96 standard "
        rf"error over {n_cases} test patients. Soft Dice: "
        r"$2\sum\min(p, t) / (\sum p + \sum t)$ of the mean probability map $p$ against the "
        r"annotators' mean $t$; Dice and sDice (surface Dice, tolerance 1 mm for the prostate and "
        r"3 mm for the urethra) of the mean prediction thresholded at 0.5 against the annotators' "
        r"mean thresholded at 0.5." + SIG_NOTE + r").}",
        "tab:segmentation"),
}
for name, tex in outputs.items():
    with open(os.path.join(R, name), "w", encoding="utf-8") as f:
        f.write(tex)
# Every comparison behind the stars (best method vs each other, per metric and organ).
stats_df = pd.DataFrame(stat_rows)
stats_df.to_csv(os.path.join(R, f"significance_tests{SUFFIX}.csv"), index=False)
for (organ, metric), g in stats_df.groupby(["organ", "metric"], sort=False):
    ns = g.loc[~g.significant, "compared_to"].tolist()
    print(f"{organ:9s} {metric:22s} best {g.best.iloc[0]:15s}"
          + ("  * better than all" if not ns else f"  not significantly better than: {', '.join(ns)}"))
print(outputs[f"results_table{SUFFIX}.tex"])
