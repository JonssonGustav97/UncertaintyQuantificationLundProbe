"""LaTeX results tables from the joint evaluation (eval_all_methods/): per organ
and metric, mean +- 1.96 standard error over the evaluated test patients, the
best mean in bold.

    results_table.tex        uncertainty: GED, HM-IoU, CoS, Bias, J_w, ECE, ACE
    segmentation_table.tex   segmentation: Dice, HD95, sDice, soft Dice

GED, HM-IoU, ECE, ACE and the segmentation metrics from <method>/eval_results.csv;
CoS, J_w and Bias from <method>_bernoulli/ (Bernoulli variance maps; MCD:
aleatoric part). Bias here is the mean of the per-patient ratios, so that it has
a standard error (the other tables pool the variances over the patients).
Patients without a value (e.g. HD95 when no voxel reaches 0.5) are left out of
that method's mean.

Run from scripts/:  python results_arrhenius/make_latex_table.py
"""
import os

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.abspath(__file__))
E = os.path.join(R, "eval_all_methods")
METHODS = [("baseline", "Baseline"), ("mcd", "MC-Dropout"), ("tta", "TTA"),
           ("condunet", "Cond. Ensemble"), ("probunet", "Prob U-Net"), ("phiseg", "PHiSeg"),
           ("flowssn", "FlowSSN")]
# (row label, csv key, from the Bernoulli evaluation?, better, scale)
UNCERTAINTY_ROWS = [("GED", "ged", False, "min", 1), ("HM-IoU", "hm", False, "max", 1),
                    ("CoS", "cosNCC_std", True, "max", 1), ("Bias", "bias", True, "one", 1),
                    ("$J_w$", "wjac_std", True, "max", 1),
                    (r"ECE ($\cdot10^{-3}$)", "ece", False, "min", 1e3), ("ACE", "ace", False, "min", 1)]
SEGMENTATION_ROWS = [("Dice", "dice", False, "max", 1), ("HD95", "hd", False, "min", 1),
                     ("sDice", "surface_dice", False, "max", 1), ("Soft Dice", "soft_dice", False, "max", 1)]

data = {m: (pd.read_csv(os.path.join(E, m, "eval_results.csv")),
            pd.read_csv(os.path.join(E, f"{m}_bernoulli", "eval_results.csv"))) for m, _ in METHODS}
n_cases = len(next(iter(data.values()))[0])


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
            # Methods without the metric (GED / HM-IoU: only the sample-based ones): a dash.
            cells = [("--" if np.isnan(mu) else
                      rf"$\mathbf{{{mu:.3f}}}\pm{{{se:.3f}}}$" if j == best else rf"${mu:.3f}\pm{{{se:.3f}}}$")
                     for j, (mu, se) in enumerate(stats)]
            lines.append(f"    {label_} & " + " & ".join(cells) + r" \\[0.5ex]")
    lines += [r"    \bottomrule", r"\end{tabular*}", caption, rf"\label{{{label}}}", r"\end{table*}"]
    return "\n".join(lines) + "\n"


outputs = {
    "results_table.tex": table(
        UNCERTAINTY_ROWS,
        r"\caption{Metrics of the uncertainty estimation methods for the prostate and the urethra, "
        rf"mean $\pm$ 1.96 standard error over {n_cases} test patients. GED: generalised energy "
        r"distance (lower is better); HM-IoU: Hungarian-matched IoU (higher is better), both on 9 "
        r"samples and only for the sample-based methods; CoS: cosine "
        r"similarity and $J_w$: weighted Jaccard of the predicted and the annotators' variance maps "
        r"over the whole volume; Bias: total predicted over total annotator variance "
        r"(mean of the per-patient ratios; 1 is best); ECE / ACE: expected / adaptive calibration "
        r"error against the annotators' mean. Bold: the best mean value.}",
        "results"),
    "segmentation_table.tex": table(
        SEGMENTATION_ROWS,
        r"\caption{Segmentation performance for the prostate and the urethra, mean $\pm$ 1.96 standard "
        rf"error over {n_cases} test patients. Dice, HD95 (95th percentile Hausdorff distance, mm) and "
        r"sDice (surface Dice, tolerance 1 mm for the prostate and 3 mm for the urethra) of the mean "
        r"prediction thresholded at 0.5 against the annotators' mean thresholded at 0.5; Soft Dice: "
        r"$2\sum\min(p, t) / (\sum p + \sum t)$ of the mean probability map $p$ against the "
        r"annotators' mean $t$. Bold: the best mean value.}",
        "segmentation"),
}
for name, tex in outputs.items():
    with open(os.path.join(R, name), "w", encoding="utf-8") as f:
        f.write(tex)
print(outputs["segmentation_table.tex"])
