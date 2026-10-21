"""The combined tables from summary.csv (run summarize.py first): every model in
one row, prostate and urethra metrics side by side.

    all_models_table_dice0.{csv,xlsx}   every method from the joint evaluation
                                        (eval_all_methods/: U-Net family at Dice w 0,
                                        PHiSeg = zdim 6, beta 2)
    all_models_table.{csv,xlsx}         the same, plus the U-Net family at every Dice weight

Run from scripts/:  python results_arrhenius/make_tables.py
"""
import os

import pandas as pd

R = os.path.dirname(os.path.abspath(__file__))
NAMES = {"baseline": "Baseline U-Net", "mcd": "MCD", "tta": "TTA", "condunet": "Cond. Ensemble",
         "probunet": "ProbUNet", "phiseg": "PHiSeg", "flowssn": "Flow-SSN"}
METRICS = ["Dice", "Surface Dice", "HD95", "Soft Dice", "ECE", "ACE", "cosine", "wJ", "bias", "GED",
           "HM-IoU"]


def wide(df):
    """One row per (method, Dice w): the organs' metrics side by side."""
    rows = []
    for (method, w), g in df.groupby(["method", "Dice w"], sort=False):
        row = {"model": NAMES[method], "Dice w": w}
        for organ in ("prostate", "urethra"):
            r = g[g.organ == organ].iloc[0]
            row.update({f"{organ} {m}": r[m] for m in METRICS})
        rows.append(row)
    return pd.DataFrame(rows)


def write(t, name, sheet):
    # ECE is weighted by voxel counts, so the certain background makes it ~1e-4:
    # more decimals there, 3 elsewhere.
    t = t.copy()
    for c in t.columns:
        if t[c].dtype.kind == "f":
            t[c] = t[c].round(6 if c.endswith(" ECE") else 3)
    t.to_csv(os.path.join(R, f"{name}.csv"), index=False)
    with pd.ExcelWriter(os.path.join(R, f"{name}.xlsx")) as xw:
        t.to_excel(xw, index=False, sheet_name=sheet)


df = pd.read_csv(os.path.join(R, "summary.csv"))
df["Dice w"] = df.group.str.extract(r"Dice w ([\d.]+)")[0]
joint = df[df.group == "All methods"].copy()
joint["Dice w"] = joint.method.map(lambda m: "0" if m in ("baseline", "mcd", "tta", "condunet") else "-")
main = wide(joint)
write(main.drop(columns="Dice w"), "all_models_table_dice0", "All methods")

order = {name: i for i, name in enumerate(NAMES.values())}
sweep = wide(df[df.group.str.startswith("U-Net family") & (df["Dice w"] != "0")])
full = pd.concat([main, sweep]).sort_values(
    ["model", "Dice w"], key=lambda s: s.map(order) if s.name == "model" else s, kind="stable")
write(full.reset_index(drop=True), "all_models_table", "All models")
print(main.drop(columns="Dice w").to_string(index=False, float_format=lambda v: f"{v:.3f}"))
