"""The combined tables from summary.csv (run summarize.py first): every model in
one row, prostate and urethra metrics side by side.

    all_models_table_dice0.{csv,xlsx}   every method from the joint evaluation of
                                        the set (U-Net family at Dice w 0,
                                        PHiSeg = zdim 6, beta 2)
    all_models_table.{csv,xlsx}         the same, plus the U-Net family at every Dice weight

Run from scripts/:  python results_arrhenius/make_tables.py [--set test|dev|all]
(after summarize.py with the same --set; file names get the set's suffix).
"""
import argparse
import os
import sys

import pandas as pd

R = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(R))
from method_io import EVAL_SETS  # noqa: E402

_p = argparse.ArgumentParser()
_p.add_argument("--set", default="test", choices=list(EVAL_SETS))
SUFFIX = EVAL_SETS[_p.parse_args().set][1]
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


df = pd.read_csv(os.path.join(R, f"summary{SUFFIX}.csv"))
df["Dice w"] = df.group.str.extract(r"Dice w ([\d.]+)")[0]
joint = df[df.group == "All methods"].copy()
joint["Dice w"] = joint.method.map(lambda m: "0" if m in ("baseline", "mcd", "tta", "condunet") else "-")
main = wide(joint)
write(main.drop(columns="Dice w"), f"all_models_table_dice0{SUFFIX}", "All methods")

# The Dice-weight sweep, where it has been evaluated for this set.
swept = df[df.group.str.startswith("U-Net family") & (df["Dice w"] != "0")]
if len(swept):
    order = {name: i for i, name in enumerate(NAMES.values())}
    full = pd.concat([main, wide(swept)]).sort_values(
        ["model", "Dice w"], key=lambda s: s.map(order) if s.name == "model" else s, kind="stable")
    write(full.reset_index(drop=True), f"all_models_table{SUFFIX}", "All models")
print(main.drop(columns="Dice w").to_string(index=False, float_format=lambda v: f"{v:.3f}"))
