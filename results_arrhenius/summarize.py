"""Tables of the results in results_arrhenius/ (after run_pipeline.sh): per method
and organ, mean over the evaluated test patients. Dice, Surface Dice (tolerance
1 mm prostate, 3 mm urethra), HD95, ACE, GED and HM-IoU from the method's own
evaluation; cosine, wJ and the pooled bias (sum of predicted over
sum of observer variance) from its <method>_bernoulli evaluation, i.e. on the
Bernoulli std map (MCD: its aleatoric part), as in the Dice-weight sweep.

Run from scripts/:  python results_arrhenius/summarize.py [--set test|dev|all]
Writes results_arrhenius/summary<suffix>.csv (suffix of the set, method_io.EVAL_SETS;
the 30 final test patients, the default, have none).
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(R))
from method_io import EVAL_SETS, eval_dir, sweep_eval_name  # noqa: E402

_p = argparse.ArgumentParser()
_p.add_argument("--set", default="test", choices=list(EVAL_SETS))
SET = _p.parse_args().set
SUFFIX = EVAL_SETS[SET][1]
# "All methods": the joint evaluation of the patient set (evaluate_all.py --set, every
# chosen model: the U-Net family at Dice w 0, PHiSeg = zdim 6, beta 2), then the
# U-Net family per Dice weight (unet_dice/dice<w>/<sweep_eval_name>, where evaluated).
EVALS = [("All methods", eval_dir(SET),
          ["baseline", "mcd", "tta", "condunet", "probunet", "phiseg", "flowssn"])]
EVALS += [(f"U-Net family, Dice w {w}", os.path.join(R, "unet_dice", f"dice{w}", sweep_eval_name(SET)),
           ["baseline", "mcd", "tta", "condunet"]) for w in ("0", "0.25", "0.5", "0.75", "1.0")]


def col(df, key):
    return pd.to_numeric(df[key], errors="coerce") if key in df else pd.Series(dtype=float)


rows = []
for group, root, methods in EVALS:
    for m in methods:
        base_csv = os.path.join(root, m, "eval_results.csv")
        bern_csv = os.path.join(root, f"{m}_bernoulli", "eval_results.csv")
        if not (os.path.exists(base_csv) and os.path.exists(bern_csv)):
            continue
        b, r = pd.read_csv(base_csv), pd.read_csv(bern_csv)
        for o in ("prostate", "urethra"):
            uobs = col(r, f"uobs_{o}").sum()
            rows.append({"group": group, "method": m, "organ": o, "n": len(b),
                         "Dice": col(b, f"dice_{o}").mean(),
                         "Surface Dice": col(b, f"surface_dice_{o}").mean(),
                         "HD95": col(b, f"hd_{o}").mean(),
                         "Soft Dice": col(b, f"soft_dice_{o}").mean(),
                         "ECE": col(b, f"ece_{o}").mean(),
                         "ACE": col(b, f"ace_{o}").mean(),
                         "cosine": col(r, f"cosNCC_std_{o}").mean(),
                         "wJ": col(r, f"wjac_std_{o}").mean(),
                         "bias": col(r, f"upred_{o}").sum() / uobs if uobs > 0 else np.nan,
                         "GED": col(b, f"ged_{o}").mean(),
                         "HM-IoU": col(b, f"hm_{o}").mean()})
df = pd.DataFrame(rows)
df.to_csv(os.path.join(R, f"summary{SUFFIX}.csv"), index=False)
pd.set_option("display.width", 220)
for organ in ("prostate", "urethra"):
    print(f"\n=== {organ}  (better: Dice / Surface Dice up, HD95 down, ACE down, cosine up, wJ up, "
          f"bias -> 1, GED down, HM-IoU up)")
    print(df[df.organ == organ].drop(columns="organ").to_string(index=False, float_format=lambda v: f"{v:.3f}"))
