#!/bin/bash
# Predictions and evaluate_all.py for the chosen models (scripts/models/), including the
# Dice-weight sweep of the U-Net family. Run from scripts/:
#   bash results_arrhenius/run_pipeline.sh              the 30 final test patients (SET=test)
#   SET=dev bash results_arrhenius/run_pipeline.sh      the five development patients
# The patient sets are defined in method_io.DEV_PATIENTS / EVAL_SETS. Existing predictions
# are kept (predict_v2.py skips them), so a rerun only predicts what is missing.
#
# results_arrhenius/
#   unet_dice/dice<w>/predictions/{baseline,mcd,tta,condunet}   all patients
#   unet_dice/dice<w>/eval_test30/   per Dice weight, test set  (dev set: unet_dice/dice<w>/eval/)
#   probabilistic/predictions/{probunet,phiseg_z6_b2,flowssn}
#   eval_test30/        every method together, 30 final test patients: all figures, incl. the
#                       Dice-weight sweep            -> results_table.tex, segmentation_table.tex
#   eval_all_methods/   the same for the 5 development patients (sweep plot in unet_dice/)
#                                                    -> results_table_dev5.tex, ...
PY=../.venv/Scripts/python.exe
R=results_arrhenius
SET=${SET:-test}
case $SET in
  test) SWEEP_EVAL=eval_test30 ;;
  dev)  SWEEP_EVAL=eval ;;
  *) echo "SET must be test or dev"; exit 1 ;;
esac
WEIGHTS="0 0.25 0.5 0.75 1.0"

START=$SECONDS
step() {
  local e=$((SECONDS - START))
  echo; echo "===== $(date +%H:%M:%S)  (elapsed $((e / 3600))h $((e % 3600 / 60))m)  $*"
}

# 50 samples for every method that can draw them: MCD, TTA, ProbUNet, PHiSeg,
# Flow-SSN (evaluate_all.py uses the first 9 for GED / HM-IoU, all 50 for everything
# else). Baseline (deterministic: 9 identical copies) and Cond. Ensemble (one
# sample per annotator) keep 9.
NS="--n_samples 50"
for w in $WEIGHTS; do
  step "[1/4] predict U-Net family, Dice weight $w ($SET)"
  $PY predict_v2.py --methods baseline condunet --models_dir models/unet_basic/dice$w/models \
    --out_dir $R/unet_dice/dice$w/predictions --set $SET || echo "FAILED"
  $PY predict_v2.py --methods mcd tta --models_dir models/unet_basic/dice$w/models \
    --out_dir $R/unet_dice/dice$w/predictions --set $SET $NS || echo "FAILED"
done

PR=$R/probabilistic/predictions
step "[2/4] predict ProbUNet ($SET)"
$PY predict_v2.py --methods probunet --models_dir models/probunet/models --out_dir $PR --set $SET $NS || echo "FAILED"
step "[2/4] predict PHiSeg zdim 6 beta 2, folder phiseg_z6_b2 ($SET)"
tmp=$R/probabilistic/tmp_z6_b2
$PY predict_v2.py --methods phiseg --models_dir models/phiseg_z6_b2/models --out_dir $tmp --set $SET $NS \
  && mkdir -p $PR/phiseg_z6_b2 && mv -n $tmp/phiseg/*.npz $PR/phiseg_z6_b2/ 2>/dev/null; \
  mv -f $tmp/manifest.json $PR/manifest_phiseg_z6_b2.json 2>/dev/null; rm -rf $tmp
step "[2/4] predict Flow-SSN ($SET)"
$PY predict_v2.py --methods flowssn --models_dir models/flowssn/models --out_dir $PR --set $SET $NS || echo "FAILED"

for w in $WEIGHTS; do
  step "[3/4] evaluate U-Net family, Dice weight $w ($SET)"
  PREDICTIONS_ROOT=$R/unet_dice/dice$w/predictions $PY evaluate_all.py --methods baseline mcd tta condunet \
    --out_root $R/unet_dice/dice$w/$SWEEP_EVAL --set $SET --curve_reps 0 --sweep_root "" || echo "FAILED"
done
step "[4/4] evaluate all methods together, figures and Dice-weight sweep ($SET)"
$PY evaluate_all.py --set $SET || echo "FAILED"
step "[4/4] tables ($SET)"
$PY $R/summarize.py --set $SET > /dev/null && $PY $R/make_tables.py --set $SET > /dev/null \
  && $PY $R/make_latex_table.py --set $SET > /dev/null || echo "FAILED"
step "ALL DONE"
