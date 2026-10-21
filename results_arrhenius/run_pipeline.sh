#!/bin/bash
# Predictions on the test patients and evaluate_all.py for the chosen models
# (scripts/models/). Run from scripts/:
#   bash results_arrhenius/run_pipeline.sh                  the 5 test patients below
#   PATIENTS="newAcq_... newAcq_..." bash results_arrhenius/run_pipeline.sh
#
# results_arrhenius/
#   unet_dice/dice<w>/predictions/{baseline,mcd,tta,condunet}   + eval/   (per Dice loss weight w)
#   unet_dice/dice_weight_sweep.png                              metrics vs w
#   probabilistic/predictions/{probunet,phiseg_z6_b2,flowssn}
#   eval_all_methods/          every method together (the U-Net family at w = 0, PHiSeg =
#                              zdim 6, beta 2; method_io.DEFAULT_PRED_DIRS): all combined figures
PY=../.venv/Scripts/python.exe
R=results_arrhenius
P=${PATIENTS:-"newAcq_250d6075dd465a1a newAcq_433a8d44fddd5b7f newAcq_4a136e8fe320bd13 newAcq_a2d24552f65c899e newAcq_e8b9b3930e9aa8f4"}

step() { echo; echo "===== $(date +%H:%M:%S)  $*"; }

# 50 samples for every method that can draw them: MCD, TTA, ProbUNet, PHiSeg,
# Flow-SSN (evaluate_all.py uses the first 9 for GED / HM-IoU, all 50 for everything
# else). Baseline (deterministic: 9 identical copies) and Cond. Ensemble (one
# sample per annotator) keep 9.
NS="--n_samples 50"
for w in 0 0.25 0.5 0.75 1.0; do
  step "predict U-Net family, Dice weight $w"
  $PY predict_v2.py --methods baseline condunet --models_dir models/unet_basic/dice$w/models \
    --out_dir $R/unet_dice/dice$w/predictions --patients $P || echo "FAILED"
  $PY predict_v2.py --methods mcd tta --models_dir models/unet_basic/dice$w/models \
    --out_dir $R/unet_dice/dice$w/predictions --patients $P $NS || echo "FAILED"
done

PR=$R/probabilistic/predictions
step "predict ProbUNet"
$PY predict_v2.py --methods probunet --models_dir models/probunet/models --out_dir $PR --patients $P $NS || echo "FAILED"
step "predict PHiSeg zdim 6 beta 2 (folder phiseg_z6_b2)"
tmp=$R/probabilistic/tmp_z6_b2
$PY predict_v2.py --methods phiseg --models_dir models/phiseg_z6_b2/models --out_dir $tmp --patients $P $NS \
  && mkdir -p $PR/phiseg_z6_b2 && mv -f $tmp/phiseg/*.npz $PR/phiseg_z6_b2/ \
  && mv -f $tmp/manifest.json $PR/manifest_phiseg_z6_b2.json && rm -rf $tmp || echo "FAILED"
step "predict Flow-SSN"
$PY predict_v2.py --methods flowssn --models_dir models/flowssn/models --out_dir $PR --patients $P $NS || echo "FAILED"

for w in 0 0.25 0.5 0.75 1.0; do
  step "evaluate U-Net family, Dice weight $w"
  PREDICTIONS_ROOT=$R/unet_dice/dice$w/predictions $PY evaluate_all.py --methods baseline mcd tta condunet \
    --out_root $R/unet_dice/dice$w/eval --patients $P --sweep_root $R/unet_dice || echo "FAILED"
done
step "evaluate all methods together (evaluate_all.py defaults)"
$PY evaluate_all.py --patients $P --sweep_root "" || echo "FAILED"
step "tables"
$PY $R/summarize.py > /dev/null && $PY $R/make_tables.py && $PY $R/make_latex_table.py > /dev/null || echo "FAILED"
step "ALL DONE"
