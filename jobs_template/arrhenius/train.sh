#!/bin/bash
# One training task inside the container. Submitted by submit_all.sh as a job
# array per family; the array index picks organ and setting:
#
#   unet      0-19  organ x Dice weight (0, 0.25, 0.5, 0.75, 1) x dropout
#                   (0.0 = baseline / TTA network, 0.1 = MCD), one network each
#   condunet  0-9   organ x Dice weight, dropout 0
#   probunet  0-1   organ; multirun.py (beta 1, latent 8, fcomb 12, 32-512)
#   phiseg    0-5   0-1 zdim 2 beta 2, 2-3 zdim 6 beta 2 (the model used),
#                   4-5 zdim 6 beta 1; organ = index % 2
#
# Flow-SSN is trained locally with train_FlowSSN.py.
#
# Organ order everywhere: prostate, urethra.
: "${PROJ_DIR:?submit with submit_all.sh, which sets the paths}"
set -e

FAMILY=$1
i=$SLURM_ARRAY_TASK_ID
ORGANS=(prostate urethra)
DICE_WEIGHTS=(0 0.25 0.5 0.75 1.0)

# --nv: the GPU inside the container; --bind: the project folder inside it.
# The host environment (LUNDPROBE_ROOT, LUNDPROBE_CACHE, ...) is passed in.
in_sif() { apptainer exec --nv --bind "$PROJ_DIR" "$SIF" "$@"; }

cd "$REPO/scripts"      # the multirun scripts start their trainers by relative path
case $FAMILY in
  unet)
    DROPOUTS=(0.0 0.1)
    organ=${ORGANS[$(( i / 10 ))]}; w=${DICE_WEIGHTS[$(( i / 2 % 5 ))]}; d=${DROPOUTS[$(( i % 2 ))]}
    echo "U-Net: $organ, Dice weight $w, dropout $d"
    in_sif python multirun_unet.py --organs "$organ" --dice_weights "$w" --dropouts "$d" \
      --num_workers "$SLURM_CPUS_PER_TASK" ;;
  condunet)
    organ=${ORGANS[$(( i / 5 ))]}; w=${DICE_WEIGHTS[$(( i % 5 ))]}
    echo "Conditioned ensemble: $organ, Dice weight $w"
    in_sif python multirun_condunet.py --organs "$organ" --dice_weights "$w" \
      --num_workers "$SLURM_CPUS_PER_TASK" ;;
  probunet)
    organ=${ORGANS[$i]}
    echo "ProbUNet: $organ"
    in_sif python multirun.py --organs "$organ" ;;
  phiseg)
    organ=${ORGANS[$(( i % 2 ))]}
    ZDIMS=(2 2 6 6 6 6); BETAS=(2.0 2.0 2.0 2.0 1.0 1.0)
    echo "PHiSeg: $organ, zdim ${ZDIMS[$i]}, beta ${BETAS[$i]}"
    in_sif python multirun_phiseg.py --organs "$organ" --zdims "${ZDIMS[$i]}" --betas "${BETAS[$i]}" ;;
  *)
    echo "Unknown family '$FAMILY' (unet, condunet, probunet, phiseg)"; exit 1 ;;
esac
