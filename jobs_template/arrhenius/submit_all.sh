#!/bin/bash
# Submits every Arrhenius job in order: the container (if missing), then the
# trainings, which wait for it.
#
#   bash submit_all.sh                    every family
#   bash submit_all.sh unet phiseg        only these families
#   bash submit_all.sh --test             one short U-Net task, to check the set-up first
#
# Each task gets 1 GPU and 16 CPU cores. Walltimes below are estimates; check the
# GPU partition's limit with   sinfo -p gpu -o "%P %l"   and lower them if needed
# (PHiSeg and ProbUNet can resume from last.pth; the U-Nets restart).
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/config.sh"
mkdir -p "$LOGS" "$LUNDPROBE_CACHE"

GPU=(-A "$ACCOUNT" -p gpu --gpus=1 -c 16)
ONE=(-o "$LOGS/%x_%j.out")            # single jobs
ARR=(-o "$LOGS/%x_%A_%a.out")         # job arrays

dep=""
if [ ! -f "$SIF" ]; then
  # mksquashfs (packing the ~20 GB image) is OOM-killed with the default memory.
  b=$(sbatch --parsable "${GPU[@]}" "${ONE[@]}" --mem=96G -J build_sif -t 02:00:00 "$HERE/build_container.sh")
  echo "container build:  job $b"
  dep=$b
fi
after() { [ -n "$1" ] && echo "--dependency=afterok:$1"; }

if [ "$1" = "--test" ]; then
  j=$(sbatch --parsable "${GPU[@]}" "${ARR[@]}" $(after "$dep") -J test_unet --array=0 -t 01:00:00 \
      "$HERE/train.sh" unet)
  echo "test (U-Net prostate, Dice 0, 1 h): job $j  ->  $LOGS/test_unet_${j}_0.out"
  exit 0
fi

families=("$@")
[ ${#families[@]} -eq 0 ] && families=(unet condunet probunet phiseg)

for f in "${families[@]}"; do
  case $f in
    unet)     arr=0-19; t=24:00:00 ;;
    condunet) arr=0-9; t=24:00:00 ;;
    probunet) arr=0-1; t=48:00:00 ;;
    phiseg)   arr=0-5; t=48:00:00 ;;
    *) echo "Unknown family '$f'"; exit 1 ;;
  esac
  j=$(sbatch --parsable "${GPU[@]}" "${ARR[@]}" $(after "$dep") -J "$f" --array=$arr -t $t "$HERE/train.sh" "$f")
  echo "$f:  job $j  (tasks $arr, $t each)"
done
echo "Logs: $LOGS     Queue: squeue -u \$USER"
