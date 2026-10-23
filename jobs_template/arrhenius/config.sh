# Settings shared by every Arrhenius job. submit_all.sh reads this file and the
# jobs inherit the variables (sbatch exports the submitting shell's environment).
# Edit the paths and the account here only.

# Your folder in the project storage.
export PROJ_DIR=/nobackup/proj/disk/naiss2025-5-504/personal/gustav
# Project account for GPU jobs. If sbatch says "Invalid account or account/partition
# combination", use the one listed by:
#   sacctmgr show assoc user=$USER format=account%30,partition%15
# (GPU accounts may be the project ID with "-gpu" appended).
export ACCOUNT=naiss2025-5-504

export REPO=$PROJ_DIR/UncertaintyQuantificationLundProbe   # this repository (git clone)
export LUNDPROBE_ROOT=$PROJ_DIR/lund-probe          # raw dataset: basePart/, extendedPart/
export LUNDPROBE_CACHE=$PROJ_DIR/monai_cache        # preprocessed-volume cache (~60 GB)
export SIF=$PROJ_DIR/lundprobe_arm.sif              # the container (build_container.sh)
export LOGS=$PROJ_DIR/logs                          # every job's output: <name>_<jobid>[_<task>].out
