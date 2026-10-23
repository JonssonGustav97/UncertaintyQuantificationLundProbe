#!/bin/bash
# Builds scripts/apptainer/lundprobe_arm.def into $SIF. Submitted by
# submit_all.sh on the GPU partition, so the image is ARM (aarch64) like the GPU
# nodes it runs on.
: "${PROJ_DIR:?submit with submit_all.sh, which sets the paths}"
set -e

# Apptainer's download cache and temporary files: not in $HOME (30 GB quota).
export APPTAINER_CACHEDIR=$PROJ_DIR/.apptainer_cache
export APPTAINER_TMPDIR=$PROJ_DIR/.apptainer_tmp
mkdir -p "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"

apptainer build --force "$SIF" "$REPO/scripts/apptainer/lundprobe_arm.def"

# The GPU and the packages inside the new image.
apptainer exec --nv "$SIF" python -c \
  "import torch, torchvision, monai; print('GPU:', torch.cuda.is_available(), torch.cuda.get_device_name(0)); print('torch', torch.__version__, '| torchvision', torchvision.__version__, '| monai', monai.__version__)"
