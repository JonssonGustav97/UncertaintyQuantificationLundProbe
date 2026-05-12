#!/bin/bash
# Environment for UNet / probabilistic UNet training (medical imaging)
# Replicates friend's environment with PyTorch 2.10 + CUDA 12.6

conda create --solver=libmamba -y -n lundprobe -c conda-forge python=3.12
conda activate lundprobe

# Core scientific stack
pip install numpy==1.26.4 scipy==1.17.1 pandas==3.0.1

# Image processing
pip install pillow==12.0.0 imageio==2.37.2 tifffile==2026.3.3
pip install scikit-image==0.26.0 opencv-python==4.13.0.92
pip install nibabel==5.3.3

# ML / training utilities
pip install scikit-learn==1.8.0 joblib==1.5.3

# PyTorch with CUDA 12.6
pip install torch==2.10.0+cu126 torchvision==0.25.0+cu126 \
    --index-url https://download.pytorch.org/whl/cu126

# MONAI (medical imaging framework)
pip install monai==1.5.2

# batchgenerators (nnU-Net / data augmentation)
pip install batchgenerators==0.25.1

# Tensorboard
pip install tensorboard==2.20.0

# Utilities
pip install tqdm==4.67.3 matplotlib==3.10.8 psutil==7.2.2
pip install colorama==0.4.6 future==1.0.0
pip install fsspec==2026.2.0 filelock==3.24.3
pip install --no-cache-dir comet_ml

# Done
exit
