# Local Server Guide for PhD Students

This guide walks you through setting up a Python/PyTorch environment on a shared local GPU server, running training jobs, and tracking experiments. This is **not** an HPC cluster — we use `nohup` instead of `sbatch`.

---

## 1. Download and Install Miniconda

```bash
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh
```

Follow the prompts. When asked whether to initialize conda, say **yes**. Then reload your shell:

```bash
source ~/.bashrc
```

Verify:

```bash
conda --version
```

---

## 2. Create a Conda Environment

```bash
conda create -n myenv python=3.10 -y
conda activate myenv
```

To deactivate later:

```bash
conda deactivate
```

---

## 3. Install Essential Libraries

Install PyTorch with CUDA support. Check the server's CUDA version first:

```bash
nvidia-smi
```

Then install PyTorch 1.13 with CUDA 11.6:

```bash
pip install torch==1.13.0+cu116 torchvision==0.14.0+cu116 torchaudio==0.13.0 --extra-index-url https://download.pytorch.org/whl/cu116
```

Install other common libraries. **Always install PyTorch first** — monai will otherwise pull in a newer torch and overwrite it. Pin `torch` in the same command so pip won't upgrade it:

```bash
pip install monai nibabel numpy scikit-learn matplotlib comet_ml "torch==1.13.0+cu116" --extra-index-url https://download.pytorch.org/whl/cu116
```

Verify the GPU is accessible:

```bash
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

---

## 4. Run a Simple Training Job

### 4a. MNIST Classifier (quick sanity check)

Create `train_mnist.py`:

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

transform = transforms.ToTensor()
train_loader = DataLoader(datasets.MNIST("data", train=True, download=True, transform=transform), batch_size=64, shuffle=True)

model = nn.Sequential(nn.Flatten(), nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10)).cuda()
optimizer = optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss()

for epoch in range(5):
    for x, y in train_loader:
        x, y = x.cuda(), y.cuda()
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
    print(f"Epoch {epoch+1} done, last loss: {loss.item():.4f}")
```

Run it:

```bash
python train_mnist.py
```

### 4b. Simple 3D UNet Segmentation (MONAI)

Create `train_unet.py`:

```python
import torch
from monai.networks.nets import UNet
from monai.losses import DiceCELoss

device = torch.device("cuda")

model = UNet(
    spatial_dims=3,
    in_channels=1,
    out_channels=4,          # background + 3 organs
    channels=(16, 32, 64),
    strides=(2, 2),
).to(device)

loss_fn = DiceCELoss(to_onehot_y=True, softmax=True)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

# Replace with your real DataLoader
for step in range(10):
    x = torch.randn(1, 1, 64, 64, 64).to(device)
    y = torch.randint(0, 4, (1, 1, 64, 64, 64)).to(device)
    optimizer.zero_grad()
    pred = model(x)
    loss = loss_fn(pred, y)
    loss.backward()
    optimizer.step()
    print(f"Step {step+1}, loss: {loss.item():.4f}")
```

Run it:

```bash
python train_unet.py
```

---

## 5. Track Your Jobs (Who Is Using the GPU?)

Check which processes are using the GPU right now:

```bash
nvidia-smi
```

See all running processes by the current user:

```bash
ps aux | grep python | grep $USER
```

Check GPU memory and utilization live (refreshes every second):

```bash
watch -n 1 nvidia-smi
```

Find the PID of your training job:

```bash
pgrep -a -u $USER python
```

---

## 6. Check If Your Job Is Done — Comet ML

[Comet ML](https://www.comet.com) lets you monitor training metrics in real time from any browser, even when you close your terminal.

### Setup

```bash
pip install comet_ml
comet login   # paste your API key from comet.com/api/my/settings
```

### Add to your training script

```python
from comet_ml import Experiment

experiment = Experiment(
    api_key="YOUR_API_KEY",   # or set COMET_API_KEY env var
    project_name="my-project",
    workspace="your-username",
)

# Inside your training loop:
experiment.log_metric("loss", loss.item(), step=step)
experiment.log_metric("dice", dice_val, step=epoch)
```

### How to tell if the job finished

1. Open [comet.com](https://www.comet.com) → your project.
2. A **running** experiment shows a green dot and live metrics.
3. A **finished** experiment shows no dot and a final timestamp.
4. If the experiment stopped mid-training without logging the final epoch, the job likely crashed — check your log file (see Section 7).

---

## 7. Run Long Jobs with `nohup`

`nohup` keeps your job running after you disconnect from SSH.

### Basic usage

```bash
nohup python train_unet.py > logs/train.log 2>&1 &
```

- `> logs/train.log` — redirects stdout to a log file
- `2>&1` — also sends stderr to the same file
- `&` — runs in the background

The command prints a PID, e.g. `[1] 12345`. Save it.

Create the logs folder first if it does not exist:

```bash
mkdir -p logs
```

### Monitor the log in real time

```bash
tail -f logs/train.log
```

Press `Ctrl+C` to stop watching (the job keeps running).

### Check if the job is still alive

```bash
ps -p 12345        # replace with your PID
```

Or:

```bash
pgrep -a -u $USER python
```

### Kill a job

```bash
kill 12345         # graceful
kill -9 12345      # force kill
```

### Full example: launch and log

```bash
mkdir -p logs
nohup python train_unet.py > logs/train_$(date +%Y%m%d_%H%M%S).log 2>&1 &
echo "Job PID: $!"
```

The `$(date ...)` suffix gives each run its own timestamped log file so they do not overwrite each other.

---

## Quick Reference

| Task                  | Command                                       |
|-----------------------|-----------------------------------------------|
| Activate env          | `conda activate myenv`                        |
| Check GPU             | `nvidia-smi`                                  |
| Watch GPU live        | `watch -n 1 nvidia-smi`                       |
| Launch background job | `nohup python train.py > logs/run.log 2>&1 &` |
| Follow log            | `tail -f logs/run.log`                        |
| Find your PIDs        | `pgrep -a -u $USER python`                    |
| Kill a job            | `kill <PID>`                                  |
| Check Comet           | https://www.comet.com → your project          |
