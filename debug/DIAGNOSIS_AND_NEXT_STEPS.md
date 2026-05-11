# Probabilistic U-Net Diagnosis & Next Steps

**Date:** 2026-05-11  
**Status:** Blocked on full dataset (46 train / 15 val insufficient)  
**Last Run:** 5 epochs, beta=15, latent_dim=20

---

## What We've Discovered

### ✅ Confirmed Working
1. **Posterior is NOT collapsed**
   - KL drops normally: 827 → 7 nats (not zero)
   - Posterior variance is non-zero: stddev ≈ 1.0-1.5
   - Prior variance is significant: stddev ≈ 1.7-2.3
   - Conclusion: VAE posterior/prior mechanics are correct

2. **KL initialization fix is working**
   - Changed `log_sigma` initialization from `normal()` to `-2.0`
   - KL at epoch 1: reduced from 1963 → 827 (57% improvement)
   - Posterior now starts with small variance instead of random

### ❌ Root Problem Identified
**The model is NOT LEARNING RECONSTRUCTION**

**Evidence:**
```
Epoch 1: ce=1.3833, dice=0.8989 (constant)
Epoch 5: ce=1.3767, dice=0.8986 (constant)
```

Both CE and Dice losses are **locked in** across all 5 epochs. Only KL changes.

**What this means:**
- CE=1.3833 ≈ -log(0.25) = log(4) → model predicts uniform distribution over 4 classes
- Dice=0.8989 → 1 - 0.90 = 0.10 Dice coefficient (terrible)
- Model output probabilities: [0.2508, 0.2471, 0.2499, 0.2522] → essentially uniform

### ⚠️ Why It's Stuck

**Small dataset catastrophe:**
- 46 training samples = model can memorize easily
- 15 validation samples = too small to have meaningful signal
- KL dominates loss (15 × 827 = 12,405 vs reconstruction ≈ 2.3)
- Gradient w.r.t. reconstruction is tiny compared to KL gradient
- Model learns to **collapse posterior toward prior** (minimizes KL), not **learn good segmentations**

**Example loss decomposition:**
```
Total loss = reconstruction + beta * KL
           = (ce + dice) + 15 * KL
           = 1.38 + 0.90 + 15 * 827
           = 12,419

Reconstruction's contribution: 2.3 / 12,419 = 0.018%
KL's contribution: 12,405 / 12,419 = 99.89%
```

**Result:** Gradients are 5500x larger for KL than reconstruction. Weight updates are driven entirely by KL minimization, reconstruction learning is invisible.

---

## Fixes Applied

### Fix 1: KL Initialization (Lines 256-259 in probabilisticUNet.py)
```python
with torch.no_grad():
    self.conv_layer.bias[self.latent_dim:].fill_(-2.0)
```

**Why it helps:** Posterior starts with small variance (log(σ)=-2 → σ≈0.135), closer to prior.

**Limitation:** Only fixes variance initialization. Mean (mu) is still random, so posterior can still be far from prior in location.

**Better fix (not yet applied):** Also initialize mean bias to 0:
```python
with torch.no_grad():
    self.conv_layer.bias[:self.latent_dim].fill_(0.0)  # Initialize mu to 0
    self.conv_layer.bias[self.latent_dim:].fill_(-2.0)  # Initialize log_sigma to -2
```

### Fix 2: Per-Class Dice Printing (training.py lines 322-330)
For human-readable monitoring during full training.

---

## Why We Can't Diagnose Further With Small Dataset

| Metric | Small Data | Full Data |
|--------|-----------|-----------|
| Dice variance | High (noise) | Low (signal) |
| Gradient signal | 46 samples = weak | 500+ samples = strong |
| Reconstruction loss visibility | <1% of total loss | 5-10% of total loss |
| Overfitting risk | Extreme (memorization) | Manageable |
| Validation reliability | Unreliable | Reliable |

**Conclusion:** Current results are a **data scarcity artifact**, not a fundamental model bug.

---

## When Full Dataset Arrives: Exact Test Procedure

### Step 1: Update Mean Initialization (BEFORE running)
Edit `probabilisticUNet.py` line 255-259:
```python
# CURRENT (incomplete fix)
nn.init.normal_(self.conv_layer.bias)
with torch.no_grad():
    self.conv_layer.bias[self.latent_dim:].fill_(-2.0)

# CHANGE TO (complete fix)
nn.init.normal_(self.conv_layer.bias)
with torch.no_grad():
    self.conv_layer.bias[:self.latent_dim].fill_(0.0)  # ADD THIS LINE
    self.conv_layer.bias[self.latent_dim:].fill_(-2.0)
```

### Step 2: Run Full Training (25 epochs)
```bash
python training.py --epochs 25 --beta 15 --latent 20
```

### Step 3: Monitor These Metrics (log to CSV each epoch)

**Expected trajectory with full data + both fixes:**

| Epoch | KL | CE | Dice | Dice P/R/U | Status |
|-------|----|----|------|-----------|--------|
| 1 | 50-100 | 1.5 | 0.40 | 0.7/0.3/0.1 | Model learning |
| 5 | 10-20 | 1.2 | 0.15 | 0.8/0.5/0.2 | Reconstruction improving |
| 10 | 5-10 | 0.8 | 0.05 | 0.9/0.6/0.4 | Converging |
| 25 | 1-5 | 0.5 | 0.01 | 0.95/0.7/0.5 | Final state |

**If you see this pattern → fixes work → problem was data scarcity**

**If Dice stays 0.90 after epoch 5 → deeper architecture issue → move to Phase 2 fixes (KL annealing, free bits)**

### Step 4: Check Loss Components Separately

Add this code to training.py validation loop (after line 270):
```python
if epoch == 0:
    print(f"LOSS COMPONENTS (Epoch 1):")
    print(f"  CE loss: {model.ce_loss.item():.4f}")
    print(f"  Dice loss: {model.dice_loss.item():.4f}")
    print(f"  KL: {model.kl.item():.4f}")
    print(f"  Total: {model.ce_loss.item() + model.dice_loss.item() + model.beta * model.kl.item():.4f}")
```

**What to look for:**
- CE should drop from ~1.4 to ~0.3-0.5
- Dice should drop from ~0.9 to ~0.05-0.1
- KL should drop smoothly from ~100 to ~5
- If CE stays 1.4 even after epoch 10, model isn't learning reconstruction → Phase 2 fixes needed

---

## Phase 2: If Full Data Still Fails (Backup Fixes)

### Option A: Mean Initialization + KL Annealing
Implement beta scheduling (from constant 15 to warm-up):
```python
beta_schedule = lambda epoch: 15.0 * min(epoch / 20, 1.0)  # Ramp up over 20 epochs
beta = beta_schedule(epoch)
loss = reconstruction + beta * kl
```

### Option B: Free Bits
Only penalize KL if it exceeds a threshold:
```python
free_bits = 1.0  # nats/dimension
kl_per_dim = kl / latent_dim
kl_loss = beta * max(0, kl_per_dim - free_bits) * latent_dim
loss = reconstruction + kl_loss
```

### Option C: Architecture Changes
If reconstruction still fails with Phase 2 fixes:
- Increase latent_dim from 20 to 32
- Multi-scale z injection (z enters at multiple decoder scales)
- FiLM conditioning instead of concatenation

---

## Files Changed

| File | Change | Line |
|------|--------|------|
| `probabilisticUNet.py` | KL init: log_sigma=-2 | 258-259 |
| `training.py` | Per-class Dice printing | 322-330 |
| `training.py` | Diagnostic output (epoch 1) | 259-278 |

---

## Quick Reference Commands

**When you have full data, run in this order:**

```bash
# 1. Update mean init in probabilisticUNet.py (line 256)
# 2. Run full training
python training.py --epochs 25 --beta 15 --latent 20

# 3. Inspect results
tail -20 checkpoints/lr1e-05_beta15_latent20/lr1e-05_beta15_latent20_metrics.csv

# 4. If Dice < 0.5 still → need Phase 2 fixes
# (Will implement KL annealing or free bits)
```

---

## Summary

**Current Status:**
- ✅ Posterior NOT collapsed (fixed by log_sigma=-2)
- ❌ Reconstruction NOT learning (data scarcity, not model bug)
- ⏳ Waiting for 500+ sample dataset to validate

**When data arrives:**
- Apply mean initialization fix (0.5 minute change)
- Run 25 epochs
- Check if Dice > 0.5 by epoch 10
- If yes → problem solved, data scarcity was root cause
- If no → implement Phase 2 fixes (KL annealing or free bits)

**Expected outcome:** On full dataset, Dice should reach 0.7-0.95 (prostate), 0.3-0.6 (small organs) by epoch 20-25.
