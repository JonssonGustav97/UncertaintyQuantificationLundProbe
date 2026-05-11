# Phase 1: Latent Collapse Diagnostics

This guide walks you through running diagnostic experiments to confirm posterior collapse and test z sensitivity.

## Overview

Phase 1 consists of two diagnostic tests:
1. **KL Monitoring** - Analyze KL divergence curves from training
2. **Z Sensitivity Test** - Verify whether z actually affects predictions

Estimated time: **1 GPU-hour** (mostly CPU analysis)

---

## Step 1: Run a Training Epoch with Enhanced Logging

The training script has been modified to log posterior/prior statistics to both TensorBoard and the metrics CSV.

```bash
python training.py \
  --lr 1e-5 \
  --beta 15 \
  --latent 6 \
  --epochs 1 \
  --batch 1 \
  --patience 30
```

This will:
- Train for 1 epoch (takes ~10-20 minutes on typical GPU)
- Save metrics to: `checkpoints/lr1e-05_beta15_latent6/lr1e-05_beta15_latent6_metrics.csv`
- Log to TensorBoard: `checkpoints/lr1e-05_beta15_latent6/tensorboard/`

**Expected metrics CSV columns:**
- `kl_mean` - KL divergence value
- `posterior_mean_mag` - Magnitude of posterior mean
- `posterior_std_mean` - Average posterior standard deviation
- `prior_mean_mag` - Magnitude of prior mean
- `prior_std_mean` - Average prior standard deviation

---

## Step 2A: Analyze KL Divergence Curves

```bash
python debug_kl_monitoring.py \
  --metrics-csv checkpoints/lr1e-05_beta15_latent6/lr1e-05_beta15_latent6_metrics.csv
```

This will:
1. **Print diagnostic summary** to console showing:
   - Final KL value
   - Whether posterior has collapsed (KL < 0.1)
   - Posterior stddev at final epoch
   - Posterior/Prior stddev ratio
   
2. **Generate plot** saved to: `checkpoints/lr1e-05_beta15_latent6/kl_monitoring.png`

### What to Look For

**Healthy KL Curve:**
- Stays > 0.1 nats throughout training
- May decrease slightly but plateaus above threshold
- Posterior stddev measurably > prior stddev
- Posterior/Prior ratio > 0.5

**Collapsed KL Curve:**
- Drops to ~0 within first few epochs
- Stays near zero
- Posterior stddev → 0 (very small)
- Posterior/Prior ratio < 0.1

---

## Step 2B: Test Z Sensitivity

```bash
python debug_latent_masking.py \
  --checkpoint checkpoints/lr1e-05_beta15_latent6/best_model.pth \
  --data-root /path/to/data \
  --num-samples 5
```

This will:
1. Load the trained model
2. For 5 test images, generate predictions with different z handling:
   - Normal: z ~ p(z|x)
   - Posterior mean: z = μ_post
   - Prior mean: z = μ_prior
   - Zero z: z = 0

3. **Compute Dice distance** between each pair
4. **Print results** showing how much z affects predictions
5. **Save CSV**: `checkpoints/.../latent_sensitivity.csv`

### What to Look For

**Z is being USED (Healthy):**
- Dice distance between variants > 0.05
- Different z values produce visibly different masks
- Zero-z variant differs significantly from normal

**Z is IGNORED (Latent Collapse):**
- Dice distance between variants < 0.01
- All variants produce nearly identical masks
- Zero-z variant is almost identical to normal

---

## Interpreting Results

### Scenario 1: KL Collapsed, Z Ignored
**Symptom:** KL→0 early, all z variants identical

**Diagnosis:** Classic posterior collapse
- Posterior has learned to be identical to prior
- Decoder doesn't need z to minimize reconstruction loss
- Training dynamics problem, not architecture problem

**Next Step:** Move to Phase 2 - implement KL annealing or free bits

### Scenario 2: KL Healthy, Z Used
**Symptom:** KL > 0.1, z variants differ substantially

**Diagnosis:** Model is working correctly
- Posterior is learning meaningful structure
- Decoder is using latent variables
- May need to check full evaluation metrics

**Next Step:** Skip Phase 2, run full evaluation

### Scenario 3: KL Healthy, Z Ignored
**Symptom:** KL > 0.1 but all z variants identical

**Diagnosis:** Architecture problem
- Posterior is learning but decoder not using it
- Z injection is too weak (6 out of 38 channels)
- Need architectural fix: multi-scale z, larger latent_dim, FiLM conditioning

**Next Step:** Skip to Step 7 (Phase 2 won't help)

### Scenario 4: KL Collapsed, Z Still Somewhat Used
**Symptom:** KL→0 but z variants still differ (weakly)

**Diagnosis:** Partial collapse
- Posterior is over-regularized but still learning
- Beta might be too high, or KL annealing would help

**Next Step:** Phase 2 - reduce beta or implement annealing

---

## Quick Checklist

- [ ] Run training.py for 1 epoch
- [ ] Run debug_kl_monitoring.py on metrics CSV
- [ ] Run debug_latent_masking.py on best checkpoint
- [ ] Compare KL curve to "healthy" vs "collapsed" patterns
- [ ] Compare z sensitivity to "ignored" vs "used" patterns
- [ ] Document findings (screenshot of plots, CSV results)
- [ ] Decide next steps based on scenario above

---

## Files Generated

After Phase 1, you'll have:

```
checkpoints/lr1e-05_beta15_latent6/
├── best_model.pth
├── lr1e-05_beta15_latent6_metrics.csv    (created by training.py)
├── kl_monitoring.png                      (created by debug_kl_monitoring.py)
├── latent_sensitivity.csv                 (created by debug_latent_masking.py)
└── tensorboard/
    └── events.out.tfevents...            (TensorBoard logs)
```

---

## Estimated Time

- Training 1 epoch: ~15-30 min (GPU)
- KL monitoring analysis: ~2 min (CPU)
- Z sensitivity test: ~10-15 min (GPU)
- **Total: ~45 min actual runtime**

Mostly CPU overhead after training, so you can analyze while running next experiments.

---

## Troubleshooting

**Error: CSV file has NaN values**
- This can happen if posterior/prior not computed yet
- Run with `--epochs 3` to ensure posterior is fully trained
- Script should still work, NaN values are skipped

**Error: "posterior_latent_space not found"**
- Make sure you're using the modified training.py
- Check that forward() was called with segm during training

**Z sensitivity test errors:**
- Ensure data_root path exists and contains valid data
- Use same format as training script (check training.py line 92)

---

## Next Steps After Phase 1

Based on diagnostic results, move to Phase 2:
- **Scenario 1/4:** Implement KL annealing or free bits
- **Scenario 3:** Implement multi-scale z injection or increase latent_dim
- **Scenario 2:** Skip Phase 2, run full validation

See main debugging plan: `docs/latent-collapse-debug-plan.md`
