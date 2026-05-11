"""
Debug script: Test whether the decoder actually uses the latent variable z.

Usage:
    python debug_latent_masking.py --checkpoint <path_to_best_model.pth> --data-root <path_to_data>

This script loads a test image and performs 4 forward passes with different z handling:
1. Normal: Sample z from prior (z ~ p(z|x))
2. Mean only: Use posterior mean (z = μ_post)
3. Prior mean: Use prior mean (z = μ_prior)
4. Zero: Force z = 0 (latent ignored)

If outputs are similar for all variants, z is being ignored (latent collapse).
If outputs differ significantly, z is being used (model is healthy).

Outputs Dice distance between all pairs to quantify differences.
"""

import argparse
import torch
import numpy as np
from pathlib import Path
import nibabel as nib
from probabilisticUNet import ProbabilisticUnet3D
from dataloaderV2 import get_dataloaders
import matplotlib.pyplot as plt


def dice_coefficient(pred, target, smooth=1e-6):
    """Compute Dice coefficient between binary masks."""
    pred = pred.float()
    target = target.float()
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum()
    dice = (2.0 * intersection + smooth) / (union + smooth)
    return dice.item()


def dice_per_class(pred, target, num_classes=4, smooth=1e-6):
    """Compute Dice per class."""
    dice_dict = {}
    for c in range(num_classes):
        pred_mask = (pred == c)
        target_mask = (target == c)
        intersection = (pred_mask & target_mask).sum().float()
        union = pred_mask.sum().float() + target_mask.sum().float()
        dice = (2.0 * intersection + smooth) / (union + smooth)
        dice_dict[c] = dice.item()
    return dice_dict


def test_latent_sensitivity(checkpoint_path, data_root, num_samples=5, device=None):
    """
    Test latent sensitivity: measure how much z affects predictions.

    Args:
        checkpoint_path: Path to best_model.pth
        data_root: Path to dataset
        num_samples: Number of test samples to evaluate
        device: torch device (default: cuda if available)
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Device: {device}")

    # Load model
    print(f"Loading model from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Infer hyperparams from checkpoint path name
    checkpoint_dir = Path(checkpoint_path).parent.parent
    exp_name = checkpoint_dir.name
    print(f"Experiment: {exp_name}")

    # Parse hyperparams (format: lrXXX_betaXXX_latentXXX)
    parts = exp_name.split('_')
    latent_dim = 6  # default
    for part in parts:
        if 'latent' in part:
            latent_dim = int(part.replace('latent', ''))

    model = ProbabilisticUnet3D(
        input_channels=1,
        num_classes=4,
        num_filters=[16, 32, 64, 128, 256],
        latent_dim=latent_dim,
        no_convs_fcomb=12,
        beta=15  # will be overridden by checkpoint
    ).to(device)

    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print(f"✓ Model loaded (latent_dim={latent_dim})")

    # Load data
    _, val_loader = get_dataloaders(
        root_dir=data_root,
        batch_size=1,
        num_workers=0,
        dataset_type="basePart",
        min_annotations=1,
    )

    class_names = {0: "background", 1: "prostate", 2: "urethra", 3: "rectum"}

    # Test on first N samples
    results = {
        "sample_idx": [],
        "variant_pair": [],
        "dice_distance": [],
        "per_class_diffs": [],
    }

    print(f"\nTesting latent sensitivity on {num_samples} samples...")
    print("="*80)

    with torch.no_grad():
        for sample_idx, batch in enumerate(val_loader):
            if sample_idx >= num_samples:
                break

            images = batch["image"].to(device)

            # Forward pass to get prior and posterior
            model.forward(images, training=False)

            # Test 1: Sample from prior
            logits_sample = model.sample(testing=True)
            pred_sample = torch.argmax(logits_sample, dim=1)

            # Test 2: Use posterior mean
            logits_post_mean = model.reconstruct(use_posterior_mean=True)
            pred_post_mean = torch.argmax(logits_post_mean, dim=1)

            # Test 3: Use prior mean
            logits_prior_mean = model.reconstruct(use_prior_mean=True)
            pred_prior_mean = torch.argmax(logits_prior_mean, dim=1)

            # Test 4: Force z=0 (requires modifying forward pass)
            # Store original Fcomb3D forward for restoration
            original_fcomb_forward = model.fcomb.forward

            def fcomb_forward_zero_z(feature_map, z):
                """Modified forward that ignores z."""
                B, C, D, H, W = feature_map.shape
                z_zero = torch.zeros(B, model.latent_dim, device=z.device)
                z_zero = z_zero.view(B, model.latent_dim, 1, 1, 1)
                z_zero = z_zero.expand(-1, -1, D, H, W)
                x = torch.cat([feature_map, z_zero], dim=1)
                x = model.fcomb.layers(x)
                return model.fcomb.last_layer(x)

            model.fcomb.forward = fcomb_forward_zero_z
            logits_zero_z = model.reconstruct(use_posterior_mean=True)
            pred_zero_z = torch.argmax(logits_zero_z, dim=1)
            model.fcomb.forward = original_fcomb_forward

            # Compute pairwise Dice distances
            pairs = [
                ("sample vs post_mean", pred_sample, pred_post_mean),
                ("sample vs prior_mean", pred_sample, pred_prior_mean),
                ("sample vs zero_z", pred_sample, pred_zero_z),
                ("post_mean vs prior_mean", pred_post_mean, pred_prior_mean),
                ("post_mean vs zero_z", pred_post_mean, pred_zero_z),
                ("prior_mean vs zero_z", pred_prior_mean, pred_zero_z),
            ]

            print(f"\nSample {sample_idx + 1}:")
            print("-" * 80)

            for pair_name, pred1, pred2 in pairs:
                # Overall Dice distance
                dice_dist = 1.0 - dice_coefficient(pred1.float(), pred2.float())

                # Per-class Dice distance
                dice1 = dice_per_class(pred1, pred1, num_classes=4)
                dice2 = dice_per_class(pred2, pred2, num_classes=4)
                per_class_diff = {
                    cid: abs(dice1[cid] - dice2[cid])
                    for cid in range(4)
                }

                results["sample_idx"].append(sample_idx)
                results["variant_pair"].append(pair_name)
                results["dice_distance"].append(dice_dist)
                results["per_class_diffs"].append(per_class_diff)

                print(f"  {pair_name:30s}: Dice distance = {dice_dist:.4f}")

    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)

    # Aggregate results
    import pandas as pd
    df_results = pd.DataFrame({
        "sample_idx": results["sample_idx"],
        "variant_pair": results["variant_pair"],
        "dice_distance": results["dice_distance"],
    })

    print("\nAverage Dice Distance by Variant Pair:")
    print(df_results.groupby("variant_pair")["dice_distance"].agg(['mean', 'std', 'min', 'max']))

    # Diagnosis
    avg_dice_dist = df_results["dice_distance"].mean()
    print(f"\nOverall average Dice distance: {avg_dice_dist:.4f}")

    if avg_dice_dist < 0.01:
        print("⚠️ DIAGNOSIS: Z is LARGELY IGNORED (all variants produce nearly identical masks)")
        print("   This suggests latent collapse or weak z injection.")
    elif avg_dice_dist < 0.05:
        print("⚠️ DIAGNOSIS: Z has weak effect (variants differ but very slightly)")
        print("   This suggests posterior collapse or weak z usage.")
    else:
        print("✓ DIAGNOSIS: Z has meaningful effect (variants differ substantially)")
        print("   Model appears to be using latent variables appropriately.")

    # Save results to CSV
    output_csv = Path(checkpoint_path).parent / "latent_sensitivity.csv"
    df_results.to_csv(output_csv, index=False)
    print(f"\n✓ Results saved to {output_csv}")

    return df_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to best_model.pth checkpoint")
    parser.add_argument("--data-root", type=str, required=True,
                        help="Path to dataset root")
    parser.add_argument("--num-samples", type=int, default=5,
                        help="Number of test samples to evaluate")

    args = parser.parse_args()

    df_results = test_latent_sensitivity(
        args.checkpoint,
        args.data_root,
        args.num_samples,
    )
