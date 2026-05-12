"""
Direct test of posterior/prior distributions without relying on training logs.
"""

import torch
from pathlib import Path
from probabilisticUNet import ProbabilisticUnet3D
from dataloaderV2 import get_dataloaders
import sys


def test_posterior_prior():
    """Load model and directly inspect posterior/prior."""

    checkpoint_path = "checkpoints/lr1e-05_beta15.0_latent6/best_model.pth"
    data_root = "database/LUNDPROBE_TEST"

    if not Path(checkpoint_path).exists():
        print(f"❌ Checkpoint not found: {checkpoint_path}")
        print("Make sure you've run training first.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load model
    print(f"Loading model...")
    checkpoint = torch.load(checkpoint_path, map_location=device)

    model = ProbabilisticUnet3D(
        input_channels=1,
        num_classes=4,
        num_filters=[8, 16, 32, 64, 128],
        latent_dim=6,
        no_convs_fcomb=12,
        beta=15,
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    print("✓ Model loaded")

    # Load one test batch
    print(f"\nLoading data...")
    _, val_loader = get_dataloaders(
        root_dir=data_root,
        batch_size=1,
        num_workers=0,
        dataset_type="basePart",
        min_annotations=1,
    )

    print("Testing on first batch...\n")
    print("=" * 80)

    with torch.no_grad():
        for batch_idx, batch in enumerate(val_loader):
            if batch_idx > 0:
                break

            images = batch["image"].to(device)
            labels = batch["label"].to(device)

            # Forward pass
            model.forward(images, labels, training=False)

            # Check if posterior and prior exist
            print("Checking distributions:")
            print("-" * 80)

            if not hasattr(model, "posterior_latent_space"):
                print("❌ No posterior_latent_space attribute")
                return
            if not hasattr(model, "prior_latent_space"):
                print("❌ No prior_latent_space attribute")
                return

            posterior = model.posterior_latent_space
            prior = model.prior_latent_space

            print(f"Posterior type: {type(posterior)}")
            print(f"Prior type: {type(prior)}")

            # Try to extract distribution parameters
            print("\nPosterior attributes:")
            try:
                post_mean = posterior.base_dist.loc
                post_scale = posterior.base_dist.scale
                print(
                    f"  ✓ loc (mean): shape={post_mean.shape}, mean={post_mean.mean().item():.6f}, std={post_mean.std().item():.6f}"
                )
                print(
                    f"  ✓ scale (stddev): shape={post_scale.shape}, mean={post_scale.mean().item():.6f}"
                )
            except AttributeError as e:
                print(f"  ❌ Error accessing base_dist: {e}")
                print(f"  Available attributes: {dir(posterior)}")

            print("\nPrior attributes:")
            try:
                prior_mean = prior.base_dist.loc
                prior_scale = prior.base_dist.scale
                print(
                    f"  ✓ loc (mean): shape={prior_mean.shape}, mean={prior_mean.mean().item():.6f}, std={prior_mean.std().item():.6f}"
                )
                print(
                    f"  ✓ scale (stddev): shape={prior_scale.shape}, mean={prior_scale.mean().item():.6f}"
                )
            except AttributeError as e:
                print(f"  ❌ Error accessing base_dist: {e}")
                print(f"  Available attributes: {dir(prior)}")

            # Try KL divergence
            print("\nKL Divergence:")
            try:
                from torch.distributions import kl_divergence

                kl = kl_divergence(posterior, prior)
                print(f"  ✓ KL shape: {kl.shape}")
                print(f"  ✓ KL mean: {kl.mean().item():.6f} nats")
                print(f"  ✓ KL sum: {kl.sum().item():.6f} nats")
            except Exception as e:
                print(f"  ❌ Error computing KL: {e}")

            print("\n" + "=" * 80)
            print("DIAGNOSIS:")
            print("=" * 80)

            try:
                post_mean = posterior.base_dist.loc
                post_scale = posterior.base_dist.scale
                prior_scale = prior.base_dist.scale
                kl = kl_divergence(posterior, prior).mean()

                post_std_mean = post_scale.mean().item()
                prior_std_mean = prior_scale.mean().item()

                print(f"\nKL divergence: {kl.item():.6f} nats")
                print(f"Posterior stddev (mean): {post_std_mean:.6f}")
                print(f"Prior stddev (mean): {prior_std_mean:.6f}")
                print(f"Posterior/Prior ratio: {post_std_mean / prior_std_mean:.3f}")

                if kl.item() < 0.01:
                    print("\n⚠️  POSTERIOR COLLAPSE LIKELY!")
                    print("    KL is near zero - posterior has collapsed to prior")
                else:
                    print("\n✓ Posterior has non-trivial divergence from prior")

            except Exception as e:
                print(f"Error during diagnosis: {e}")


if __name__ == "__main__":
    test_posterior_prior()
