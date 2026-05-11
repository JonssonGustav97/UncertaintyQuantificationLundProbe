"""
Debug script: Monitor KL divergence and posterior/prior statistics to detect latent collapse.

Usage:
    python debug_kl_monitoring.py --metrics-csv <path_to_metrics.csv>

This script reads the metrics CSV from a training run and generates plots showing:
1. KL divergence over epochs
2. Posterior mean magnitude over epochs
3. Posterior standard deviation over epochs
4. Prior standard deviation over epochs
5. Posterior vs. Prior standard deviation comparison

A collapsed posterior shows:
- KL → 0 in early epochs
- Posterior stddev → 0 (collapses to prior)
- Posterior stddev ≈ Prior stddev (indistinguishable)
"""

import argparse
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path


def plot_kl_curves(metrics_path, output_dir=None):
    """
    Load metrics CSV and plot KL divergence and posterior/prior statistics.

    Args:
        metrics_path: Path to metrics CSV file from training
        output_dir: Directory to save plots. Defaults to same dir as metrics_path
    """
    # Read CSV
    df = pd.read_csv(metrics_path)

    if output_dir is None:
        output_dir = Path(metrics_path).parent
    else:
        output_dir = Path(output_dir)

    output_dir.mkdir(exist_ok=True, parents=True)

    # Create figure with subplots
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle(f"Latent Collapse Diagnostics\n{Path(metrics_path).name}", fontsize=14)

    # Plot 1: KL Divergence
    ax = axes[0, 0]
    ax.plot(df['epoch'], df['kl_mean'], 'b-', linewidth=2, label='KL divergence')
    ax.axhline(y=0.1, color='r', linestyle='--', label='Healthy threshold (0.1 nats)')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('KL Divergence (nats)')
    ax.set_title('KL Divergence Over Training')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot 2: Posterior Mean Magnitude
    ax = axes[0, 1]
    ax.plot(df['epoch'], df['posterior_mean_mag'], 'g-', linewidth=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Magnitude')
    ax.set_title('Posterior Mean Magnitude')
    ax.grid(True, alpha=0.3)

    # Plot 3: Posterior Stddev
    ax = axes[0, 2]
    ax.plot(df['epoch'], df['posterior_std_mean'], 'b-', linewidth=2, label='Posterior stddev')
    ax.plot(df['epoch'], df['prior_std_mean'], 'r--', linewidth=2, label='Prior stddev')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Stddev')
    ax.set_title('Posterior vs. Prior Standard Deviation')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot 4: KL vs Reconstruction Loss
    ax = axes[1, 0]
    ax_loss = ax.twinx()
    line1 = ax.plot(df['epoch'], df['kl_mean'], 'b-', linewidth=2, label='KL')
    line2 = ax_loss.plot(df['epoch'], df['val_loss'], 'r-', linewidth=2, label='Val Loss')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('KL Divergence', color='b')
    ax_loss.set_ylabel('Validation Loss', color='r')
    ax.set_title('KL vs. Validation Loss')
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax.legend(lines, labels, loc='upper right')
    ax.grid(True, alpha=0.3)

    # Plot 5: Posterior Stddev Ratio
    ax = axes[1, 1]
    ratio = df['posterior_std_mean'] / (df['prior_std_mean'] + 1e-8)
    ax.plot(df['epoch'], ratio, 'purple', linewidth=2)
    ax.axhline(y=1.0, color='k', linestyle='--', label='Equal to prior')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Ratio (Posterior / Prior)')
    ax.set_title('Posterior/Prior Stddev Ratio')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot 6: Summary Statistics Table
    ax = axes[1, 2]
    ax.axis('off')

    # Compute summary stats
    final_kl = df['kl_mean'].iloc[-1]
    final_post_std = df['posterior_std_mean'].iloc[-1]
    final_prior_std = df['prior_std_mean'].iloc[-1]
    min_kl = df['kl_mean'].min()
    min_kl_epoch = df.loc[df['kl_mean'].idxmin(), 'epoch']

    summary_text = f"""SUMMARY STATISTICS (Final Epoch {int(df['epoch'].iloc[-1])})

KL Divergence:
  Final: {final_kl:.6f} nats
  Min: {min_kl:.6f} (epoch {int(min_kl_epoch)})
  Status: {'⚠️ COLLAPSED' if final_kl < 0.1 else '✓ Healthy'}

Posterior Stddev:
  Final: {final_post_std:.6f}
  Status: {'⚠️ NEAR ZERO' if final_post_std < 0.01 else '✓ Non-zero'}

Prior Stddev:
  Final: {final_prior_std:.6f}

Posterior/Prior Ratio:
  Final: {final_post_std/final_prior_std:.3f}
  Status: {'⚠️ COLLAPSED to prior' if final_post_std/final_prior_std < 0.1 else '✓ Distinct'}

DIAGNOSIS:
{'⚠️ POSTERIOR COLLAPSE DETECTED' if final_kl < 0.1 else '✓ No obvious collapse'}
"""

    ax.text(0.1, 0.5, summary_text, fontsize=10, family='monospace',
            verticalalignment='center', transform=ax.transAxes)

    # Save figure
    plot_path = output_dir / "kl_monitoring.png"
    plt.tight_layout()
    plt.savefig(plot_path, dpi=100, bbox_inches='tight')
    print(f"✓ Saved plot to {plot_path}")

    # Also print statistics to console
    print("\n" + "="*60)
    print("KL DIVERGENCE MONITORING RESULTS")
    print("="*60)
    print(summary_text)
    print("="*60)

    # Detailed epoch-by-epoch for first 10 epochs
    print("\nDetailed progression (first 10 epochs):")
    print(df[['epoch', 'kl_mean', 'posterior_std_mean', 'prior_std_mean']].head(10).to_string(index=False))

    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics-csv", type=str, required=True,
                        help="Path to metrics CSV from training")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Directory to save plots (default: same as metrics CSV)")

    args = parser.parse_args()

    df = plot_kl_curves(args.metrics_csv, args.output_dir)

    plt.show()
