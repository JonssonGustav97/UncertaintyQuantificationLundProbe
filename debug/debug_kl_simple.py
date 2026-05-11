"""
Simple CSV reader (no pandas) to analyze KL metrics from training.
"""

import csv
import sys
from pathlib import Path

def analyze_kl_csv(csv_path):
    """Read CSV and print KL analysis without pandas."""
    csv_path = Path(csv_path)

    if not csv_path.exists():
        print(f"❌ CSV not found: {csv_path}")
        return

    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    if not rows:
        print("❌ CSV is empty")
        return

    print("="*80)
    print("KL DIVERGENCE ANALYSIS")
    print("="*80)
    print()

    print("Raw metrics from CSV:")
    print("-"*80)
    for i, row in enumerate(rows):
        epoch = row.get('epoch', 'N/A')
        kl = row.get('kl_mean', 'N/A')
        post_std = row.get('posterior_std_mean', 'N/A')
        prior_std = row.get('prior_std_mean', 'N/A')

        try:
            kl_f = float(kl)
            post_std_f = float(post_std)
            prior_std_f = float(prior_std)

            print(f"Epoch {epoch}:")
            print(f"  KL divergence: {kl_f:.6f} nats")
            print(f"  Posterior stddev: {post_std_f:.6f}")
            print(f"  Prior stddev: {prior_std_f:.6f}")

            if kl_f == 0.0:
                print(f"  ⚠️  KL is zero - posterior may not be computed")
            if post_std_f == 0.0:
                print(f"  ⚠️  Posterior stddev is zero - no posterior variance")
            print()
        except:
            print(f"Row {i}: Could not parse metrics")
            print(f"  {row}")

    print("="*80)
    print("DIAGNOSIS")
    print("="*80)

    # Check final epoch
    final_row = rows[-1]
    try:
        kl_final = float(final_row.get('kl_mean', 0))
        post_std_final = float(final_row.get('posterior_std_mean', 0))
        prior_std_final = float(final_row.get('prior_std_mean', 0))

        print(f"\nFinal Epoch Values:")
        print(f"  KL: {kl_final:.6f}")
        print(f"  Posterior Stddev: {post_std_final:.6f}")
        print(f"  Prior Stddev: {prior_std_final:.6f}")

        if kl_final == 0.0 and post_std_final == 0.0:
            print("\n⚠️  CRITICAL: Both KL and posterior stddev are zero!")
            print("    This indicates the posterior/prior statistics are not being computed.")
            print("    Check whether:")
            print("    1. The posterior is being computed during validation (forward with segm)")
            print("    2. The statistics extraction code in training.py is correct")
            print("    3. There's a shape mismatch in the posterior distribution")
    except ValueError as e:
        print(f"Error parsing metrics: {e}")

if __name__ == "__main__":
    csv_path = sys.argv[1] if len(sys.argv) > 1 else \
               "checkpoints/lr1e-05_beta15.0_latent6/lr1e-05_beta15.0_latent6_metrics.csv"

    analyze_kl_csv(csv_path)
