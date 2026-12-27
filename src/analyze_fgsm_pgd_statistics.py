import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

INPUT = "results/adversarial/fgsm_pgd_paired_comparison.csv"
OUTPUT = "results/adversarial/fgsm_pgd_statistical_tests.csv"

df = pd.read_csv(INPUT)

# The paired comparison file should contain one row per image,
# epsilon, and codec.
required = {
    "image", "codec", "epsilon",
    "psnr_degradation_db_fgsm",
    "psnr_degradation_db_pgd",
}
missing = required - set(df.columns)
if missing:
    raise ValueError(f"Missing required columns: {sorted(missing)}")

rng = np.random.default_rng(42)
results = []

for (codec, epsilon), group in df.groupby(["codec", "epsilon"]):
    differences = (
        group["psnr_degradation_db_pgd"].to_numpy()
        - group["psnr_degradation_db_fgsm"].to_numpy()
    )

    differences = differences[np.isfinite(differences)]

    if len(differences) < 2:
        raise ValueError(f"Insufficient paired observations: {codec}, {epsilon}")

    # Two-sided paired Wilcoxon signed-rank test.
    test = wilcoxon(
        differences,
        alternative="two-sided",
        zero_method="wilcox",
        method="auto",
    )

    # Bootstrap confidence interval for the mean paired difference.
    bootstrap_means = np.array([
        rng.choice(differences, size=len(differences), replace=True).mean()
        for _ in range(10000)
    ])

    ci_low, ci_high = np.percentile(bootstrap_means, [2.5, 97.5])

    results.append({
        "codec": codec,
        "epsilon": epsilon,
        "n_images": len(differences),
        "mean_pgd_minus_fgsm_db": differences.mean(),
        "median_pgd_minus_fgsm_db": np.median(differences),
        "std_difference_db": differences.std(ddof=1),
        "ci95_mean_low": ci_low,
        "ci95_mean_high": ci_high,
        "wilcoxon_statistic": test.statistic,
        "p_value": test.pvalue,
        "fraction_pgd_more_degrading": np.mean(differences > 0),
    })

results_df = pd.DataFrame(results)

# Holm correction for the nine codec/epsilon comparisons.
order = np.argsort(results_df["p_value"].to_numpy())
p_values = results_df["p_value"].to_numpy()
adjusted = np.empty(len(p_values))
running_max = 0.0
m = len(p_values)

for rank, index in enumerate(order):
    corrected = min(1.0, (m - rank) * p_values[index])
    running_max = max(running_max, corrected)
    adjusted[index] = running_max

results_df["holm_adjusted_p_value"] = adjusted
results_df["significant_after_holm_0_05"] = (
    results_df["holm_adjusted_p_value"] < 0.05
)

results_df = results_df.sort_values(["codec", "epsilon"])
results_df.to_csv(OUTPUT, index=False)

print("\nPaired FGSM vs PGD statistical analysis")
print(results_df.to_string(index=False))
print(f"\nSaved: {OUTPUT}")
