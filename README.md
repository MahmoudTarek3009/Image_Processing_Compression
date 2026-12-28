# Robustness of Learned Image Compression to Corrupted and Adversarial Inputs

CSE 681 Digital Image Processing team project (catalog project B14).

Team: Mahmoud Tarek Hamed Sedeek, Omar Mohamed Amin Emam Amer, Ahmed Abdelmotelb Ali Abdelmotelb

We test how a pretrained learned image codec (CompressAI `bmshj2018_hyperprior`) behaves on
corrupted and attacked images, and compare it with JPEG and JPEG2000 on all 24 Kodak images.
For each image, every codec's setting is chosen on the clean image to reach a target rate
(0.50, 0.75, 1.00 or 1.25 bits per pixel) and is then kept fixed when the image is corrupted
(Gaussian noise, defocus blur, elastic transformation, severity 1-5) or attacked (FGSM, PGD).
Results and discussion are in the final report.

## Repository layout

| Path | Content |
|---|---|
| `milestone 1/` | M1 proposal report (LaTeX) and bibliography |
| `milestone 2/` | M2 progress report (LaTeX) and bibliography |
| `final report/` | M3 final report (LaTeX source, PDF, bibliography) and its figures in `resources/` |
| `src/` | Python code |
| `data/kodak/` | The 24 Kodak images |
| `results/` | CSV results and figures produced by the scripts |

## Setup

Use Python 3.12 (CompressAI has no prebuilt Windows wheels for 3.13).

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

On Windows (PowerShell), use `py -3.12 -m venv .venv; .venv\Scripts\Activate.ps1` for the first line.
If the repository is in a OneDrive folder, create the environment outside it. Pretrained
CompressAI weights are downloaded on first use.

The final results were produced on an Apple Silicon Mac (Python 3.12.16, PyTorch 2.15.0,
CompressAI 1.2.8). The attack scripts use the Apple GPU (MPS) when it is available and the CPU
otherwise.

## Data

The 24 Kodak images (`kodim01.png` to `kodim24.png`) are included in `data/kodak/`.
Source: https://r0k.us/graphics/kodak/ (released by Eastman Kodak for unrestricted use).

## Run the M1 demo

```bash
python src/demo_corruptions.py
```

Prints BPP, PSNR against the corrupted input, and the rate ratio versus the clean image for the
learned codec, JPEG and JPEG2000 on one image. The image, corruptions and severities are set at
the top of the script.

## Reproduce the final results

Run every command from the repository root. The PGD and rate-matched benchmark scripts stop if
their output file already exists: delete it or pass `--output` (the benchmark script also has
`--overwrite`).

1. Fixed-setting baseline: `python src/run_benchmark.py`, then `python src/analyze_results.py`
   (`results/benchmark/`, `results/analysis/`).
2. Clean-image calibration: `python src/calibrate_rate_matching.py` and
   `python src/calibrate_rate_matching_extended.py`; stack the two CSVs into
   `results/rate_matching/calibration_combined.csv`; then `python src/select_rate_settings.py`
   (`results/rate_matching/selected_settings_extended.csv`).
3. Rate-matched corruption benchmark: `python src/run_rate_matched_benchmark.py`, then
   `python src/analyze_rate_matched_results.py` (`results/rate_matching/`).
4. FGSM and PGD at 0.50 BPP: `python src/run_full_fgsm_experiment.py` and
   `python src/run_full_pgd_experiment.py` (`results/adversarial/fgsm_rate_matched_050.csv`,
   `results/adversarial/pgd_rate_matched_050.csv`).
5. PGD steps ablation: for N in 1, 5, 10 run
   `python src/run_full_pgd_experiment.py --epsilons 0.0156862745 --iterations N --output results/ablation/pgd_iterations_N.csv`,
   then `python src/analyze_pgd_ablation.py` (`results/ablation/`). This also rewrites the
   4/255 images in `results/adversarial/pgd_examples/`, which step 7 reads.
6. FGSM versus PGD: `python src/compare_fgsm_pgd.py`, then `python src/analyze_fgsm_pgd_statistics.py`
   (`results/adversarial/fgsm_pgd_*.csv`).
7. Final tables and figures: `python src/consolidate_robustness_results.py`,
   `python src/plot_consolidated_robustness.py`, `python src/generate_failure_gallery.py`
   (`results/consolidated/`, `results/figures/`, `results/failure_gallery/`).

`src/generate_visual_examples.py` makes the M2 example images. The early single-image FGSM
scripts (`generate_adversarial.py`, `evaluate_adversarial.py`,
`evaluate_adversarial_rate_matched.py`, `plot_fgsm_results.py`) are not needed for the steps
above.

## Reproducibility

- Seed 42 (`src/seed.py`) is set before every corruption is generated. Each attack uses seed
  `42 + 100 * i + j`, where `i` is the image index (from 0) and `j` is the position of the attack
  strength in that run's list.
- Dependencies are pinned in `requirements.txt`. Results can differ slightly on other devices
  (for example the CPU instead of MPS).
- No model is trained; all codecs use pretrained weights or fixed settings.
