from pathlib import Path
import io
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from PIL import Image
from compressai.zoo import bmshj2018_hyperprior
from imagecorruptions import corrupt

from run_benchmark import (
    PROJECT_ROOT,
    DATA_DIR,
    calculate_psnr,
    compress_learned,
    compress_pil,
)
from seed import set_seed


TARGET_BPP = 0.50
EPSILON = 4 / 255
SEED = 42

SETTINGS_FILE = PROJECT_ROOT / "results/rate_matching/selected_settings_extended.csv"
CONSOLIDATED_FILE = PROJECT_ROOT / "results/consolidated/consolidated_robustness_results.csv"
FGSM_FILE = PROJECT_ROOT / "results/adversarial/fgsm_rate_matched_050.csv"
PGD_FILE = PROJECT_ROOT / "results/adversarial/pgd_rate_matched_050.csv"

FGSM_DIR = PROJECT_ROOT / "results/adversarial/attack_examples"
PGD_DIR = PROJECT_ROOT / "results/adversarial/pgd_examples"

OUTPUT_DIR = PROJECT_ROOT / "results/failure_gallery"
IMAGE_DIR = OUTPUT_DIR / "images"
PANEL_DIR = OUTPUT_DIR / "panels"

CODECS = ["learned", "jpeg", "jpeg2000"]


def psnr(a, b):
    return float(calculate_psnr(a, b))


def load_rgb(path):
    return np.array(Image.open(path).convert("RGB"))


def load_settings():
    df = pd.read_csv(SETTINGS_FILE)
    df = df[np.isclose(df["target_bpp"], TARGET_BPP)].copy()

    expected = {
        (image, codec)
        for image in df["image"].unique()
        for codec in CODECS
    }
    actual = set(zip(df["image"], df["codec"]))

    if len(df) != 72 or actual != expected:
        raise ValueError("Unexpected 0.50-BPP settings selection.")

    return {
        (row.image, row.codec): int(row.setting)
        for row in df.itertuples(index=False)
    }


def load_models(settings):
    qualities = sorted({
        setting
        for (image, codec), setting in settings.items()
        if codec == "learned"
    })

    models = {}
    for quality in qualities:
        print(f"Loading learned model quality={quality}...")
        model = bmshj2018_hyperprior(
            quality=int(quality),
            pretrained=True,
        ).eval()
        model.update(force=True)
        models[quality] = model

    return models


def compress(codec, setting, image, models):
    if codec == "learned":
        return compress_learned(models[int(setting)], image)

    if codec == "jpeg":
        return compress_pil(image, "JPEG", quality=int(setting))

    if codec == "jpeg2000":
        return compress_pil(
            image,
            "JPEG2000",
            quality_mode="rates",
            quality_layers=[int(setting)],
            irreversible=True,
        )

    raise ValueError(f"Unknown codec: {codec}")


def choose_corruption_cases():
    df = pd.read_csv(CONSOLIDATED_FILE)
    df = df[
        (df["condition_type"] == "corruption")
        & (df["severity"] == 5)
        & (df["codec"] == "learned")
    ]

    cases = []
    for corruption_name in [
        "gaussian_noise",
        "defocus_blur",
        "elastic_transform",
    ]:
        subset = df[df["perturbation"] == corruption_name]
        if subset.empty:
            raise ValueError(f"No results found for {corruption_name}.")

        row = subset.loc[subset["psnr_degradation_db"].idxmax()]
        cases.append({
            "case": corruption_name,
            "kind": "corruption",
            "image": row["image"],
            "corruption": corruption_name,
            "severity": 5,
            "epsilon": None,
            "attack": None,
            "measured_learned_degradation_db": float(
                row["psnr_degradation_db"]
            ),
        })

    return cases


def choose_attack_case(csv_path, attack_name):
    df = pd.read_csv(csv_path)
    df = df[
        (df["attack"].str.upper() == attack_name)
        & np.isclose(df["epsilon"], EPSILON)
        & np.isclose(df["target_bpp"], TARGET_BPP)
    ]

    pivot = df.pivot_table(
        index="image",
        columns=["codec", "condition"],
        values="psnr_vs_clean",
        aggfunc="first",
    )

    required = [
        (codec, condition)
        for codec in CODECS
        for condition in ["clean", "adversarial"]
    ]
    if any(column not in pivot.columns for column in required):
        raise ValueError(f"Incomplete {attack_name} results.")

    learned_degradation = (
        pivot[("learned", "clean")]
        - pivot[("learned", "adversarial")]
    )

    image_name = learned_degradation.idxmax()

    return {
        "case": attack_name.lower(),
        "kind": "adversarial",
        "image": image_name,
        "corruption": None,
        "severity": None,
        "epsilon": EPSILON,
        "attack": attack_name.upper(),
        "measured_learned_degradation_db": float(
            learned_degradation.loc[image_name]
        ),
    }


def make_perturbed_input(case, clean):
    if case["kind"] == "corruption":
        set_seed(SEED)
        result = corrupt(
            clean,
            corruption_name=case["corruption"],
            severity=case["severity"],
        )
        return np.uint8(np.clip(result, 0, 255))

    attack_dir = FGSM_DIR if case["attack"] == "FGSM" else PGD_DIR
    path = (
        attack_dir
        / f'{case["image"]}_{case["attack"].lower()}_eps4.png'
    )
    if not path.exists():
        raise FileNotFoundError(path)

    metadata_path = path.with_suffix(".json")
    if not metadata_path.exists():
        raise FileNotFoundError(metadata_path)

    metadata = json.loads(metadata_path.read_text())
    if metadata.get("attack") != case["attack"]:
        raise ValueError(f"Attack metadata mismatch: {metadata_path}")
    if not np.isclose(metadata.get("epsilon", -1), EPSILON):
        raise ValueError(f"Unexpected epsilon in {metadata_path}")

    return load_rgb(path)


def save_panel(case, clean, perturbed, reconstructions, metrics):
    name = case["case"]
    paths = {
        "original": IMAGE_DIR / f"{name}_original.png",
        "input": IMAGE_DIR / f"{name}_perturbed_input.png",
    }

    Image.fromarray(clean).save(paths["original"])
    Image.fromarray(perturbed).save(paths["input"])

    for codec, reconstructed in reconstructions.items():
        path = IMAGE_DIR / f"{name}_{codec}.png"
        Image.fromarray(reconstructed).save(path)
        paths[codec] = path

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    display_items = [
        ("Original", clean),
        ("Corrupted / adversarial input", perturbed),
        ("Learned compression", reconstructions["learned"]),
        ("JPEG", reconstructions["jpeg"]),
        ("JPEG2000", reconstructions["jpeg2000"]),
    ]

    for ax, (title, image) in zip(axes.flat[:5], display_items):
        ax.imshow(image)
        ax.set_title(title, fontsize=11)
        ax.axis("off")

    summary_ax = axes.flat[5]
    summary_ax.axis("off")

    lines = [
        f"Image: {case['image']}",
        f"Case: {case['case']}",
        f"Target bitrate: {TARGET_BPP:.2f} BPP",
        "",
        "Codec results:",
    ]

    for codec in CODECS:
        m = metrics[codec]
        lines.extend([
            f"{codec}:",
            f"  selected setting = {m['setting']}",
            f"  actual BPP = {m['bpp']:.4f}",
            f"  clean BPP = {m['clean_bpp']:.4f}",
            f"  BPP change = {m['bpp_change_percent']:+.2f}%",
            f"  PSNR vs clean = {m['psnr_vs_clean']:.3f} dB",
            f"  PSNR vs input = {m['psnr_vs_input']:.3f} dB",
            f"  PSNR degradation = {m['psnr_degradation_db']:.3f} dB",
            "",
        ])

    summary_ax.text(
        0.02, 0.98, "\n".join(lines),
        va="top", ha="left", fontsize=9,
        family="monospace",
    )

    fig.suptitle(
        f"Failure case: {case['case']} — {case['image']}",
        fontsize=14,
    )
    fig.tight_layout()
    fig.savefig(PANEL_DIR / f"{name}_comparison.png", dpi=180)
    plt.close(fig)

    return paths


def main():
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    PANEL_DIR.mkdir(parents=True, exist_ok=True)

    for path in [
        SETTINGS_FILE,
        CONSOLIDATED_FILE,
        FGSM_FILE,
        PGD_FILE,
    ]:
        if not path.exists():
            raise FileNotFoundError(path)

    settings = load_settings()
    models = load_models(settings)

    cases = choose_corruption_cases()
    cases.append(choose_attack_case(FGSM_FILE, "FGSM"))
    cases.append(choose_attack_case(PGD_FILE, "PGD"))

    all_metrics = []
    case_manifest = []

    for case in cases:
        image_name = case["image"]
        print(f"\nGenerating gallery case: {case['case']} ({image_name})")

        clean_path = DATA_DIR / f"{image_name}.png"
        clean = load_rgb(clean_path)
        perturbed = make_perturbed_input(case, clean)

        if clean.shape != perturbed.shape:
            raise ValueError(f"Image dimensions differ for {case['case']}.")

        reconstructions = {}
        metrics = {}

        for codec in CODECS:
            setting = settings[(image_name, codec)]

            clean_reconstruction, clean_bpp = compress(
                codec, setting, clean, models
            )
            reconstructed, bpp = compress(
                codec, setting, perturbed, models
            )

            clean_baseline_psnr = psnr(clean, clean_reconstruction)
            condition_psnr = psnr(clean, reconstructed)

            metrics[codec] = {
                "setting": setting,
                "bpp": float(bpp),
                "clean_bpp": float(clean_bpp),
                "psnr_vs_clean": condition_psnr,
                "psnr_vs_input": psnr(perturbed, reconstructed),
                "psnr_degradation_db": (
                    clean_baseline_psnr - condition_psnr
                ),
                "bpp_change_percent": (
                    (bpp - clean_bpp) / clean_bpp * 100
                ),
            }
            reconstructions[codec] = reconstructed

            all_metrics.append({
                "case": case["case"],
                "image": image_name,
                "kind": case["kind"],
                "codec": codec,
                "setting": setting,
                "target_bpp": TARGET_BPP,
                "actual_bpp": bpp,
                "clean_bpp": metrics[codec]["clean_bpp"],
                "bpp_change_percent": metrics[codec]["bpp_change_percent"],
                "psnr_vs_clean_db": metrics[codec]["psnr_vs_clean"],
                "psnr_vs_input_db": metrics[codec]["psnr_vs_input"],
                "psnr_degradation_db": metrics[codec]["psnr_degradation_db"],
                "measured_learned_degradation_db":
                    case["measured_learned_degradation_db"],
            })

            print(
                f"  {codec:10} setting={setting:>3} "
                f"BPP={bpp:.4f} "
                f"PSNR(clean)={metrics[codec]['psnr_vs_clean']:.3f} dB"
            )

        save_panel(case, clean, perturbed, reconstructions, metrics)

        case_manifest.append({
            **case,
            "target_bpp": TARGET_BPP,
            "settings": {
                codec: settings[(image_name, codec)]
                for codec in CODECS
            },
        })

    pd.DataFrame(all_metrics).to_csv(
        OUTPUT_DIR / "gallery_metrics.csv", index=False
    )

    (OUTPUT_DIR / "gallery_manifest.json").write_text(
        json.dumps(case_manifest, indent=2)
    )

    print("\n===== FAILURE GALLERY COMPLETE =====")
    print("Cases generated:", len(cases))
    print("Panels:", PANEL_DIR)
    print("Images:", IMAGE_DIR)
    print("Metrics:", OUTPUT_DIR / "gallery_metrics.csv")
    print("Manifest:", OUTPUT_DIR / "gallery_manifest.json")


if __name__ == "__main__":
    main()
