"""Stage 1 (CPU-Only): Dataset Exploration, Statistics & 3-Stage X-Ray Filtering."""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from preprocessing import (
    CLASS_NAMES,
    SEED,
    apply_custom_preprocessing,
    apply_preprocessing_stages,
    compute_class_statistics,
    compute_image_stats,
    list_dataset_images,
    load_rgb_image,
    set_seed,
    summarize_dataset_counts,
)

# Single configurable dataset path
DATA_DIR = "./chest_xray"
OUTPUT_DIR = "outputs"
PLOTS_DIR = os.path.join(OUTPUT_DIR, "plots")
PREVIEW_DIR = os.path.join(OUTPUT_DIR, "processed_preview")
SAMPLE_LIMIT_PER_CLASS = 200  # Set to None to scan every image in train/


def plot_dataset_histograms(
    normal_img: np.ndarray,
    pneumonia_img: np.ndarray,
    save_path: str,
) -> None:
    """Save a 2x2 figure showing sample NORMAL/PNEUMONIA X-rays and histograms."""
    samples = [
        ("NORMAL", normal_img, "#2b6cb0"),
        ("PNEUMONIA", pneumonia_img, "#c53030"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    for row, (label, img, color) in enumerate(samples):
        stats = compute_image_stats(img)
        gray = apply_preprocessing_stages(img)["original"]

        axes[row, 0].imshow(gray, cmap="gray")
        axes[row, 0].set_title(
            f"Sample {label} X-Ray\n"
            f"Mean={stats['mean_brightness']:.1f}, "
            f"Std={stats['std_contrast']:.1f}, SNR={stats['snr']:.2f}",
            fontsize=11,
            fontweight="bold",
        )
        axes[row, 0].axis("off")

        axes[row, 1].hist(gray.ravel(), bins=64, range=(0, 255), color=color, alpha=0.8)
        axes[row, 1].set_title(f"{label} Pixel Intensity Histogram", fontsize=11)
        axes[row, 1].set_xlabel("Pixel Intensity (0-255)")
        axes[row, 1].set_ylabel("Pixel Count")
        axes[row, 1].grid(alpha=0.25)

    fig.suptitle(
        "Pediatric Chest X-Ray Dataset: Sample Images & Intensity Distributions",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_filter_pipeline_comparison(
    sample_img: np.ndarray,
    sample_label: str,
    save_path: str,
) -> dict[str, dict[str, float]]:
    """Plot Original -> Median -> CLAHE -> Unsharp Masking and histograms."""
    stages = apply_preprocessing_stages(sample_img)
    ordered = [
        ("original", "Original"),
        ("median", "+ Median Filter (3x3)"),
        ("clahe", "+ CLAHE (clip=2.0, 8x8)"),
        ("unsharp", "+ Unsharp Masking"),
    ]

    stage_stats: dict[str, dict[str, float]] = {}
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))

    for col, (key, title) in enumerate(ordered):
        arr = stages[key]
        stats = compute_image_stats(arr)
        stage_stats[title] = stats

        axes[0, col].imshow(arr, cmap="gray")
        axes[0, col].set_title(
            f"{title}\nStd={stats['std_contrast']:.2f} | SNR={stats['snr']:.2f}",
            fontsize=10,
            fontweight="bold",
        )
        axes[0, col].axis("off")

        axes[1, col].hist(arr.ravel(), bins=64, range=(0, 255), color="#2d3748", alpha=0.85)
        axes[1, col].set_title(f"{title} Histogram", fontsize=10)
        axes[1, col].set_xlabel("Pixel Intensity (0-255)")
        if col == 0:
            axes[1, col].set_ylabel("Pixel Count")
        axes[1, col].grid(alpha=0.25)

    fig.suptitle(
        f"3-Stage Spatial Preprocessing Pipeline ({sample_label} Sample)",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return stage_stats


def save_processed_previews(
    image_map: dict[str, dict[str, list[str]]],
    preview_dir: str,
    n_per_class: int = 3,
) -> None:
    """Save a small set of raw vs. processed RGB previews for quick inspection."""
    import cv2

    os.makedirs(preview_dir, exist_ok=True)
    for class_name in CLASS_NAMES:
        for idx, path in enumerate(image_map["test"][class_name][:n_per_class]):
            rgb = load_rgb_image(path)
            processed_rgb = apply_custom_preprocessing(rgb)
            out_path = os.path.join(preview_dir, f"{class_name.lower()}_{idx + 1}_processed.png")
            cv2.imwrite(out_path, cv2.cvtColor(processed_rgb, cv2.COLOR_RGB2BGR))


def main() -> None:
    set_seed(SEED, use_tensorflow=False)
    os.makedirs(PLOTS_DIR, exist_ok=True)

    print("=== STAGE 1 (CPU): DATASET EXPLORATION & 3-STAGE PREPROCESSING ===")
    image_map = list_dataset_images(DATA_DIR)

    # 1. Dataset summary
    counts_df = summarize_dataset_counts(image_map)
    print("\n[1] Dataset Image Counts:")
    print(counts_df.to_string(index=False))
    counts_df.to_csv(os.path.join(OUTPUT_DIR, "dataset_counts.csv"), index=False)

    # 2. Statistical analysis across sample training images
    stats_df = compute_class_statistics(
        image_map, split="train", max_samples_per_class=SAMPLE_LIMIT_PER_CLASS
    )
    print("\n[2] Class-Wise Image Statistics (Train Sample):")
    print(stats_df.to_string(index=False))
    stats_df.to_csv(os.path.join(OUTPUT_DIR, "dataset_statistics.csv"), index=False)

    # 3. Sample dataset histograms plot
    normal_sample = load_rgb_image(image_map["train"]["NORMAL"][0])
    pneumonia_sample = load_rgb_image(image_map["train"]["PNEUMONIA"][0])
    hist_plot_path = os.path.join(PLOTS_DIR, "step2_dataset_histograms.png")
    plot_dataset_histograms(normal_sample, pneumonia_sample, hist_plot_path)
    print(f"\nSaved dataset histogram plot -> {hist_plot_path}")

    # 4. 3-stage filter pipeline visualization & before/after metrics
    comparison_path = os.path.join(PLOTS_DIR, "step4_filter_pipeline_comparison.png")
    stage_stats = plot_filter_pipeline_comparison(
        pneumonia_sample, "PNEUMONIA", comparison_path
    )
    print("\n[3] Before vs. After Pipeline Metrics (Sample PNEUMONIA X-Ray):")
    for stage_name, metrics in stage_stats.items():
        print(
            f"  {stage_name:<24} | "
            f"Mean={metrics['mean_brightness']:6.2f} | "
            f"Contrast (Std)={metrics['std_contrast']:6.2f} | "
            f"SNR={metrics['snr']:5.3f}"
        )
    print(f"Saved pipeline comparison plot -> {comparison_path}")

    # 5. Optional processed previews
    save_processed_previews(image_map, PREVIEW_DIR, n_per_class=3)
    print(f"Saved sample processed previews -> {PREVIEW_DIR}")


if __name__ == "__main__":
    main()
