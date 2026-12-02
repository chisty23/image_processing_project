"""Reusable image preprocessing, dataset inspection, and evaluation helpers."""

from __future__ import annotations

import os
import random
from typing import Dict, List, Optional

import cv2
import numpy as np
import pandas as pd

SEED = 42
SPLITS = ("train", "val", "test")
CLASS_NAMES = ("NORMAL", "PNEUMONIA")
IMAGE_EXTENSIONS = (".jpeg", ".jpg", ".png")


def set_seed(seed: int = SEED, use_tensorflow: bool = False) -> None:
    """Fix random seeds across Python, NumPy, and optionally TensorFlow."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    if use_tensorflow:
        import tensorflow as tf

        tf.keras.utils.set_random_seed(seed)
        try:
            tf.config.experimental.enable_op_determinism()
        except Exception:
            pass


def _to_uint8_grayscale(img: np.ndarray) -> np.ndarray:
    """Convert an RGB, RGBA, or grayscale array to a 2D uint8 grayscale array."""
    arr = np.asarray(img)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3 and arr.shape[2] == 1:
        return arr[:, :, 0]
    if arr.ndim == 3 and arr.shape[2] == 3:
        return cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    if arr.ndim == 3 and arr.shape[2] == 4:
        return cv2.cvtColor(arr, cv2.COLOR_RGBA2GRAY)
    raise ValueError(f"Unsupported image shape for preprocessing: {arr.shape}")


def apply_preprocessing_stages(img: np.ndarray) -> Dict[str, np.ndarray]:
    """Run the 3-stage X-ray enhancement pipeline and return intermediate arrays."""
    gray = _to_uint8_grayscale(img)

    # Step 1: 3x3 median filter suppresses quantum mottle while preserving edges.
    median_img = cv2.medianBlur(gray, ksize=3)

    # Step 2: CLAHE corrects uneven exposure and enhances local lung contrast.
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    clahe_img = clahe.apply(median_img)

    # Step 3: Unsharp masking boosts subtle alveolar/interstitial markings.
    blurred = cv2.GaussianBlur(clahe_img, (5, 5), 1.0)
    unsharp_img = cv2.addWeighted(clahe_img, 1.5, blurred, -0.5, 0)

    rgb_img = cv2.cvtColor(unsharp_img, cv2.COLOR_GRAY2RGB)
    return {
        "original": gray,
        "median": median_img,
        "clahe": clahe_img,
        "unsharp": unsharp_img,
        "rgb": rgb_img,
    }


def apply_custom_preprocessing(img: np.ndarray) -> np.ndarray:
    """Apply Median (3x3) -> CLAHE -> Unsharp Masking and return uint8 RGB."""
    return apply_preprocessing_stages(img)["rgb"]


def compute_image_stats(img: np.ndarray) -> Dict[str, float]:
    """Compute mean brightness, standard deviation (contrast), and SNR (mean/std)."""
    gray = _to_uint8_grayscale(img).astype(np.float64)
    mean_brightness = float(np.mean(gray))
    std_contrast = float(np.std(gray))
    snr = float(mean_brightness / std_contrast) if std_contrast > 1e-8 else 0.0
    return {
        "mean_brightness": mean_brightness,
        "std_contrast": std_contrast,
        "snr": snr,
    }


def load_rgb_image(image_path: str) -> np.ndarray:
    """Load an image file from disk as an RGB uint8 NumPy array."""
    bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Unable to read image at: {image_path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def list_dataset_images(data_dir: str) -> Dict[str, Dict[str, List[str]]]:
    """Collect sorted image file paths grouped by split and class."""
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(
            f"Dataset directory not found: '{data_dir}'. "
            "Set DATA_DIR to the folder containing train/, val/, and test/."
        )

    image_map: Dict[str, Dict[str, List[str]]] = {}
    for split in SPLITS:
        split_dir = os.path.join(data_dir, split)
        if not os.path.isdir(split_dir):
            raise FileNotFoundError(f"Missing split directory: '{split_dir}'")
        image_map[split] = {}
        for class_name in CLASS_NAMES:
            class_dir = os.path.join(split_dir, class_name)
            if not os.path.isdir(class_dir):
                raise FileNotFoundError(f"Missing class directory: '{class_dir}'")
            files = sorted(
                os.path.join(class_dir, fname)
                for fname in os.listdir(class_dir)
                if fname.lower().endswith(IMAGE_EXTENSIONS)
            )
            image_map[split][class_name] = files
    return image_map


def summarize_dataset_counts(
    image_map: Dict[str, Dict[str, List[str]]],
) -> pd.DataFrame:
    """Return a DataFrame summarizing image counts per split and class."""
    rows = []
    for split in SPLITS:
        normal_count = len(image_map[split]["NORMAL"])
        pneumonia_count = len(image_map[split]["PNEUMONIA"])
        rows.append(
            {
                "Split": split,
                "NORMAL": normal_count,
                "PNEUMONIA": pneumonia_count,
                "Total": normal_count + pneumonia_count,
            }
        )
    df = pd.DataFrame(rows)
    totals = pd.DataFrame(
        [
            {
                "Split": "TOTAL",
                "NORMAL": int(df["NORMAL"].sum()),
                "PNEUMONIA": int(df["PNEUMONIA"].sum()),
                "Total": int(df["Total"].sum()),
            }
        ]
    )
    return pd.concat([df, totals], ignore_index=True)


def compute_class_statistics(
    image_map: Dict[str, Dict[str, List[str]]],
    split: str = "train",
    max_samples_per_class: Optional[int] = 200,
) -> pd.DataFrame:
    """Compute average brightness, contrast, and SNR per class for a dataset split."""
    rows = []
    for class_name in CLASS_NAMES:
        paths = image_map[split][class_name]
        if max_samples_per_class is not None and len(paths) > max_samples_per_class:
            indices = np.linspace(0, len(paths) - 1, max_samples_per_class, dtype=int)
            sampled_paths = [paths[i] for i in indices]
        else:
            sampled_paths = paths

        raw_stats = []
        proc_stats = []
        for path in sampled_paths:
            rgb = load_rgb_image(path)
            raw_stats.append(compute_image_stats(rgb))
            proc_stats.append(compute_image_stats(apply_custom_preprocessing(rgb)))

        raw_df = pd.DataFrame(raw_stats)
        proc_df = pd.DataFrame(proc_stats)
        rows.append(
            {
                "Class": class_name,
                "Sampled Images": len(sampled_paths),
                "Raw Mean Brightness": raw_df["mean_brightness"].mean(),
                "Raw Std (Contrast)": raw_df["std_contrast"].mean(),
                "Raw SNR": raw_df["snr"].mean(),
                "Processed Mean Brightness": proc_df["mean_brightness"].mean(),
                "Processed Std (Contrast)": proc_df["std_contrast"].mean(),
                "Processed SNR": proc_df["snr"].mean(),
            }
        )
    return pd.DataFrame(rows)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute binary classification metrics including sensitivity and specificity."""
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    y_true_arr = np.asarray(y_true).astype(int).ravel()
    y_prob_arr = np.asarray(y_prob).astype(float).ravel()
    y_pred_arr = (y_prob_arr >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true_arr, y_pred_arr, labels=[0, 1]
    ).ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    roc_auc = (
        float(roc_auc_score(y_true_arr, y_prob_arr))
        if len(np.unique(y_true_arr)) > 1
        else 0.0
    )

    return {
        "Accuracy": float(accuracy_score(y_true_arr, y_pred_arr)),
        "Precision": float(precision_score(y_true_arr, y_pred_arr, zero_division=0)),
        "Recall (Sensitivity)": float(
            recall_score(y_true_arr, y_pred_arr, zero_division=0)
        ),
        "Specificity": specificity,
        "F1-Score": float(f1_score(y_true_arr, y_pred_arr, zero_division=0)),
        "ROC-AUC": roc_auc,
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }


def dataframe_to_markdown(df: pd.DataFrame) -> str:
    """Format a DataFrame as a GitHub-flavored Markdown table without tabulate."""
    headers = [str(col) for col in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        cells = [str(row[col]) for col in df.columns]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
