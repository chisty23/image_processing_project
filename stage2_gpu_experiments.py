"""Stage 2 (GPU-Ready): Controlled DenseNet121 Experiments & IEEE Evaluation."""

from __future__ import annotations

import json
import os
from typing import Dict, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import confusion_matrix, roc_curve

from preprocessing import (
    CLASS_NAMES,
    SEED,
    apply_custom_preprocessing,
    compute_classification_metrics,
    dataframe_to_markdown,
    set_seed,
)

# Single configurable dataset path & experiment hyperparameters
DATA_DIR = "./chest_xray"
OUTPUT_DIR = "outputs"
PLOTS_DIR = os.path.join(OUTPUT_DIR, "plots")

IMG_SIZE = (224, 224)
BATCH_SIZE = 16
PHASE1_EPOCHS = 8
PHASE1_LR = 1e-4
PHASE2_EPOCHS = 5
PHASE2_LR = 1e-5
UNFREEZE_LAST_N = 50
PATIENCE = 3


def _preprocess_batch_np(images: np.ndarray) -> np.ndarray:
    """Apply the 3-stage uint8 filter pipeline across a batch of images."""
    uint8_batch = np.clip(images, 0, 255).astype(np.uint8)
    processed = [apply_custom_preprocessing(img) for img in uint8_batch]
    return np.stack(processed, axis=0).astype(np.float32)


def _apply_pipeline_tf(images: tf.Tensor, labels: tf.Tensor, use_custom_filter: bool):
    """Map a batch through optional custom filtering and DenseNet normalization."""
    if use_custom_filter:
        images = tf.numpy_function(_preprocess_batch_np, [images], tf.float32)
        images.set_shape([None, IMG_SIZE[0], IMG_SIZE[1], 3])
    images = tf.keras.applications.densenet.preprocess_input(images)
    return images, labels


def build_datasets(
    data_dir: str,
    use_custom_filter: bool,
) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset, list[str]]:
    """Load train/val/test splits identically, toggling only custom preprocessing."""
    common_kwargs = {
        "labels": "inferred",
        "label_mode": "binary",
        "class_names": list(CLASS_NAMES),
        "color_mode": "rgb",
        "batch_size": BATCH_SIZE,
        "image_size": IMG_SIZE,
    }
    train_raw = tf.keras.utils.image_dataset_from_directory(
        os.path.join(data_dir, "train"), shuffle=True, seed=SEED, **common_kwargs
    )
    val_raw = tf.keras.utils.image_dataset_from_directory(
        os.path.join(data_dir, "val"), shuffle=False, **common_kwargs
    )
    test_raw = tf.keras.utils.image_dataset_from_directory(
        os.path.join(data_dir, "test"), shuffle=False, **common_kwargs
    )
    test_file_paths = list(test_raw.file_paths)

    autotune = tf.data.AUTOTUNE
    train_ds = train_raw.map(
        lambda x, y: _apply_pipeline_tf(x, y, use_custom_filter),
        num_parallel_calls=autotune,
    ).prefetch(autotune)
    val_ds = val_raw.map(
        lambda x, y: _apply_pipeline_tf(x, y, use_custom_filter),
        num_parallel_calls=autotune,
    ).prefetch(autotune)
    test_ds = test_raw.map(
        lambda x, y: _apply_pipeline_tf(x, y, use_custom_filter),
        num_parallel_calls=autotune,
    ).prefetch(autotune)
    return train_ds, val_ds, test_ds, test_file_paths


def build_densenet_model() -> Tuple[tf.keras.Model, tf.keras.Model]:
    """Create DenseNet121 feature extractor with a binary classification head."""
    base_model = tf.keras.applications.DenseNet121(
        weights="imagenet",
        include_top=False,
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
    x = base_model(inputs)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    model = tf.keras.Model(inputs, outputs)
    return model, base_model


def train_two_phase(
    model: tf.keras.Model,
    base_model: tf.keras.Model,
    train_ds: tf.data.Dataset,
    val_ds: tf.data.Dataset,
    exp_label: str,
) -> Dict[str, object]:
    """Run Phase 1 (frozen backbone) followed by Phase 2 (last 50 layers unfrozen)."""
    loss_fn = tf.keras.losses.BinaryCrossentropy()

    print(f"\n--- {exp_label}: Phase 1 (Feature Extraction, lr={PHASE1_LR}) ---")
    base_model.trainable = False
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=PHASE1_LR),
        loss=loss_fn,
        metrics=["accuracy"],
    )
    early_stop_p1 = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=PATIENCE, restore_best_weights=True
    )
    hist1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=PHASE1_EPOCHS,
        callbacks=[early_stop_p1],
        verbose=1,
    )

    print(
        f"\n--- {exp_label}: Phase 2 (Fine-Tuning last {UNFREEZE_LAST_N} layers, lr={PHASE2_LR}) ---"
    )
    base_model.trainable = True
    for layer in base_model.layers[:-UNFREEZE_LAST_N]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=PHASE2_LR),
        loss=loss_fn,
        metrics=["accuracy"],
    )
    early_stop_p2 = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=PATIENCE, restore_best_weights=True
    )
    hist2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=PHASE2_EPOCHS,
        callbacks=[early_stop_p2],
        verbose=1,
    )

    combined = {
        key: hist1.history[key] + hist2.history[key]
        for key in ("accuracy", "val_accuracy", "loss", "val_loss")
    }
    combined["phase1_epochs"] = len(hist1.history["loss"])
    return combined


def run_experiment(exp_label: str, use_custom_filter: bool) -> Dict[str, object]:
    """Reset session and seed, build pipeline + model, train, and evaluate on test."""
    tf.keras.backend.clear_session()
    set_seed(SEED, use_tensorflow=True)

    train_ds, val_ds, test_ds, test_paths = build_datasets(DATA_DIR, use_custom_filter)
    model, base_model = build_densenet_model()
    history = train_two_phase(model, base_model, train_ds, val_ds, exp_label)

    y_true = np.concatenate([y.numpy() for _, y in test_ds], axis=0).ravel().astype(int)
    y_prob = model.predict(test_ds, verbose=0).ravel()
    metrics = compute_classification_metrics(y_true, y_prob, threshold=0.5)

    print(f"\n[{exp_label}] Test Metrics:")
    for key in (
        "Accuracy",
        "Precision",
        "Recall (Sensitivity)",
        "Specificity",
        "F1-Score",
        "ROC-AUC",
    ):
        print(f"  {key:<22}: {metrics[key]:.4f}")

    return {
        "label": exp_label,
        "history": history,
        "y_true": y_true,
        "y_prob": y_prob,
        "metrics": metrics,
        "test_paths": test_paths,
    }


def save_comparison_table(exp1: Dict[str, object], exp2: Dict[str, object]) -> pd.DataFrame:
    """Save side-by-side metric comparison CSV and print a Markdown table."""
    metric_keys = [
        "Accuracy",
        "Precision",
        "Recall (Sensitivity)",
        "Specificity",
        "F1-Score",
        "ROC-AUC",
    ]
    rows = []
    for key in metric_keys:
        v1 = exp1["metrics"][key]
        v2 = exp2["metrics"][key]
        rows.append(
            {
                "Metric": key,
                "Exp 1 (Raw Images)": round(v1, 4),
                "Exp 2 (3-Stage Preprocessed)": round(v2, 4),
                "Difference (Exp2 - Exp1)": round(v2 - v1, 4),
            }
        )
    df = pd.DataFrame(rows)
    csv_path = os.path.join(OUTPUT_DIR, "results_comparison.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nSaved metrics comparison -> {csv_path}\n")
    print(dataframe_to_markdown(df))
    return df


def plot_training_curves(exp1: Dict[str, object], exp2: Dict[str, object], save_path: str) -> None:
    """Plot combined Phase 1 + Phase 2 accuracy and loss curves for both experiments."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    configs = [
        (exp1, "Exp 1 (Raw)", "#1f77b4"),
        (exp2, "Exp 2 (3-Stage Filtered)", "#d62728"),
    ]

    for exp, name, color in configs:
        hist = exp["history"]
        epochs = np.arange(1, len(hist["accuracy"]) + 1)
        axes[0].plot(epochs, hist["accuracy"], color=color, linestyle="-", label=f"{name} Train")
        axes[0].plot(epochs, hist["val_accuracy"], color=color, linestyle="--", label=f"{name} Val")
        axes[1].plot(epochs, hist["loss"], color=color, linestyle="-", label=f"{name} Train")
        axes[1].plot(epochs, hist["val_loss"], color=color, linestyle="--", label=f"{name} Val")

    p1_end_1 = exp1["history"]["phase1_epochs"]
    p1_end_2 = exp2["history"]["phase1_epochs"]
    for ax, title, ylabel in zip(
        axes, ["Training & Validation Accuracy", "Training & Validation Loss"], ["Accuracy", "Loss"]
    ):
        ax.axvline(p1_end_1 + 0.5, color="#1f77b4", linestyle=":", alpha=0.6, label="Exp 1 Fine-Tune Start")
        ax.axvline(p1_end_2 + 0.5, color="#d62728", linestyle=":", alpha=0.6, label="Exp 2 Fine-Tune Start")
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices(exp1: Dict[str, object], exp2: Dict[str, object], save_path: str) -> None:
    """Plot side-by-side test confusion matrix heatmaps."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, exp, cmap in zip(axes, [exp1, exp2], ["Blues", "Greens"]):
        y_pred = (exp["y_prob"] >= 0.5).astype(int)
        cm = confusion_matrix(exp["y_true"], y_pred, labels=[0, 1])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap=cmap,
            xticklabels=CLASS_NAMES,
            yticklabels=CLASS_NAMES,
            cbar=False,
            ax=ax,
            annot_kws={"size": 13, "weight": "bold"},
        )
        ax.set_title(f"{exp['label']}\nAcc={exp['metrics']['Accuracy']:.4f}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_roc_curves(exp1: Dict[str, object], exp2: Dict[str, object], save_path: str) -> None:
    """Plot overlaid ROC curves with AUC scores."""
    fig, ax = plt.subplots(figsize=(7.5, 6))
    for exp, color in [(exp1, "#1f77b4"), (exp2, "#d62728")]:
        fpr, tpr, _ = roc_curve(exp["y_true"], exp["y_prob"])
        auc_val = exp["metrics"]["ROC-AUC"]
        ax.plot(fpr, tpr, color=color, lw=2.2, label=f"{exp['label']} (AUC = {auc_val:.4f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Random Chance (AUC = 0.5000)")
    ax.set_title("Test Set ROC Curve Comparison", fontsize=12, fontweight="bold")
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=10)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_sample_predictions(exp: Dict[str, object], save_path: str) -> None:
    """Plot a 2x4 grid of correct and misclassified test X-rays from Exp 2."""
    import cv2

    y_true = exp["y_true"]
    y_prob = exp["y_prob"]
    y_pred = (y_prob >= 0.5).astype(int)
    paths = exp["test_paths"]

    correct_idx = np.where(y_true == y_pred)[0]
    wrong_idx = np.where(y_true != y_pred)[0]

    # Pick balanced examples where possible
    selected_correct = []
    for cls in (0, 1):
        cls_hits = [i for i in correct_idx if y_true[i] == cls]
        selected_correct.extend(cls_hits[:2])
    selected_correct = selected_correct[:4]
    selected_wrong = list(wrong_idx[:4])

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    rows = [("Correct", selected_correct, "#1b7a3d"), ("Misclassified", selected_wrong, "#b81d24")]

    for r_idx, (tag, indices, title_color) in enumerate(rows):
        for c_idx in range(4):
            ax = axes[r_idx, c_idx]
            if c_idx >= len(indices):
                ax.axis("off")
                if c_idx == 0 and len(indices) == 0:
                    ax.text(0.5, 0.5, f"No {tag.lower()} samples", ha="center", va="center")
                continue
            sample_i = indices[c_idx]
            bgr = cv2.imread(paths[sample_i], cv2.IMREAD_COLOR)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            processed = apply_custom_preprocessing(rgb)
            true_lbl = CLASS_NAMES[y_true[sample_i]]
            pred_lbl = CLASS_NAMES[y_pred[sample_i]]
            prob = y_prob[sample_i]

            ax.imshow(processed)
            ax.set_title(
                f"[{tag}] True: {true_lbl}\nPred: {pred_lbl} (p={prob:.3f})",
                fontsize=9.5,
                color=title_color,
                fontweight="bold",
            )
            ax.axis("off")

    fig.suptitle(
        f"{exp['label']} — Test Set Prediction Examples",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    os.makedirs(PLOTS_DIR, exist_ok=True)
    gpus = tf.config.list_physical_devices("GPU")
    print(f"=== STAGE 2 (GPU EXPERIMENTS) | Detected GPUs: {len(gpus)} ===")

    exp1 = run_experiment("Experiment 1: Raw Images", use_custom_filter=False)
    exp2 = run_experiment("Experiment 2: 3-Stage Filtered", use_custom_filter=True)

    save_comparison_table(exp1, exp2)
    plot_training_curves(
        exp1, exp2, os.path.join(PLOTS_DIR, "training_curves_comparison.png")
    )
    plot_confusion_matrices(
        exp1, exp2, os.path.join(PLOTS_DIR, "confusion_matrices.png")
    )
    plot_roc_curves(
        exp1, exp2, os.path.join(PLOTS_DIR, "roc_curves_comparison.png")
    )
    plot_sample_predictions(
        exp2, os.path.join(PLOTS_DIR, "sample_predictions.png")
    )

    history_path = os.path.join(OUTPUT_DIR, "training_histories.json")
    with open(history_path, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "exp1_raw": exp1["history"],
                "exp2_filtered": exp2["history"],
            },
            handle,
            indent=2,
        )
    print(f"Saved all Stage 2 artifacts under '{OUTPUT_DIR}/'.")


if __name__ == "__main__":
    main()
