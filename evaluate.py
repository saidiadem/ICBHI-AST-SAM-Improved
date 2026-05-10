"""
Evaluate a trained AST checkpoint on the official ICBHI 2017 test split.

Generates:
    * Sensitivity / Specificity / ICBHI Score (official binary protocol).
    * 4-class confusion matrix (PNG).
    * t-SNE visualisation of pooled AST embeddings (PNG).
    * Optional Test-Time Augmentation (TTA): average logits over the original
      test sample and several waveform-augmented versions.

Usage:
    python evaluate.py --model_path ./checkpoints/improved_run_best.pth
"""

import argparse
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.manifold import TSNE
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import ASTFeatureExtractor

from src import (
    ASTDataset,
    CustomAST,
    WaveformAugment,
    detailed_report,
    icbhi_metrics,
)


CLASS_NAMES = ["Normal", "Crackle", "Wheeze", "Both"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate AST on ICBHI test split")
    parser.add_argument("--data_path", type=str, default="./icbhi_ast_16k_8s.npz")
    parser.add_argument("--model_path", type=str, default="./checkpoints/improved_run_best.pth")
    parser.add_argument("--output_dir", type=str, default="./results")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--use_tta", action="store_true",
                        help="Average predictions across N waveform augmentations.")
    parser.add_argument("--tta_n", type=int, default=4)
    parser.add_argument("--make_tsne", action="store_true",
                        help="Compute and save a t-SNE plot of the test embeddings.")
    return parser.parse_args()


@torch.no_grad()
def predict_logits(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    """Return logits (N, 4) and labels (N,) for the dataset behind `loader`."""
    model.eval()
    all_logits, all_labels = [], []
    for spec, labels, _device in tqdm(loader, desc="Inference", leave=False):
        spec = spec.to(device, non_blocking=True)
        logits = model(spec)
        all_logits.append(logits.cpu().numpy())
        all_labels.append(labels.numpy())
    return np.concatenate(all_logits), np.concatenate(all_labels)


@torch.no_grad()
def predict_logits_tta(model, dataset, device, batch_size: int, n_tta: int):
    """Test-Time Augmentation: average logits across `n_tta` augmented passes.

    Implementation: we enable a `WaveformAugment` on the dataset and run
    the loader `n_tta` times, then average the logits.
    """
    base_aug = WaveformAugment(noise_prob=0.6, shift_prob=0.6, gain_prob=0.6)
    dataset.train = True            # enables wave_aug
    dataset.wave_aug = base_aug

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    logits_runs = []

    # Run once on the clean signals first.
    dataset.train = False
    dataset.wave_aug = None
    clean_logits, labels = predict_logits(model, loader, device)
    logits_runs.append(clean_logits)

    # Then run n_tta times with augmentations.
    dataset.train = True
    dataset.wave_aug = base_aug
    for k in range(n_tta):
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        aug_logits, _ = predict_logits(model, loader, device)
        logits_runs.append(aug_logits)

    averaged = np.mean(np.stack(logits_runs, axis=0), axis=0)
    return averaged, labels


@torch.no_grad()
def collect_embeddings(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    """Collect 768-D pooled embeddings from the AST encoder for t-SNE."""
    model.eval()
    feats, labels = [], []
    for spec, lbl, _device in tqdm(loader, desc="Embeddings", leave=False):
        spec = spec.to(device, non_blocking=True)
        f = model.get_features(spec).cpu().numpy()
        feats.append(f)
        labels.append(lbl.numpy())
    return np.concatenate(feats), np.concatenate(labels)


# ----------------------------------------------------------------------
# Plotting helpers
# ----------------------------------------------------------------------
def plot_confusion_matrix(cm: np.ndarray, metrics: dict, save_path: Path) -> None:
    plt.figure(figsize=(8, 7))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
        annot_kws={"size": 14, "weight": "bold"},
        cbar_kws={"label": "Number of samples"},
    )
    plt.xlabel("Predicted label", fontsize=12, fontweight="bold")
    plt.ylabel("True label", fontsize=12, fontweight="bold")
    plt.title(
        f"Confusion matrix (test set)\n"
        f"Se = {metrics['sensitivity']*100:.2f}%  "
        f"Sp = {metrics['specificity']*100:.2f}%  "
        f"Score = {metrics['score']*100:.2f}%",
        fontsize=13, fontweight="bold", pad=14,
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()


def plot_tsne(emb: np.ndarray, labels: np.ndarray, save_path: Path) -> None:
    print("[tsne] running t-SNE on", emb.shape, "...")
    tsne = TSNE(
        n_components=2, perplexity=30, init="pca",
        learning_rate="auto", random_state=42,
    )
    proj = tsne.fit_transform(emb)

    plt.figure(figsize=(8, 7))
    palette = sns.color_palette("tab10", len(CLASS_NAMES))
    for c, name in enumerate(CLASS_NAMES):
        mask = labels == c
        plt.scatter(proj[mask, 0], proj[mask, 1],
                    s=14, alpha=0.7, c=[palette[c]], label=name)
    plt.legend(fontsize=11)
    plt.title("t-SNE of AST pooled embeddings (test set)",
              fontsize=13, fontweight="bold")
    plt.xlabel("t-SNE 1"); plt.ylabel("t-SNE 2")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[setup] device = {device}")

    if not os.path.exists(args.data_path):
        raise FileNotFoundError(args.data_path)
    if not os.path.exists(args.model_path):
        raise FileNotFoundError(args.model_path)

    data = np.load(args.data_path)
    X_test = data["X_test"]
    y_test = data["y_test"]
    d_test = data["device_test"]

    feature_extractor = ASTFeatureExtractor.from_pretrained(
        "MIT/ast-finetuned-audioset-10-10-0.4593"
    )
    test_ds = ASTDataset(X_test, y_test, d_test, feature_extractor, train=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size,
                             shuffle=False, num_workers=args.num_workers)

    model = CustomAST(num_classes=4).to(device)
    state = torch.load(args.model_path, map_location=device)
    model.load_state_dict(state)
    print(f"[model] loaded weights from {args.model_path}")

    # ----- Standard inference -----
    if args.use_tta:
        print(f"[eval] TTA with n_tta={args.tta_n}")
        logits, labels = predict_logits_tta(
            model, test_ds, device, args.batch_size, args.tta_n
        )
    else:
        logits, labels = predict_logits(model, test_loader, device)

    preds = np.argmax(logits, axis=1)

    metrics = icbhi_metrics(labels, preds)
    detail = detailed_report(labels, preds)

    print()
    print("=" * 60)
    print(f"Sensitivity (Se): {metrics['sensitivity']*100:.2f}%")
    print(f"Specificity (Sp): {metrics['specificity']*100:.2f}%")
    print(f"ICBHI Score     : {metrics['score']*100:.2f}%")
    print(f"Harmonic Score  : {metrics['harmonic_score']*100:.2f}%")
    print(f"Macro F1        : {detail['macro_f1']*100:.2f}%")
    print()
    print(detail["classification_report"])
    print("=" * 60)

    plot_confusion_matrix(detail["confusion_matrix"], metrics,
                          output_dir / "confusion_matrix.png")
    print(f"[plot] saved {output_dir / 'confusion_matrix.png'}")

    if args.make_tsne:
        emb, lbl = collect_embeddings(model, test_loader, device)
        plot_tsne(emb, lbl, output_dir / "tsne.png")
        print(f"[plot] saved {output_dir / 'tsne.png'}")


if __name__ == "__main__":
    main()
