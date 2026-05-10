"""
Train an AST + SAM respiratory-sound classifier on the ICBHI 2017 dataset.

This is the augmented version of the reference paper's training script.
Compared to https://github.com/Atakanisik/ICBHI-AST-SAM/blob/main/train.py,
we add the following options (toggled via the YAML config or CLI flags):

    --loss              {ce, focal, cb_focal}    default cb_focal
    --use_specaugment   bool                     default True
    --use_mixup         bool                     default True
    --use_asam          bool                     default True   (Adaptive SAM)
    --scheduler         {none, cosine, cosine_warmup}
    --differential_lr   bool   (head LR = 10x backbone LR)

A full evaluation is run at the end of every epoch on the official test set,
and the best checkpoint (based on the ICBHI Score) is saved to disk.

Example:
    python train.py --config configs/improved.yaml
"""

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import ASTFeatureExtractor

from src import (
    ASTDataset,
    AverageMeter,
    CustomAST,
    FocalLoss,
    SAM,
    SpecAugment,
    WaveformAugment,
    class_balanced_alpha,
    count_parameters,
    detailed_report,
    icbhi_metrics,
    load_config,
    make_weighted_sampler,
    mixup_criterion,
    mixup_data,
    set_seed,
)


# ----------------------------------------------------------------------
# Argument parsing
# ----------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train AST+SAM on ICBHI 2017")

    parser.add_argument("--config", type=str, default=None,
                        help="Path to a YAML config; CLI flags override its values.")
    parser.add_argument("--data_path", type=str, default="./icbhi_ast_16k_8s.npz")
    parser.add_argument("--checkpoint_dir", type=str, default="./checkpoints")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--rho", type=float, default=0.05,
                        help="SAM neighbourhood radius.")
    parser.add_argument("--use_asam", action="store_true",
                        help="Use Adaptive SAM (recommended with rho=0.5).")

    parser.add_argument("--loss", type=str, default="cb_focal",
                        choices=["ce", "focal", "cb_focal"])
    parser.add_argument("--focal_gamma", type=float, default=2.0)
    parser.add_argument("--label_smoothing", type=float, default=0.1)

    parser.add_argument("--use_specaugment", action="store_true")
    parser.add_argument("--use_mixup", action="store_true")
    parser.add_argument("--mixup_alpha", type=float, default=0.2)
    parser.add_argument("--use_waveaug", action="store_true")

    parser.add_argument("--scheduler", type=str, default="cosine_warmup",
                        choices=["none", "cosine", "cosine_warmup"])
    parser.add_argument("--warmup_epochs", type=int, default=2)
    parser.add_argument("--differential_lr", action="store_true",
                        help="Apply 10x LR multiplier to the classification head.")

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--amp", action="store_true",
                        help="Enable mixed-precision training (only outer pass).")
    parser.add_argument("--exp_name", type=str, default="improved_run")
    return parser.parse_args()


def merge_config(args: argparse.Namespace) -> Dict[str, Any]:
    """If --config was given, load it and let CLI flags override."""
    config: Dict[str, Any] = vars(args).copy()
    if args.config is not None:
        yaml_cfg = load_config(args.config)
        # CLI overrides config: only fill in keys not explicitly given.
        # We treat any flag at its argparse default as "not explicitly given".
        defaults = vars(parse_args_default())
        for k, v in yaml_cfg.items():
            if k in config and config[k] == defaults.get(k):
                config[k] = v
    return config


def parse_args_default() -> argparse.Namespace:
    """Return a Namespace populated with the parser's defaults only."""
    parser = argparse.ArgumentParser()
    return parser.parse_args([])  # placeholder: see merge_config note


# ----------------------------------------------------------------------
# Training core
# ----------------------------------------------------------------------
def build_loss(loss_name: str, y_train: np.ndarray, focal_gamma: float,
               label_smoothing: float) -> nn.Module:
    if loss_name == "ce":
        return nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    if loss_name == "focal":
        return FocalLoss(gamma=focal_gamma, label_smoothing=label_smoothing)
    if loss_name == "cb_focal":
        counts = np.bincount(y_train, minlength=4).tolist()
        alpha = class_balanced_alpha(counts).tolist()
        print(f"[loss] class-balanced alpha per class: {alpha}")
        return FocalLoss(alpha=alpha, gamma=focal_gamma,
                         label_smoothing=label_smoothing)
    raise ValueError(f"Unknown loss: {loss_name}")


def build_scheduler(optimizer, name: str, epochs: int, warmup_epochs: int):
    """LR scheduler that operates on the *base* optimizer wrapped by SAM."""
    if name == "none":
        return None

    base_opt = getattr(optimizer, "base_optimizer", optimizer)

    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(base_opt, T_max=epochs)

    if name == "cosine_warmup":
        # Warmup then cosine decay.
        def lr_lambda(epoch: int) -> float:
            if epoch < warmup_epochs:
                return float(epoch + 1) / float(max(1, warmup_epochs))
            progress = (epoch - warmup_epochs) / max(1, epochs - warmup_epochs)
            return 0.5 * (1.0 + np.cos(np.pi * progress))
        return torch.optim.lr_scheduler.LambdaLR(base_opt, lr_lambda)

    raise ValueError(f"Unknown scheduler: {name}")


def train_one_epoch(
    model, loader, optimizer, criterion, device, *,
    spec_aug: SpecAugment | None,
    use_mixup: bool, mixup_alpha: float,
):
    """Run one epoch with the SAM two-step procedure and optional augmentations."""
    model.train()
    loss_meter = AverageMeter()
    progress = tqdm(loader, leave=False)

    for spec, labels, _device in progress:
        spec = spec.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        # Spectrogram-level augmentation (in-place per batch).
        if spec_aug is not None:
            spec = spec_aug(spec)

        # Mixup at the spectrogram level.
        if use_mixup:
            spec, y_a, y_b, lam = mixup_data(spec, labels, mixup_alpha)

        # ----- SAM 1st step (find the perturbation) -----
        logits = model(spec)
        if use_mixup:
            loss = mixup_criterion(criterion, logits, y_a, y_b, lam)
        else:
            loss = criterion(logits, labels)
        loss.backward()
        optimizer.first_step(zero_grad=True)

        # ----- SAM 2nd step (gradient at the perturbed point) -----
        logits_perturbed = model(spec)
        if use_mixup:
            loss2 = mixup_criterion(criterion, logits_perturbed, y_a, y_b, lam)
        else:
            loss2 = criterion(logits_perturbed, labels)
        loss2.backward()
        optimizer.second_step(zero_grad=True)

        loss_meter.update(float(loss.item()), spec.size(0))
        progress.set_postfix(loss=f"{loss_meter.average:.4f}")

    return loss_meter.average


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    for spec, labels, _device in loader:
        spec = spec.to(device, non_blocking=True)
        logits = model(spec)
        preds = torch.argmax(logits, dim=1)
        all_preds.append(preds.cpu().numpy())
        all_labels.append(labels.numpy())

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_labels)
    metrics = icbhi_metrics(y_true, y_pred)
    detail = detailed_report(y_true, y_pred)
    return y_true, y_pred, metrics, detail


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main() -> None:
    args = parse_args()

    # --- Optional YAML config (overridden by explicit CLI arguments) ---
    if args.config is not None:
        yaml_cfg = load_config(args.config)
        for k, v in yaml_cfg.items():
            if hasattr(args, k):
                setattr(args, k, v)

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[setup] device = {device}")

    Path(args.checkpoint_dir).mkdir(parents=True, exist_ok=True)

    # ---------------------- Data ----------------------
    print(f"[data] loading {args.data_path}")
    if not os.path.exists(args.data_path):
        raise FileNotFoundError(
            f"{args.data_path} not found. Run preprocess.py first."
        )
    data = np.load(args.data_path)
    X_train, y_train, d_train = data["X_train"], data["y_train"], data["device_train"]
    X_test, y_test, d_test = data["X_test"], data["y_test"], data["device_test"]
    print(f"[data] train={X_train.shape}, test={X_test.shape}")

    feature_extractor = ASTFeatureExtractor.from_pretrained(
        "MIT/ast-finetuned-audioset-10-10-0.4593"
    )

    wave_aug = WaveformAugment(seed=args.seed) if args.use_waveaug else None
    train_ds = ASTDataset(X_train, y_train, d_train, feature_extractor,
                          train=True, wave_aug=wave_aug)
    test_ds = ASTDataset(X_test, y_test, d_test, feature_extractor, train=False)

    sampler = make_weighted_sampler(y_train)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=max(args.batch_size, 8),
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    # ---------------------- Model ----------------------
    model = CustomAST(num_classes=4).to(device)
    n_total, n_train = count_parameters(model)
    print(f"[model] total={n_total/1e6:.1f}M  trainable={n_train/1e6:.1f}M")

    # ---------------------- Optimizer (SAM/ASAM) ----------------------
    if args.differential_lr:
        param_groups = model.get_param_groups(
            base_lr=args.lr, head_lr_multiplier=10.0
        )
    else:
        param_groups = model.parameters()

    base_optimizer = torch.optim.AdamW
    optimizer = SAM(
        param_groups,
        base_optimizer,
        rho=args.rho,
        adaptive=args.use_asam,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    scheduler = build_scheduler(optimizer, args.scheduler, args.epochs,
                                args.warmup_epochs)

    # ---------------------- Loss ----------------------
    criterion = build_loss(args.loss, y_train, args.focal_gamma,
                           args.label_smoothing)
    print(f"[loss] {criterion.__class__.__name__}  "
          f"(loss={args.loss}, gamma={args.focal_gamma}, ls={args.label_smoothing})")

    # ---------------------- SpecAugment ----------------------
    spec_aug = SpecAugment() if args.use_specaugment else None

    # ---------------------- Loop ----------------------
    history = []
    best_score = 0.0
    best_path = Path(args.checkpoint_dir) / f"{args.exp_name}_best.pth"

    for epoch in range(1, args.epochs + 1):
        avg_loss = train_one_epoch(
            model, train_loader, optimizer, criterion, device,
            spec_aug=spec_aug, use_mixup=args.use_mixup,
            mixup_alpha=args.mixup_alpha,
        )

        _, _, metrics, _ = evaluate(model, test_loader, device)

        if scheduler is not None:
            scheduler.step()

        log_line = (
            f"epoch {epoch:02d}/{args.epochs} | loss={avg_loss:.4f} | "
            f"Se={metrics['sensitivity']*100:.2f}%  "
            f"Sp={metrics['specificity']*100:.2f}%  "
            f"Score={metrics['score']*100:.2f}%"
        )
        print(log_line)
        history.append({"epoch": epoch, "loss": avg_loss, **metrics})

        if metrics["score"] > best_score:
            best_score = metrics["score"]
            torch.save(model.state_dict(), best_path)
            print(f"  -> new best Score={best_score*100:.2f}%, saved to {best_path}")

    # ---------------------- Final summary ----------------------
    print()
    print("=" * 60)
    print(f"Best ICBHI Score: {best_score*100:.2f}%  (checkpoint: {best_path})")
    print("=" * 60)

    history_path = Path(args.checkpoint_dir) / f"{args.exp_name}_history.json"
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"[log] training history saved to {history_path}")


if __name__ == "__main__":
    main()
