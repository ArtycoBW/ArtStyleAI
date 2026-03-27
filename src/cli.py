import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from .dataset import (
    WikiArtDataset,
    compute_class_weights,
    create_dataloaders,
    create_splits,
    save_batch_preview,
    summarize_split,
)
from .eda import run_eda
from .model import count_trainable_parameters, get_classifier
from .prepare_wikiart import extract_wikiart_subset, export_style_samples
from .train import fine_tune_classifier, resolve_device
from .utils import plot_training_curves, set_seed

DEFAULT_STYLES = [
    "Impressionism",
    "Realism",
    "Romanticism",
    "Expressionism",
    "Post-Impressionism",
    "Cubism",
    "Art Nouveau",
]


def _print_json(payload):
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def prepare_subset_command(args):
    counts = extract_wikiart_subset(
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
        per_style_limit=args.per_style_limit,
    )
    print("Prepared subset:")
    _print_json(counts)

    if args.export_samples:
        exported = export_style_samples(
            processed_dir=args.output_dir,
            samples_dir=args.samples_dir,
        )
        print("Exported samples:")
        _print_json(exported)


def eda_command(args):
    result = run_eda(
        root_dir=args.data_dir,
        results_dir=args.results_dir,
        styles=args.styles,
        n_per_style=args.samples_per_style,
    )
    print("EDA summary:")
    _print_json(
        {
            "class_counts": result["class_counts"],
            "imbalance": result["imbalance"],
            "saved_plots": result["saved_plots"],
            "size_count": result["size_stats"].get("count", 0),
        }
    )


def preprocess_command(args):
    dataset = WikiArtDataset(args.data_dir, styles=args.styles)
    try:
        train_dataset, val_dataset, test_dataset = create_splits(dataset, seed=args.seed)
    except ValueError as exc:
        raise SystemExit(
            "Preprocess error: "
            f"{exc}. Prepare a subset with at least 3 images per style, "
            "for example `python -m src.cli prepare-subset --per-style-limit 100 --export-samples`."
        ) from exc
    train_loader, val_loader, test_loader = create_dataloaders(
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        test_dataset=test_dataset,
        batch_size=args.batch_size,
        use_weighted_sampler=not args.disable_weighted_sampler,
    )

    images, labels = next(iter(train_loader))
    preview_path = Path(args.results_dir) / "preprocessing_batch_preview.png"
    save_batch_preview(images, labels.tolist(), train_dataset.idx_to_class, str(preview_path))

    print("Preprocessing summary:")
    _print_json(
        {
            "train": summarize_split(train_dataset),
            "val": summarize_split(val_dataset),
            "test": summarize_split(test_dataset),
            "preview_path": str(preview_path),
            "batch_size": args.batch_size,
        }
    )


def train_command(args):
    set_seed(args.seed)
    dataset = WikiArtDataset(args.data_dir, styles=args.styles)
    try:
        train_dataset, val_dataset, test_dataset = create_splits(dataset, seed=args.seed)
    except ValueError as exc:
        raise SystemExit(
            "Train error: "
            f"{exc}. Prepare a subset with at least 3 images per style before training."
        ) from exc
    train_loader, val_loader, _ = create_dataloaders(
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        test_dataset=test_dataset,
        batch_size=args.batch_size,
        use_weighted_sampler=not args.disable_weighted_sampler,
    )

    class_weights = compute_class_weights(train_dataset.labels())
    device = resolve_device(args.device)
    model = get_classifier(num_classes=len(train_dataset.class_to_idx), freeze_backbone=True)

    print(
        f"Training on {device}. "
        f"Trainable params at start: {count_trainable_parameters(model)}. "
        f"Train size: {len(train_dataset)}, val size: {len(val_dataset)}."
    )

    model, history, metadata = fine_tune_classifier(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        phase1_epochs=args.phase1_epochs,
        phase2_epochs=args.phase2_epochs,
        phase1_lr=args.phase1_lr,
        phase2_lr=args.phase2_lr,
        class_weights=class_weights,
        device=device,
        save_path=args.model_path,
    )
    del model

    curves_path = Path(args.results_dir) / "training_curves.png"
    plot_training_curves(history, str(curves_path))

    print("Training summary:")
    _print_json(
        {
            "model_path": args.model_path,
            "curves_path": str(curves_path),
            "best": metadata["best"],
            "epochs": len(history["epoch"]),
        }
    )


def build_parser():
    parser = argparse.ArgumentParser(prog="python -m src.cli")
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare_parser = subparsers.add_parser("prepare-subset")
    prepare_parser.add_argument("--raw-dir", default="data/raw")
    prepare_parser.add_argument("--output-dir", default="data/processed/wikiart_subset")
    prepare_parser.add_argument("--per-style-limit", type=int, default=500)
    prepare_parser.add_argument("--samples-dir", default="data/samples")
    prepare_parser.add_argument("--export-samples", action="store_true")
    prepare_parser.set_defaults(func=prepare_subset_command)

    eda_parser = subparsers.add_parser("eda")
    eda_parser.add_argument("--data-dir", default="data/processed/wikiart_subset")
    eda_parser.add_argument("--results-dir", default="results")
    eda_parser.add_argument("--samples-per-style", type=int, default=5)
    eda_parser.add_argument("--styles", nargs="*", default=DEFAULT_STYLES)
    eda_parser.set_defaults(func=eda_command)

    preprocess_parser = subparsers.add_parser("preprocess")
    preprocess_parser.add_argument("--data-dir", default="data/processed/wikiart_subset")
    preprocess_parser.add_argument("--results-dir", default="results")
    preprocess_parser.add_argument("--batch-size", type=int, default=8)
    preprocess_parser.add_argument("--seed", type=int, default=42)
    preprocess_parser.add_argument("--styles", nargs="*", default=DEFAULT_STYLES)
    preprocess_parser.add_argument("--disable-weighted-sampler", action="store_true")
    preprocess_parser.set_defaults(func=preprocess_command)

    train_parser = subparsers.add_parser("train")
    train_parser.add_argument("--data-dir", default="data/processed/wikiart_subset")
    train_parser.add_argument("--results-dir", default="results")
    train_parser.add_argument("--model-path", default="models/classifier_best.pth")
    train_parser.add_argument("--batch-size", type=int, default=32)
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.add_argument("--device", default="auto")
    train_parser.add_argument("--phase1-epochs", type=int, default=5)
    train_parser.add_argument("--phase2-epochs", type=int, default=10)
    train_parser.add_argument("--phase1-lr", type=float, default=1e-3)
    train_parser.add_argument("--phase2-lr", type=float, default=1e-4)
    train_parser.add_argument("--styles", nargs="*", default=DEFAULT_STYLES)
    train_parser.add_argument("--disable-weighted-sampler", action="store_true")
    train_parser.set_defaults(func=train_command)

    return parser


def main(argv: Sequence[str] | None = None):
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
