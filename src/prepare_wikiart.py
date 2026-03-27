import argparse
import io
import json
import os
import shutil
from collections import OrderedDict
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional

from datasets import load_dataset
from PIL import Image

DEFAULT_STYLE_MAP = OrderedDict(
    [
        ("Impressionism", "Impressionism"),
        ("Realism", "Realism"),
        ("Romanticism", "Romanticism"),
        ("Expressionism", "Expressionism"),
        ("Post_Impressionism", "Post-Impressionism"),
        ("Cubism", "Cubism"),
        ("Art_Nouveau", "Art Nouveau"),
    ]
)


def load_style_names(raw_dir: str = "data/raw") -> List[str]:
    dataset_info_path = Path(raw_dir) / "dataset_infos.json"
    info = json.loads(dataset_info_path.read_text(encoding="utf-8"))
    dataset_meta = next(iter(info.values()))
    return list(dataset_meta["features"]["style"]["names"])


def get_parquet_files(raw_dir: str = "data/raw") -> List[str]:
    data_dir = Path(raw_dir) / "data"
    return [str(path) for path in sorted(data_dir.glob("train-*.parquet"))]


def extract_wikiart_subset(
    raw_dir: str = "data/raw",
    output_dir: str = "data/processed/wikiart_subset",
    per_style_limit: int = 500,
    style_map: Optional[Mapping[str, str]] = None,
) -> Dict[str, int]:
    selected_style_map = OrderedDict(style_map or DEFAULT_STYLE_MAP)
    style_names = load_style_names(raw_dir=raw_dir)
    parquet_files = get_parquet_files(raw_dir=raw_dir)
    dataset = load_dataset("parquet", data_files=parquet_files, split="train")

    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    counts = {target_style: 0 for target_style in selected_style_map.values()}

    for row in dataset:
        source_style = style_names[int(row["style"])]
        if source_style not in selected_style_map:
            continue

        target_style = selected_style_map[source_style]
        if counts[target_style] >= per_style_limit:
            if all(count >= per_style_limit for count in counts.values()):
                break
            continue

        image_payload = row["image"]
        image_bytes = image_payload.get("bytes")
        if not image_bytes:
            continue

        target_dir = output_root / target_style
        target_dir.mkdir(parents=True, exist_ok=True)
        output_path = target_dir / f"{counts[target_style]:05d}.jpg"

        try:
            image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            image.save(output_path, format="JPEG", quality=95)
            counts[target_style] += 1
        except Exception:
            continue

    return counts


def export_style_samples(
    processed_dir: str = "data/processed/wikiart_subset",
    samples_dir: str = "data/samples",
    styles: Optional[Iterable[str]] = None,
) -> Dict[str, Optional[str]]:
    processed_root = Path(processed_dir)
    samples_root = Path(samples_dir)
    samples_root.mkdir(parents=True, exist_ok=True)

    selected_styles = list(styles) if styles is not None else list(DEFAULT_STYLE_MAP.values())
    exported: Dict[str, Optional[str]] = {}

    for style in selected_styles:
        style_dir = processed_root / style
        if not style_dir.exists():
            exported[style] = None
            continue

        image_files = sorted(
            path for path in style_dir.iterdir() if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        if not image_files:
            exported[style] = None
            continue

        target_name = style.lower().replace(" ", "_") + ".jpg"
        target_path = samples_root / target_name
        shutil.copy2(image_files[0], target_path)
        exported[style] = str(target_path)

    return exported


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--output-dir", default="data/processed/wikiart_subset")
    parser.add_argument("--per-style-limit", type=int, default=500)
    parser.add_argument("--export-samples", action="store_true")
    args = parser.parse_args()

    counts = extract_wikiart_subset(
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
        per_style_limit=args.per_style_limit,
    )
    print("Prepared subset:")
    for style, count in counts.items():
        print(f"{style}: {count}")

    if args.export_samples:
        exported = export_style_samples(processed_dir=args.output_dir)
        print("Exported samples:")
        for style, path in exported.items():
            print(f"{style}: {path}")


if __name__ == "__main__":
    main()
