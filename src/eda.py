import os
from collections import OrderedDict
from statistics import median
from typing import Dict, List, Optional, Sequence, Tuple

from PIL import Image, UnidentifiedImageError

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def _require_matplotlib():
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "matplotlib is required for plotting. Install dependencies from requirements.txt"
        ) from exc
    return plt


def _style_dir(root_dir: str, style: str) -> str:
    return os.path.join(root_dir, style)


def _is_image(filename: str) -> bool:
    return filename.lower().endswith(IMAGE_EXTENSIONS)


def _list_styles(root_dir: str, styles: Optional[Sequence[str]] = None) -> List[str]:
    if styles:
        return list(styles)
    if not os.path.isdir(root_dir):
        return []
    discovered = [
        d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))
    ]
    return sorted(discovered)


def _collect_paths_for_style(root_dir: str, style: str) -> List[str]:
    style_root = _style_dir(root_dir, style)
    if not os.path.isdir(style_root):
        return []
    images = []
    for fname in sorted(os.listdir(style_root)):
        fpath = os.path.join(style_root, fname)
        if os.path.isfile(fpath) and _is_image(fname):
            images.append(fpath)
    return images


def collect_style_paths(
    root_dir: str,
    styles: Optional[Sequence[str]] = None,
) -> "OrderedDict[str, List[str]]":
    discovered = _list_styles(root_dir, styles)
    result: "OrderedDict[str, List[str]]" = OrderedDict()
    for style in discovered:
        result[style] = _collect_paths_for_style(root_dir, style)
    return result


def count_images_by_style(
    root_dir: str,
    styles: Optional[Sequence[str]] = None,
) -> Dict[str, int]:
    style_paths = collect_style_paths(root_dir, styles)
    return OrderedDict((style, len(paths)) for style, paths in style_paths.items())


def analyze_image_sizes(
    root_dir: str,
    styles: Optional[Sequence[str]] = None,
) -> Dict[str, object]:
    style_paths = collect_style_paths(root_dir, styles)
    widths: List[int] = []
    heights: List[int] = []
    bad_files: List[str] = []

    for paths in style_paths.values():
        for path in paths:
            try:
                with Image.open(path) as image:
                    width, height = image.size
                widths.append(int(width))
                heights.append(int(height))
            except (UnidentifiedImageError, OSError):
                bad_files.append(path)

    total = len(widths)
    if total == 0:
        summary = {
            "count": 0,
            "widths": widths,
            "heights": heights,
            "bad_files": bad_files,
        }
        return summary

    summary = {
        "count": total,
        "widths": widths,
        "heights": heights,
        "width_min": min(widths),
        "width_max": max(widths),
        "width_median": float(median(widths)),
        "height_min": min(heights),
        "height_max": max(heights),
        "height_median": float(median(heights)),
        "bad_files": bad_files,
    }
    return summary


def suggest_imbalance_strategy(
    class_counts: Dict[str, int],
    severe_ratio_threshold: float = 2.5,
) -> Dict[str, object]:
    non_zero = [count for count in class_counts.values() if count > 0]
    if not non_zero:
        return {
            "is_imbalanced": False,
            "imbalance_ratio": 1.0,
            "strategy": "dataset_empty",
            "recommendations": ["Добавить изображения в data/raw по выбранным стилям"],
        }

    min_count = min(non_zero)
    max_count = max(non_zero)
    ratio = max_count / min_count
    is_imbalanced = ratio >= severe_ratio_threshold

    recommendations = []
    if is_imbalanced:
        recommendations.append("Использовать WeightedRandomSampler в train DataLoader")
        recommendations.append("Проверить class_weight в CrossEntropyLoss")
        recommendations.append("Отслеживать macro F1 и метрики по классам")
    else:
        recommendations.append("Дополнительно контролировать метрики по классам")
        recommendations.append("Сохранить WeightedRandomSampler как fallback")

    return {
        "is_imbalanced": is_imbalanced,
        "imbalance_ratio": ratio,
        "min_class_count": min_count,
        "max_class_count": max_count,
        "strategy": "weighted_sampling_and_class_weights"
        if is_imbalanced
        else "monitoring_with_optional_weighted_sampling",
        "recommendations": recommendations,
    }


def plot_class_distribution(
    class_counts: Dict[str, int],
    save_path: str,
    title: str = "Class Distribution",
) -> str:
    plt = _require_matplotlib()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    labels = list(class_counts.keys())
    values = list(class_counts.values())

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(labels, values)
    ax.set_title(title)
    ax.set_xlabel("Style")
    ax.set_ylabel("Images")
    ax.tick_params(axis="x", rotation=35)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def plot_style_samples_grid(
    root_dir: str,
    styles: Sequence[str],
    save_path: str,
    n_per_style: int = 5,
) -> str:
    plt = _require_matplotlib()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

    styles = list(styles)
    if not styles:
        raise ValueError("styles must not be empty")

    fig, axes = plt.subplots(
        nrows=len(styles),
        ncols=n_per_style,
        figsize=(n_per_style * 3, max(1, len(styles)) * 3),
    )
    if len(styles) == 1:
        axes = [axes]

    for row_idx, style in enumerate(styles):
        style_images = _collect_paths_for_style(root_dir, style)[:n_per_style]
        for col_idx in range(n_per_style):
            axis = axes[row_idx][col_idx] if len(styles) > 1 else axes[0][col_idx]
            if col_idx < len(style_images):
                with Image.open(style_images[col_idx]) as image:
                    axis.imshow(image.convert("RGB"))
            axis.axis("off")
            if col_idx == 0:
                axis.set_ylabel(style, fontsize=10)

    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def plot_image_size_histograms(
    widths: Sequence[int],
    heights: Sequence[int],
    save_path: str,
    bins: int = 30,
) -> str:
    plt = _require_matplotlib()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(list(widths), bins=bins)
    axes[0].set_title("Width Distribution")
    axes[0].set_xlabel("Pixels")
    axes[0].set_ylabel("Count")

    axes[1].hist(list(heights), bins=bins)
    axes[1].set_title("Height Distribution")
    axes[1].set_xlabel("Pixels")
    axes[1].set_ylabel("Count")

    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def run_eda(
    root_dir: str,
    results_dir: str = "results",
    styles: Optional[Sequence[str]] = None,
    n_per_style: int = 5,
) -> Dict[str, object]:
    class_counts = count_images_by_style(root_dir, styles=styles)
    size_stats = analyze_image_sizes(root_dir, styles=styles)
    imbalance = suggest_imbalance_strategy(class_counts)

    output = {
        "class_counts": class_counts,
        "size_stats": size_stats,
        "imbalance": imbalance,
        "saved_plots": {},
    }

    class_plot = os.path.join(results_dir, "class_distribution.png")
    output["saved_plots"]["class_distribution"] = plot_class_distribution(
        class_counts=class_counts,
        save_path=class_plot,
        title="WikiArt Style Distribution",
    )

    style_list = list(class_counts.keys())
    sample_plot = os.path.join(results_dir, "style_samples.png")
    output["saved_plots"]["style_samples"] = plot_style_samples_grid(
        root_dir=root_dir,
        styles=style_list,
        save_path=sample_plot,
        n_per_style=n_per_style,
    )

    size_plot = os.path.join(results_dir, "image_size_distribution.png")
    output["saved_plots"]["image_sizes"] = plot_image_size_histograms(
        widths=size_stats["widths"],
        heights=size_stats["heights"],
        save_path=size_plot,
    )

    return output
