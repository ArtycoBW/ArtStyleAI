import csv
import json
import math
import os
from collections import OrderedDict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from PIL import Image, ImageDraw


def compute_confusion_matrix(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    num_classes: Optional[int] = None,
) -> List[List[int]]:
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    if num_classes is None:
        highest = max(list(y_true) + list(y_pred), default=-1)
        num_classes = highest + 1
    matrix = [[0 for _ in range(num_classes)] for _ in range(num_classes)]
    for true_label, pred_label in zip(y_true, y_pred):
        matrix[int(true_label)][int(pred_label)] += 1
    return matrix


def compute_classification_report(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    class_names: Sequence[str],
) -> Dict[str, object]:
    matrix = compute_confusion_matrix(y_true, y_pred, num_classes=len(class_names))
    rows: List[Dict[str, object]] = []
    precision_values: List[float] = []
    recall_values: List[float] = []
    f1_values: List[float] = []
    total_support = 0

    for class_index, class_name in enumerate(class_names):
        tp = matrix[class_index][class_index]
        fp = sum(matrix[row][class_index] for row in range(len(class_names)) if row != class_index)
        fn = sum(matrix[class_index][col] for col in range(len(class_names)) if col != class_index)
        support = sum(matrix[class_index])

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0

        rows.append(
            {
                "class_name": class_name,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": support,
            }
        )
        precision_values.append(precision)
        recall_values.append(recall)
        f1_values.append(f1)
        total_support += support

    accuracy = (
        sum(matrix[index][index] for index in range(len(class_names))) / max(len(y_true), 1)
    )

    return {
        "accuracy": accuracy,
        "macro_precision": sum(precision_values) / max(len(precision_values), 1),
        "macro_recall": sum(recall_values) / max(len(recall_values), 1),
        "macro_f1": sum(f1_values) / max(len(f1_values), 1),
        "total_support": total_support,
        "per_class": rows,
        "confusion_matrix": matrix,
    }


def save_classification_report(report: Dict[str, object], save_path: str) -> str:
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    extension = os.path.splitext(save_path)[1].lower()

    if extension == ".json":
        with open(save_path, "w", encoding="utf-8") as file:
            json.dump(report, file, ensure_ascii=False, indent=2)
        return save_path

    if extension == ".csv":
        with open(save_path, "w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=["class_name", "precision", "recall", "f1", "support"],
            )
            writer.writeheader()
            writer.writerows(report["per_class"])
        return save_path

    lines = [
        f"accuracy: {report['accuracy']:.4f}",
        f"macro_precision: {report['macro_precision']:.4f}",
        f"macro_recall: {report['macro_recall']:.4f}",
        f"macro_f1: {report['macro_f1']:.4f}",
        "",
        "per_class:",
    ]
    for row in report["per_class"]:
        lines.append(
            f"{row['class_name']}: "
            f"precision={row['precision']:.4f}, "
            f"recall={row['recall']:.4f}, "
            f"f1={row['f1']:.4f}, "
            f"support={row['support']}"
        )
    with open(save_path, "w", encoding="utf-8") as file:
        file.write("\n".join(lines))
    return save_path


def plot_confusion_matrix(
    matrix: Sequence[Sequence[int]],
    class_names: Sequence[str],
    save_path: str,
    title: str = "Confusion Matrix",
) -> str:
    import matplotlib.pyplot as plt

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 8))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax)
    ax.set_title(title)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)

    for row_index, row in enumerate(matrix):
        for col_index, value in enumerate(row):
            ax.text(col_index, row_index, str(value), ha="center", va="center", color="black")

    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def collect_predictions(model, loader, device: str = "cpu") -> Dict[str, List[object]]:
    import torch

    model = model.to(device)
    model.eval()

    true_labels: List[int] = []
    pred_labels: List[int] = []
    confidences: List[float] = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            probabilities = torch.softmax(logits, dim=1)
            predicted = probabilities.argmax(dim=1)
            confidence = probabilities.max(dim=1).values

            true_labels.extend(labels.detach().cpu().tolist())
            pred_labels.extend(predicted.detach().cpu().tolist())
            confidences.extend(confidence.detach().cpu().tolist())

    return {
        "y_true": true_labels,
        "y_pred": pred_labels,
        "confidences": confidences,
    }


def rank_misclassifications(
    items: Sequence[Dict[str, object]],
    top_k: int = 3,
) -> List[Dict[str, object]]:
    mistakes = [item for item in items if item["true_label"] != item["pred_label"]]
    mistakes.sort(key=lambda item: float(item.get("confidence", 0.0)), reverse=True)
    return mistakes[:top_k]


def create_error_gallery(
    error_items: Sequence[Dict[str, object]],
    idx_to_class: Dict[int, str],
    save_path: str,
    cell_size: Tuple[int, int] = (240, 240),
) -> str:
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    if not error_items:
        raise ValueError("error_items must not be empty")

    width, height = cell_size
    canvas = Image.new("RGB", (width * len(error_items), height), "white")
    drawer = ImageDraw.Draw(canvas)

    for index, item in enumerate(error_items):
        image = Image.open(item["image_path"]).convert("RGB")
        image.thumbnail((width - 10, height - 60))
        offset_x = index * width + (width - image.width) // 2
        offset_y = 5 + (height - 60 - image.height) // 2
        canvas.paste(image, (offset_x, offset_y))

        true_name = idx_to_class.get(int(item["true_label"]), str(item["true_label"]))
        pred_name = idx_to_class.get(int(item["pred_label"]), str(item["pred_label"]))
        confidence = float(item.get("confidence", 0.0))
        text = f"T: {true_name}\nP: {pred_name}\nconf: {confidence:.3f}"
        text_x = index * width + 8
        text_y = height - 52
        drawer.multiline_text((text_x, text_y), text, fill="black", spacing=3)

    canvas.save(save_path)
    return save_path


def _grayscale_values(image_path: str, size: Tuple[int, int]) -> List[float]:
    image = Image.open(image_path).convert("L").resize(size)
    return [pixel / 255.0 for pixel in image.getdata()]


def compute_ssim(
    image_a_path: str,
    image_b_path: str,
    size: Tuple[int, int] = (256, 256),
) -> float:
    values_a = _grayscale_values(image_a_path, size=size)
    values_b = _grayscale_values(image_b_path, size=size)
    if len(values_a) != len(values_b):
        raise ValueError("Images must have the same number of grayscale values")

    n = len(values_a)
    if n == 0:
        raise ValueError("Images must not be empty")

    mean_a = sum(values_a) / n
    mean_b = sum(values_b) / n
    var_a = sum((value - mean_a) ** 2 for value in values_a) / n
    var_b = sum((value - mean_b) ** 2 for value in values_b) / n
    cov = sum((a - mean_a) * (b - mean_b) for a, b in zip(values_a, values_b)) / n

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    numerator = (2 * mean_a * mean_b + c1) * (2 * cov + c2)
    denominator = (mean_a ** 2 + mean_b ** 2 + c1) * (var_a + var_b + c2)
    if denominator == 0:
        return 1.0
    return numerator / denominator


def evaluate_nst_results(
    content_stylized_pairs: Sequence[Tuple[str, str]],
    size: Tuple[int, int] = (256, 256),
) -> List[Dict[str, object]]:
    results = []
    for content_path, stylized_path in content_stylized_pairs:
        ssim_value = compute_ssim(content_path, stylized_path, size=size)
        results.append(
            {
                "content_path": content_path,
                "stylized_path": stylized_path,
                "ssim": ssim_value,
            }
        )
    return results


def create_nst_gallery(
    image_paths: Sequence[str],
    save_path: str,
    titles: Optional[Sequence[str]] = None,
    columns: int = 4,
    cell_size: Tuple[int, int] = (220, 220),
) -> str:
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    if not image_paths:
        raise ValueError("image_paths must not be empty")

    columns = max(1, columns)
    rows = math.ceil(len(image_paths) / columns)
    cell_width, cell_height = cell_size
    title_height = 30 if titles else 0
    canvas = Image.new(
        "RGB",
        (columns * cell_width, rows * (cell_height + title_height)),
        "white",
    )
    drawer = ImageDraw.Draw(canvas)

    for index, image_path in enumerate(image_paths):
        row = index // columns
        col = index % columns
        image = Image.open(image_path).convert("RGB")
        image.thumbnail((cell_width - 10, cell_height - 10))

        origin_x = col * cell_width
        origin_y = row * (cell_height + title_height)
        offset_x = origin_x + (cell_width - image.width) // 2
        offset_y = origin_y + title_height + (cell_height - image.height) // 2
        canvas.paste(image, (offset_x, offset_y))

        if titles and index < len(titles):
            drawer.text((origin_x + 8, origin_y + 8), titles[index], fill="black")

    canvas.save(save_path)
    return save_path


def summarize_classifier_evaluation(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    class_names: Sequence[str],
    report_path: str,
    confusion_matrix_path: str,
) -> Dict[str, object]:
    report = compute_classification_report(y_true, y_pred, class_names)
    save_classification_report(report, report_path)
    plot_confusion_matrix(report["confusion_matrix"], class_names, confusion_matrix_path)
    return report
