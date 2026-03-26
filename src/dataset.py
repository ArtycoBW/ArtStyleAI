import os
import random
from collections import Counter, OrderedDict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

TRAIN_TRANSFORMS = transforms.Compose(
    [
        transforms.Resize((256, 256)),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ]
)

VAL_TRANSFORMS = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ]
)


def is_image_file(path: str) -> bool:
    return path.lower().endswith(IMAGE_EXTENSIONS)


def list_styles(root_dir: str, styles: Optional[Sequence[str]] = None) -> List[str]:
    if styles:
        return list(styles)
    if not os.path.isdir(root_dir):
        return []
    return sorted(
        entry
        for entry in os.listdir(root_dir)
        if os.path.isdir(os.path.join(root_dir, entry))
    )


def _list_style_files(root_dir: str, style: str) -> List[str]:
    style_dir = os.path.join(root_dir, style)
    if not os.path.isdir(style_dir):
        return []
    return sorted(
        os.path.join(style_dir, fname)
        for fname in os.listdir(style_dir)
        if os.path.isfile(os.path.join(style_dir, fname)) and is_image_file(fname)
    )


class WikiArtDataset(Dataset):
    def __init__(
        self,
        root_dir: str,
        styles: Optional[Sequence[str]] = None,
        transform=None,
        samples: Optional[Sequence[Tuple[str, int]]] = None,
        class_to_idx: Optional[Dict[str, int]] = None,
    ):
        self.root_dir = root_dir
        self.styles = list_styles(root_dir, styles)
        self.transform = transform
        self.class_to_idx = (
            dict(class_to_idx)
            if class_to_idx is not None
            else {style: idx for idx, style in enumerate(self.styles)}
        )
        self.idx_to_class = {idx: style for style, idx in self.class_to_idx.items()}
        self.samples = list(samples) if samples is not None else self._collect_samples()

    def _collect_samples(self) -> List[Tuple[str, int]]:
        gathered: List[Tuple[str, int]] = []
        for style, idx in self.class_to_idx.items():
            for file_path in _list_style_files(self.root_dir, style):
                gathered.append((file_path, idx))
        return gathered

    def labels(self) -> List[int]:
        return [label for _, label in self.samples]

    def class_counts(self) -> Dict[str, int]:
        counts = Counter(self.labels())
        ordered = OrderedDict()
        for style, idx in self.class_to_idx.items():
            ordered[style] = counts.get(idx, 0)
        return ordered

    def with_samples(
        self,
        samples: Sequence[Tuple[str, int]],
        transform=None,
    ) -> "WikiArtDataset":
        return WikiArtDataset(
            root_dir=self.root_dir,
            styles=list(self.class_to_idx.keys()),
            transform=self.transform if transform is None else transform,
            samples=samples,
            class_to_idx=self.class_to_idx,
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        image = Image.open(path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


def _split_counts(total: int, train_ratio: float, val_ratio: float) -> Tuple[int, int, int]:
    if total < 3:
        raise ValueError("Each class must contain at least 3 images for train/val/test split")

    train_count = int(total * train_ratio)
    val_count = int(total * val_ratio)
    test_count = total - train_count - val_count

    if train_count < 1:
        train_count = 1
    if val_count < 1:
        val_count = 1

    test_count = total - train_count - val_count
    if test_count < 1:
        test_count = 1
        if train_count >= val_count and train_count > 1:
            train_count -= 1
        elif val_count > 1:
            val_count -= 1

    while train_count + val_count + test_count > total:
        if train_count >= val_count and train_count > 1:
            train_count -= 1
        elif val_count > 1:
            val_count -= 1
        else:
            test_count -= 1

    while train_count + val_count + test_count < total:
        train_count += 1

    if min(train_count, val_count, test_count) < 1:
        raise ValueError("Unable to create non-empty train/val/test splits for a class")

    return train_count, val_count, test_count


def split_samples_stratified(
    samples: Sequence[Tuple[str, int]],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[List[Tuple[str, int]], List[Tuple[str, int]], List[Tuple[str, int]]]:
    if not 0 < train_ratio < 1:
        raise ValueError("train_ratio must be in range (0, 1)")
    if not 0 < val_ratio < 1:
        raise ValueError("val_ratio must be in range (0, 1)")
    if train_ratio + val_ratio >= 1:
        raise ValueError("train_ratio + val_ratio must be < 1")

    grouped: Dict[int, List[Tuple[str, int]]] = {}
    for path, label in samples:
        grouped.setdefault(label, []).append((path, label))

    rng = random.Random(seed)
    train_samples: List[Tuple[str, int]] = []
    val_samples: List[Tuple[str, int]] = []
    test_samples: List[Tuple[str, int]] = []

    for label in sorted(grouped):
        class_samples = list(grouped[label])
        rng.shuffle(class_samples)
        train_count, val_count, test_count = _split_counts(
            total=len(class_samples),
            train_ratio=train_ratio,
            val_ratio=val_ratio,
        )

        train_samples.extend(class_samples[:train_count])
        val_samples.extend(class_samples[train_count : train_count + val_count])
        test_samples.extend(
            class_samples[train_count + val_count : train_count + val_count + test_count]
        )

    rng.shuffle(train_samples)
    rng.shuffle(val_samples)
    rng.shuffle(test_samples)
    return train_samples, val_samples, test_samples


def create_splits(
    dataset: WikiArtDataset,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = 42,
    train_transform=TRAIN_TRANSFORMS,
    val_transform=VAL_TRANSFORMS,
    test_transform=VAL_TRANSFORMS,
) -> Tuple[WikiArtDataset, WikiArtDataset, WikiArtDataset]:
    train_samples, val_samples, test_samples = split_samples_stratified(
        samples=dataset.samples,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        seed=seed,
    )
    return (
        dataset.with_samples(train_samples, transform=train_transform),
        dataset.with_samples(val_samples, transform=val_transform),
        dataset.with_samples(test_samples, transform=test_transform),
    )


def compute_sample_weights(labels: Iterable[int]) -> List[float]:
    label_list = list(labels)
    if not label_list:
        raise ValueError("labels must not be empty")
    counts = Counter(label_list)
    return [1.0 / counts[label] for label in label_list]


def compute_class_weights(labels: Iterable[int]) -> torch.Tensor:
    label_list = list(labels)
    if not label_list:
        raise ValueError("labels must not be empty")
    counts = Counter(label_list)
    ordered_labels = sorted(counts)
    weights = [1.0 / counts[label] for label in ordered_labels]
    return torch.tensor(weights, dtype=torch.float32)


def build_weighted_sampler(labels: Iterable[int]) -> WeightedRandomSampler:
    weights = torch.tensor(compute_sample_weights(labels), dtype=torch.float32)
    return WeightedRandomSampler(weights=weights, num_samples=len(weights), replacement=True)


def create_dataloaders(
    train_dataset: WikiArtDataset,
    val_dataset: WikiArtDataset,
    test_dataset: WikiArtDataset,
    batch_size: int = 32,
    num_workers: int = 0,
    pin_memory: bool = False,
    use_weighted_sampler: bool = True,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    if use_weighted_sampler:
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            sampler=build_weighted_sampler(train_dataset.labels()),
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader, test_loader


def summarize_split(dataset: WikiArtDataset) -> Dict[str, object]:
    counts = dataset.class_counts()
    return {
        "num_samples": len(dataset),
        "num_classes": len(dataset.class_to_idx),
        "class_counts": counts,
    }


def denormalize_batch(
    images: torch.Tensor,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
) -> torch.Tensor:
    mean_tensor = torch.tensor(mean, dtype=images.dtype, device=images.device).view(1, 3, 1, 1)
    std_tensor = torch.tensor(std, dtype=images.dtype, device=images.device).view(1, 3, 1, 1)
    return (images * std_tensor + mean_tensor).clamp(0, 1)


def save_batch_preview(
    images: torch.Tensor,
    labels: Sequence[int],
    idx_to_class: Dict[int, str],
    save_path: str,
    max_images: int = 8,
):
    import matplotlib.pyplot as plt

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    images = denormalize_batch(images).detach().cpu()
    num_images = min(len(images), max_images)
    columns = min(4, num_images)
    rows = (num_images + columns - 1) // columns

    fig, axes = plt.subplots(rows, columns, figsize=(columns * 3, rows * 3))
    if rows == 1 and columns == 1:
        axes = [[axes]]
    elif rows == 1:
        axes = [axes]
    elif columns == 1:
        axes = [[ax] for ax in axes]

    flat_axes = [ax for row in axes for ax in row]
    for axis in flat_axes:
        axis.axis("off")

    for index in range(num_images):
        axis = flat_axes[index]
        axis.imshow(images[index].permute(1, 2, 0).numpy())
        axis.set_title(idx_to_class.get(int(labels[index]), str(labels[index])))
        axis.axis("off")

    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path
