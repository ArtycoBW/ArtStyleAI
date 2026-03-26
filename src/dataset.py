import os
from collections import Counter
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

TRAIN_TRANSFORMS = transforms.Compose(
    [
        transforms.Resize((256, 256)),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)

VAL_TRANSFORMS = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


def is_image_file(path: str) -> bool:
    return path.lower().endswith(IMAGE_EXTENSIONS)


def list_styles(root_dir: str, styles: Optional[Sequence[str]] = None) -> List[str]:
    if styles:
        return list(styles)
    if not os.path.isdir(root_dir):
        return []
    discovered = [
        d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))
    ]
    return sorted(discovered)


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
        if class_to_idx is not None:
            self.class_to_idx = dict(class_to_idx)
        else:
            self.class_to_idx = {style: idx for idx, style in enumerate(self.styles)}

        if samples is not None:
            self.samples = list(samples)
        else:
            self.samples = self._collect_samples()

    def _collect_samples(self) -> List[Tuple[str, int]]:
        gathered: List[Tuple[str, int]] = []
        for style, idx in self.class_to_idx.items():
            style_dir = os.path.join(self.root_dir, style)
            if not os.path.isdir(style_dir):
                continue
            for fname in os.listdir(style_dir):
                fpath = os.path.join(style_dir, fname)
                if os.path.isfile(fpath) and is_image_file(fname):
                    gathered.append((fpath, idx))
        return gathered

    def labels(self) -> List[int]:
        return [label for _, label in self.samples]

    def with_samples(self, samples: Sequence[Tuple[str, int]], transform=None) -> "WikiArtDataset":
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


def create_splits(
    dataset: WikiArtDataset,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = 42,
    train_transform=TRAIN_TRANSFORMS,
    val_transform=VAL_TRANSFORMS,
    test_transform=VAL_TRANSFORMS,
) -> Tuple[WikiArtDataset, WikiArtDataset, WikiArtDataset]:
    if not 0 < train_ratio < 1:
        raise ValueError("train_ratio must be in range (0, 1)")
    if not 0 < val_ratio < 1:
        raise ValueError("val_ratio must be in range (0, 1)")
    if train_ratio + val_ratio >= 1:
        raise ValueError("train_ratio + val_ratio must be < 1")

    test_ratio = 1.0 - train_ratio - val_ratio
    grouped: Dict[int, List[Tuple[str, int]]] = {}
    for sample in dataset.samples:
        grouped.setdefault(sample[1], []).append(sample)

    generator = torch.Generator().manual_seed(seed)
    train_samples: List[Tuple[str, int]] = []
    val_samples: List[Tuple[str, int]] = []
    test_samples: List[Tuple[str, int]] = []

    for _, samples in grouped.items():
        n = len(samples)
        if n == 0:
            continue
        indices = torch.randperm(n, generator=generator).tolist()
        ordered = [samples[i] for i in indices]

        n_train = max(1, int(n * train_ratio))
        n_val = max(1, int(n * val_ratio))
        n_test = n - n_train - n_val

        if n_test < 1:
            n_test = 1
            if n_train > n_val:
                n_train -= 1
            else:
                n_val -= 1

        if n_train < 1:
            n_train = 1
            n_val = max(1, n_val - 1)

        train_samples.extend(ordered[:n_train])
        val_samples.extend(ordered[n_train : n_train + n_val])
        test_samples.extend(ordered[n_train + n_val : n_train + n_val + n_test])

    train_ds = dataset.with_samples(train_samples, transform=train_transform)
    val_ds = dataset.with_samples(val_samples, transform=val_transform)
    test_ds = dataset.with_samples(test_samples, transform=test_transform)
    return train_ds, val_ds, test_ds


def build_weighted_sampler(labels: Iterable[int]) -> WeightedRandomSampler:
    labels = list(labels)
    if len(labels) == 0:
        raise ValueError("labels must not be empty")
    counts = Counter(labels)
    class_weights = {label: 1.0 / count for label, count in counts.items()}
    weights = torch.tensor([class_weights[label] for label in labels], dtype=torch.float32)
    return WeightedRandomSampler(weights=weights, num_samples=len(labels), replacement=True)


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
        sampler = build_weighted_sampler(train_dataset.labels())
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            sampler=sampler,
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
