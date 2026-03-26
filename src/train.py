import os
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import StepLR
from tqdm import tqdm

from .model import set_backbone_trainable


def _run_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    device: str,
) -> Tuple[float, float]:
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    total_correct = 0
    total_count = 0

    iterator = tqdm(loader, leave=False)
    for images, labels in iterator:
        images = images.to(device)
        labels = labels.to(device)

        if is_train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_train):
            logits = model(images)
            loss = criterion(logits, labels)
            if is_train:
                loss.backward()
                optimizer.step()

        total_loss += loss.item() * labels.size(0)
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total_count += labels.size(0)

    epoch_loss = total_loss / max(total_count, 1)
    epoch_acc = total_correct / max(total_count, 1)
    return epoch_loss, epoch_acc


def train_model(
    model: nn.Module,
    train_loader,
    val_loader,
    num_epochs: int = 10,
    lr: float = 1e-3,
    device: str = "cpu",
    class_weights: Optional[torch.Tensor] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
    save_path: str = "models/classifier_best.pth",
) -> Tuple[nn.Module, Dict[str, list]]:
    model = model.to(device)
    criterion = nn.CrossEntropyLoss(
        weight=class_weights.to(device) if class_weights is not None else None
    )
    if optimizer is None:
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = Adam(trainable_params, lr=lr)
    if scheduler is None:
        scheduler = StepLR(optimizer, step_size=max(1, num_epochs // 3), gamma=0.5)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = 0.0
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    for epoch in range(num_epochs):
        train_loss, train_acc = _run_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
        )
        with torch.no_grad():
            val_loss, val_acc = _run_epoch(
                model=model,
                loader=val_loader,
                criterion=criterion,
                optimizer=None,
                device=device,
            )

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(
            f"Epoch {epoch + 1}/{num_epochs} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), save_path)
            print(f"Saved model to {save_path}")

        scheduler.step()

    return model, history


def fine_tune_classifier(
    model: nn.Module,
    train_loader,
    val_loader,
    phase1_epochs: int = 5,
    phase2_epochs: int = 10,
    phase1_lr: float = 1e-3,
    phase2_lr: float = 1e-4,
    device: str = "cpu",
    save_path: str = "models/classifier_best.pth",
):
    set_backbone_trainable(model, trainable=False)
    model, history_phase1 = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=phase1_epochs,
        lr=phase1_lr,
        device=device,
        save_path=save_path,
    )

    set_backbone_trainable(model, trainable=True)
    model, history_phase2 = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=phase2_epochs,
        lr=phase2_lr,
        device=device,
        save_path=save_path,
    )

    merged_history = {
        "train_loss": history_phase1["train_loss"] + history_phase2["train_loss"],
        "train_acc": history_phase1["train_acc"] + history_phase2["train_acc"],
        "val_loss": history_phase1["val_loss"] + history_phase2["val_loss"],
        "val_acc": history_phase1["val_acc"] + history_phase2["val_acc"],
    }
    return model, merged_history
