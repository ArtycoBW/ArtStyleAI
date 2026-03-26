import copy
import os
from typing import Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import StepLR
from tqdm import tqdm

from .model import get_trainable_parameters, set_backbone_trainable


def resolve_device(device: str = "auto") -> str:
    if device != "auto":
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


def create_optimizer(
    model: nn.Module,
    lr: float,
    weight_decay: float = 1e-4,
):
    parameters = list(get_trainable_parameters(model))
    if not parameters:
        raise ValueError("Model has no trainable parameters")
    return Adam(parameters, lr=lr, weight_decay=weight_decay)


def create_scheduler(
    optimizer,
    num_epochs: int,
    gamma: float = 0.5,
):
    step_size = max(1, num_epochs // 3)
    return StepLR(optimizer, step_size=step_size, gamma=gamma)


def _prepare_batch(batch, device: str):
    images, labels = batch
    return images.to(device), labels.to(device)


def _run_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: str,
    optimizer=None,
    desc: Optional[str] = None,
) -> Dict[str, float]:
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    total_correct = 0
    total_count = 0

    iterator = tqdm(loader, desc=desc, leave=False)
    for batch in iterator:
        images, labels = _prepare_batch(batch, device=device)

        if is_train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_train):
            logits = model(images)
            loss = criterion(logits, labels)
            if is_train:
                loss.backward()
                optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total_count += batch_size

    return {
        "loss": total_loss / max(total_count, 1),
        "acc": total_correct / max(total_count, 1),
    }


def evaluate_model(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: str,
) -> Dict[str, float]:
    with torch.no_grad():
        return _run_epoch(
            model=model,
            loader=loader,
            criterion=criterion,
            device=device,
            optimizer=None,
            desc="val",
        )


def _append_history(
    history: Dict[str, List[float]],
    train_metrics: Dict[str, float],
    val_metrics: Dict[str, float],
    epoch_index: int,
    phase_name: str,
    lr: float,
):
    history["epoch"].append(epoch_index)
    history["phase"].append(phase_name)
    history["lr"].append(lr)
    history["train_loss"].append(train_metrics["loss"])
    history["train_acc"].append(train_metrics["acc"])
    history["val_loss"].append(val_metrics["loss"])
    history["val_acc"].append(val_metrics["acc"])


def _empty_history() -> Dict[str, List[float]]:
    return {
        "epoch": [],
        "phase": [],
        "lr": [],
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }


def train_model(
    model: nn.Module,
    train_loader,
    val_loader,
    num_epochs: int = 10,
    lr: float = 1e-3,
    device: str = "auto",
    class_weights: Optional[torch.Tensor] = None,
    optimizer=None,
    scheduler=None,
    save_path: str = "models/classifier_best.pth",
    start_epoch: int = 0,
    phase_name: str = "train",
) -> Tuple[nn.Module, Dict[str, List[float]], Dict[str, object]]:
    device = resolve_device(device)
    model = model.to(device)
    criterion = nn.CrossEntropyLoss(
        weight=class_weights.to(device) if class_weights is not None else None
    )

    if optimizer is None:
        optimizer = create_optimizer(model=model, lr=lr)
    if scheduler is None:
        scheduler = create_scheduler(optimizer=optimizer, num_epochs=num_epochs)

    history = _empty_history()
    best_state_dict = copy.deepcopy(model.state_dict())
    best_val_acc = -1.0
    best_epoch = start_epoch
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

    for local_epoch in range(num_epochs):
        epoch_number = start_epoch + local_epoch + 1
        current_lr = optimizer.param_groups[0]["lr"]

        train_metrics = _run_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            device=device,
            optimizer=optimizer,
            desc=f"{phase_name}-train",
        )
        val_metrics = evaluate_model(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
        )

        _append_history(
            history=history,
            train_metrics=train_metrics,
            val_metrics=val_metrics,
            epoch_index=epoch_number,
            phase_name=phase_name,
            lr=current_lr,
        )

        print(
            f"Epoch {epoch_number} | phase={phase_name} | "
            f"train_loss={train_metrics['loss']:.4f} train_acc={train_metrics['acc']:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['acc']:.4f}"
        )

        if val_metrics["acc"] >= best_val_acc:
            best_val_acc = val_metrics["acc"]
            best_epoch = epoch_number
            best_state_dict = copy.deepcopy(model.state_dict())
            torch.save(best_state_dict, save_path)
            print(f"Saved best model to {save_path}")

        scheduler.step()

    model.load_state_dict(best_state_dict)
    metadata = {
        "best_val_acc": best_val_acc,
        "best_epoch": best_epoch,
        "device": device,
        "save_path": save_path,
    }
    return model, history, metadata


def merge_histories(*histories: Dict[str, List[float]]) -> Dict[str, List[float]]:
    merged = _empty_history()
    for history in histories:
        for key in merged:
            merged[key].extend(history.get(key, []))
    return merged


def fine_tune_classifier(
    model: nn.Module,
    train_loader,
    val_loader,
    phase1_epochs: int = 5,
    phase2_epochs: int = 10,
    phase1_lr: float = 1e-3,
    phase2_lr: float = 1e-4,
    class_weights: Optional[torch.Tensor] = None,
    device: str = "auto",
    save_path: str = "models/classifier_best.pth",
) -> Tuple[nn.Module, Dict[str, List[float]], Dict[str, object]]:
    set_backbone_trainable(model, trainable=False)
    model, history_phase1, metadata_phase1 = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=phase1_epochs,
        lr=phase1_lr,
        device=device,
        class_weights=class_weights,
        save_path=save_path,
        start_epoch=0,
        phase_name="frozen_backbone",
    )

    set_backbone_trainable(model, trainable=True)
    model, history_phase2, metadata_phase2 = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=phase2_epochs,
        lr=phase2_lr,
        device=device,
        class_weights=class_weights,
        save_path=save_path,
        start_epoch=phase1_epochs,
        phase_name="unfrozen_backbone",
    )

    history = merge_histories(history_phase1, history_phase2)
    best_metadata = metadata_phase1
    if metadata_phase2["best_val_acc"] >= metadata_phase1["best_val_acc"]:
        best_metadata = metadata_phase2

    if os.path.exists(save_path):
        state_dict = torch.load(save_path, map_location=resolve_device(device))
        model.load_state_dict(state_dict)

    metadata = {
        "phase1": metadata_phase1,
        "phase2": metadata_phase2,
        "best": best_metadata,
    }
    return model, history, metadata
