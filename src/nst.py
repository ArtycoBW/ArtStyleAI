import os
import time
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from torchvision import models, transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def image_transform(size: int):
    return transforms.Compose(
        [
            transforms.Resize(size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def load_image(path: str, size: int = 512, device: str = "cpu") -> torch.Tensor:
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    image = Image.open(path).convert("RGB")
    tensor = image_transform(size)(image).unsqueeze(0)
    return tensor.to(device)


def denormalize_tensor(tensor: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(IMAGENET_MEAN, device=tensor.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=tensor.device).view(1, 3, 1, 1)
    return (tensor * std + mean).clamp(0, 1)


def tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    image = denormalize_tensor(tensor.detach()).cpu().squeeze(0)
    image = image.permute(1, 2, 0).numpy()
    return Image.fromarray((image * 255).astype("uint8"))


def save_tensor_image(tensor: torch.Tensor, output_path: str) -> str:
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    tensor_to_pil(tensor).save(output_path)
    return output_path


def gram_matrix(features: torch.Tensor) -> torch.Tensor:
    batch, channels, height, width = features.size()
    reshaped = features.view(batch, channels, height * width)
    return torch.bmm(reshaped, reshaped.transpose(1, 2)) / (channels * height * width)


class VGGFeatures(nn.Module):
    content_layers = ("conv_4",)
    style_layers = ("conv_1", "conv_2", "conv_3", "conv_4", "conv_5")

    def __init__(self):
        super().__init__()
        if hasattr(models, "VGG19_Weights"):
            features = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1).features.eval()
        else:
            features = models.vgg19(pretrained=True).features.eval()

        self.slices = nn.ModuleList()
        self.layer_names: List[str] = []
        current = nn.Sequential()
        conv_idx = 0
        pool_idx = 0

        for layer in features.children():
            if isinstance(layer, nn.Conv2d):
                conv_idx += 1
                name = f"conv_{conv_idx}"
            elif isinstance(layer, nn.ReLU):
                name = f"relu_{conv_idx}"
                layer = nn.ReLU(inplace=False)
            elif isinstance(layer, nn.MaxPool2d):
                pool_idx += 1
                name = f"pool_{pool_idx}"
            else:
                name = layer.__class__.__name__.lower()

            current.add_module(name, layer)
            if name in self.content_layers or name in self.style_layers:
                self.slices.append(current)
                self.layer_names.append(name)
                current = nn.Sequential()

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        outputs: Dict[str, torch.Tensor] = {}
        for idx, module in enumerate(self.slices):
            x = module(x)
            outputs[self.layer_names[idx]] = x
        return outputs


def build_nst_output_name(
    content_path: str,
    style_path: str,
    suffix: str = ".png",
) -> str:
    content_stem = os.path.splitext(os.path.basename(content_path))[0]
    style_stem = os.path.splitext(os.path.basename(style_path))[0]
    return f"{content_stem}__{style_stem}{suffix}"


def run_style_transfer(
    content_path: str,
    style_path: str,
    n_steps: int = 300,
    content_weight: float = 1e4,
    style_weight: float = 1e10,
    image_size: int = 512,
    device: str = "cpu",
    log_interval: int = 50,
    return_history: bool = False,
):
    content = load_image(content_path, size=image_size, device=device)
    style = load_image(style_path, size=image_size, device=device)
    generated = content.clone().requires_grad_(True)

    extractor = VGGFeatures().to(device)
    for parameter in extractor.parameters():
        parameter.requires_grad_(False)

    content_features = extractor(content)
    style_features = extractor(style)
    style_grams = {
        layer: gram_matrix(style_features[layer])
        for layer in extractor.style_layers
        if layer in style_features
    }

    history = {"step": [], "content_loss": [], "style_loss": [], "total_loss": []}
    optimizer = optim.LBFGS([generated])
    step = [0]

    while step[0] < n_steps:

        def closure():
            with torch.no_grad():
                generated.clamp_(-2, 2)
            optimizer.zero_grad()
            generated_features = extractor(generated)

            content_loss = 0.0
            for layer in extractor.content_layers:
                if layer in generated_features and layer in content_features:
                    content_loss = content_loss + nn.functional.mse_loss(
                        generated_features[layer], content_features[layer]
                    )

            style_loss = 0.0
            for layer in extractor.style_layers:
                if layer in generated_features and layer in style_grams:
                    style_loss = style_loss + nn.functional.mse_loss(
                        gram_matrix(generated_features[layer]),
                        style_grams[layer],
                    )

            total_loss = content_weight * content_loss + style_weight * style_loss
            total_loss.backward()
            step[0] += 1

            history["step"].append(step[0])
            history["content_loss"].append(float(content_loss.item()))
            history["style_loss"].append(float(style_loss.item()))
            history["total_loss"].append(float(total_loss.item()))

            if log_interval and step[0] % log_interval == 0:
                print(
                    f"Step {step[0]}/{n_steps} | "
                    f"content={content_loss.item():.4f} | "
                    f"style={style_loss.item():.4f} | "
                    f"total={total_loss.item():.4f}"
                )
            return total_loss

        optimizer.step(closure)

    result = generated.detach()
    if return_history:
        return result, history
    return result


def stylize_image(
    content_path: str,
    style_path: str,
    output_path: str,
    n_steps: int = 300,
    content_weight: float = 1e4,
    style_weight: float = 1e10,
    image_size: int = 512,
    device: str = "cpu",
    log_interval: int = 50,
) -> Dict[str, object]:
    result_tensor, history = run_style_transfer(
        content_path=content_path,
        style_path=style_path,
        n_steps=n_steps,
        content_weight=content_weight,
        style_weight=style_weight,
        image_size=image_size,
        device=device,
        log_interval=log_interval,
        return_history=True,
    )
    save_tensor_image(result_tensor, output_path)
    return {
        "output_path": output_path,
        "history": history,
        "final_total_loss": history["total_loss"][-1] if history["total_loss"] else None,
        "steps": len(history["step"]),
    }


def measure_style_transfer_runtime(
    content_path: str,
    style_path: str,
    n_steps: int = 100,
    content_weight: float = 1e4,
    style_weight: float = 1e10,
    image_size: int = 512,
    device: Optional[str] = None,
) -> Dict[str, object]:
    selected_device = device or get_default_device()
    if selected_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in the current environment")

    start = time.perf_counter()
    result_tensor, history = run_style_transfer(
        content_path=content_path,
        style_path=style_path,
        n_steps=n_steps,
        content_weight=content_weight,
        style_weight=style_weight,
        image_size=image_size,
        device=selected_device,
        return_history=True,
        log_interval=0,
    )
    elapsed_seconds = time.perf_counter() - start
    return {
        "device": selected_device,
        "elapsed_seconds": elapsed_seconds,
        "steps": len(history["step"]),
        "final_total_loss": history["total_loss"][-1] if history["total_loss"] else None,
        "result": result_tensor,
    }


def run_nst_experiments(
    pairs: Sequence[Tuple[str, str]],
    output_dir: str = "results/nst_examples",
    n_steps: int = 300,
    content_weight: float = 1e4,
    style_weight: float = 1e10,
    image_size: int = 512,
    device: Optional[str] = None,
) -> List[Dict[str, object]]:
    os.makedirs(output_dir, exist_ok=True)
    selected_device = device or get_default_device()
    results: List[Dict[str, object]] = []

    for content_path, style_path in pairs:
        output_name = build_nst_output_name(content_path, style_path)
        output_path = os.path.join(output_dir, output_name)
        started_at = time.perf_counter()
        run_result = stylize_image(
            content_path=content_path,
            style_path=style_path,
            output_path=output_path,
            n_steps=n_steps,
            content_weight=content_weight,
            style_weight=style_weight,
            image_size=image_size,
            device=selected_device,
        )
        elapsed_seconds = time.perf_counter() - started_at
        results.append(
            {
                "content_path": content_path,
                "style_path": style_path,
                "output_path": output_path,
                "elapsed_seconds": elapsed_seconds,
                "steps": run_result["steps"],
                "final_total_loss": run_result["final_total_loss"],
            }
        )

    return results
