import os

import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from torchvision import models, transforms


def image_transform(size: int):
    return transforms.Compose(
        [
            transforms.Resize(size),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )


def load_image(path: str, size: int = 512, device: str = "cpu") -> torch.Tensor:
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    image = Image.open(path).convert("RGB")
    tensor = image_transform(size)(image).unsqueeze(0)
    return tensor.to(device)


def gram_matrix(features: torch.Tensor) -> torch.Tensor:
    batch, channels, height, width = features.size()
    reshaped = features.view(batch, channels, height * width)
    return torch.bmm(reshaped, reshaped.transpose(1, 2)) / (channels * height * width)


class VGGFeatures(nn.Module):
    content_layers = {"conv_4"}
    style_layers = {"conv_1", "conv_2", "conv_3", "conv_4", "conv_5"}

    def __init__(self):
        super().__init__()
        if hasattr(models, "VGG19_Weights"):
            base = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1).features.eval()
        else:
            base = models.vgg19(pretrained=True).features.eval()

        self.slices = nn.ModuleList()
        self.layer_names = []
        current = nn.Sequential()
        conv_idx = 0
        pool_idx = 0

        for layer in base.children():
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

    def forward(self, x: torch.Tensor):
        outputs = {}
        for idx, module in enumerate(self.slices):
            x = module(x)
            outputs[self.layer_names[idx]] = x
        return outputs


def tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    image = tensor.detach().cpu().squeeze(0)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    image = image * std + mean
    image = image.clamp(0, 1).permute(1, 2, 0).numpy()
    return Image.fromarray((image * 255).astype("uint8"))


def run_style_transfer(
    content_path: str,
    style_path: str,
    n_steps: int = 300,
    content_weight: float = 1e4,
    style_weight: float = 1e10,
    image_size: int = 512,
    device: str = "cpu",
) -> torch.Tensor:
    content = load_image(content_path, size=image_size, device=device)
    style = load_image(style_path, size=image_size, device=device)
    generated = content.clone().requires_grad_(True)

    extractor = VGGFeatures().to(device)
    for param in extractor.parameters():
        param.requires_grad_(False)

    content_feats = extractor(content)
    style_feats = extractor(style)
    style_grams = {
        layer: gram_matrix(style_feats[layer])
        for layer in extractor.style_layers
        if layer in style_feats
    }

    optimizer = optim.LBFGS([generated])
    step = [0]

    while step[0] < n_steps:
        def closure():
            with torch.no_grad():
                generated.clamp_(-2, 2)
            optimizer.zero_grad()
            gen_feats = extractor(generated)

            content_loss = 0.0
            for layer in extractor.content_layers:
                if layer in gen_feats and layer in content_feats:
                    content_loss = content_loss + nn.functional.mse_loss(
                        gen_feats[layer], content_feats[layer]
                    )

            style_loss = 0.0
            for layer in extractor.style_layers:
                if layer in gen_feats and layer in style_grams:
                    style_loss = style_loss + nn.functional.mse_loss(
                        gram_matrix(gen_feats[layer]), style_grams[layer]
                    )

            loss = content_weight * content_loss + style_weight * style_loss
            loss.backward()
            step[0] += 1
            return loss

        optimizer.step(closure)

    return generated.detach()
