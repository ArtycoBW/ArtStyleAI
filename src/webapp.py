import os
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import gradio as gr
import torch
from PIL import Image
from torchvision import transforms

from .hub import describe_model_source, resolve_model_path
from .model import get_classifier
from .nst import get_default_device, run_style_transfer, tensor_to_pil

STYLES = [
    "Impressionism",
    "Realism",
    "Romanticism",
    "Expressionism",
    "Post-Impressionism",
    "Cubism",
    "Art Nouveau",
]

DEVICE = get_default_device()
MODEL_PATH = os.getenv("ARTSTYLE_MODEL_PATH", "models/classifier_best.pth")
DEFAULT_STEPS = 200
APP_THEME = gr.themes.Soft()

VAL_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
)


def get_style_samples(
    base_dir: str = "data/samples",
    styles: Sequence[str] = STYLES,
) -> Dict[str, Optional[str]]:
    mapping: Dict[str, Optional[str]] = {}
    base_path = Path(base_dir)
    for style in styles:
        filename = style.lower().replace(" ", "_") + ".jpg"
        candidate = base_path / filename
        mapping[style] = str(candidate) if candidate.exists() else None
    return mapping


STYLE_SAMPLES = get_style_samples()


def list_available_examples(
    base_dir: str = "data/samples",
    limit: int = 6,
) -> List[List[object]]:
    base_path = Path(base_dir)
    if not base_path.exists():
        return []

    items: List[List[object]] = []
    image_paths = sorted(
        path for path in base_path.iterdir() if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    for image_path in image_paths[:limit]:
        items.append([str(image_path), STYLES[0], DEFAULT_STEPS])
    return items


def load_classifier(
    model_path: str = MODEL_PATH,
    device: str = DEVICE,
    num_classes: int = len(STYLES),
):
    resolved_model_path = resolve_model_path(local_path=model_path)
    if not resolved_model_path:
        return None
    model = get_classifier(num_classes=num_classes, freeze_backbone=False)
    state_dict = torch.load(resolved_model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval().to(device)
    return model


CLASSIFIER = load_classifier()


def ensure_classifier_loaded():
    global CLASSIFIER
    if CLASSIFIER is None:
        CLASSIFIER = load_classifier()
    return CLASSIFIER


def get_model_status(model_path: str = MODEL_PATH) -> str:
    source = describe_model_source(local_path=model_path)
    if source.startswith("local:"):
        return f"Classifier source: `{source[6:]}`"
    if source.startswith("hub:"):
        return f"Classifier source: `{source[4:]}`"
    return (
        "Classifier weights not found. "
        "Use `ARTSTYLE_MODEL_PATH` or set `ARTSTYLE_HF_REPO_ID` and `ARTSTYLE_HF_FILENAME`."
    )


def classify_style(image: Optional[Image.Image]):
    if image is None:
        raise gr.Error("Загрузите изображение для классификации")
    if CLASSIFIER is None:
        raise gr.Error("Весы классификатора не найдены. Сначала обучите модель или укажите ARTSTYLE_MODEL_PATH.")

    tensor = VAL_TRANSFORM(image.convert("RGB")).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = classifier(tensor)
        probabilities = torch.softmax(logits, dim=1)[0]
    return {STYLES[index]: float(probabilities[index]) for index in range(len(STYLES))}


def apply_style_transfer(
    content_img: Optional[Image.Image],
    style_name: str,
    steps: int = DEFAULT_STEPS,
):
    if content_img is None:
        raise gr.Error("Загрузите изображение для переноса стиля")

    style_path = get_style_samples().get(style_name)
    if not style_path or not os.path.exists(style_path):
        raise gr.Error(f"Образец стиля не найден: {style_name}")

    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as temp:
            temp_path = temp.name
        content_img.convert("RGB").save(temp_path)
        result_tensor = run_style_transfer(
            content_path=temp_path,
            style_path=style_path,
            n_steps=int(steps),
            device=DEVICE,
        )
        return tensor_to_pil(result_tensor)
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


def build_demo():
    examples = list_available_examples()
    model_status = get_model_status()

    with gr.Blocks(title="ArtStyle AI") as demo:
        gr.Markdown(
            "# ArtStyle AI\n"
            "Классификация художественного стиля и перенос стиля на ваше изображение."
        )
        gr.Markdown(model_status)

        with gr.Tab("Классификация стиля"):
            with gr.Row():
                classify_input = gr.Image(type="pil", label="Изображение")
                classify_output = gr.Label(num_top_classes=3, label="Топ-3 стиля")
            gr.Button("Определить стиль", variant="primary").click(
                fn=classify_style,
                inputs=classify_input,
                outputs=classify_output,
            )

        with gr.Tab("Перенос стиля"):
            with gr.Row():
                content_input = gr.Image(type="pil", label="Контент")
                style_input = gr.Dropdown(choices=STYLES, value=STYLES[0], label="Стиль")
                steps_input = gr.Slider(50, 500, value=DEFAULT_STEPS, step=50, label="Шаги")
            transfer_output = gr.Image(label="Результат")
            gr.Button("Применить стиль", variant="primary").click(
                fn=apply_style_transfer,
                inputs=[content_input, style_input, steps_input],
                outputs=transfer_output,
            )
            if examples:
                gr.Examples(
                    examples=examples,
                    inputs=[content_input, style_input, steps_input],
                    outputs=transfer_output,
                    fn=apply_style_transfer,
                    cache_examples=False,
                )

    return demo


demo = build_demo()


def launch():
    demo.launch(theme=APP_THEME)


if __name__ == "__main__":
    launch()
