import os
import tempfile

import gradio as gr
import torch
from PIL import Image
from torchvision import transforms

from src.model import get_classifier
from src.nst import run_style_transfer, tensor_to_pil

STYLES = [
    "Impressionism",
    "Realism",
    "Romanticism",
    "Expressionism",
    "Post-Impressionism",
    "Cubism",
    "Art Nouveau",
]

STYLE_SAMPLES = {
    style: f"data/samples/{style.lower().replace(' ', '_')}.jpg" for style in STYLES
}

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_PATH = "models/classifier_best.pth"

VAL_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
)


def load_classifier():
    if not os.path.exists(MODEL_PATH):
        return None
    model = get_classifier(num_classes=len(STYLES), freeze_backbone=False)
    state = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(state)
    model.eval().to(DEVICE)
    return model


CLASSIFIER = load_classifier()


def classify_style(image: Image.Image):
    if image is None:
        raise gr.Error("Загрузите изображение для классификации")
    if CLASSIFIER is None:
        raise gr.Error("Файл модели не найден: models/classifier_best.pth")

    tensor = VAL_TRANSFORM(image.convert("RGB")).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = CLASSIFIER(tensor)
        probs = torch.softmax(logits, dim=1)[0]
    return {STYLES[i]: float(probs[i]) for i in range(len(STYLES))}


def apply_style_transfer(content_img: Image.Image, style_name: str, steps: int):
    if content_img is None:
        raise gr.Error("Загрузите контент-изображение")
    style_path = STYLE_SAMPLES.get(style_name)
    if style_path is None or not os.path.exists(style_path):
        raise gr.Error(f"Не найден образец стиля: {style_name}")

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


with gr.Blocks(title="ArtStyle AI") as demo:
    gr.Markdown("# ArtStyle AI\nКлассификация художественного стиля и перенос стиля")

    with gr.Tab("Классификация стиля"):
        with gr.Row():
            inp_classify = gr.Image(type="pil", label="Изображение")
            out_classify = gr.Label(num_top_classes=3, label="Топ-3 стиля")
        gr.Button("Определить стиль").click(
            fn=classify_style, inputs=inp_classify, outputs=out_classify
        )

    with gr.Tab("Перенос стиля"):
        with gr.Row():
            inp_content = gr.Image(type="pil", label="Контент")
            inp_style = gr.Dropdown(choices=STYLES, value=STYLES[0], label="Стиль")
            inp_steps = gr.Slider(50, 500, value=200, step=50, label="Шаги")
        out_nst = gr.Image(label="Результат")
        gr.Button("Применить стиль").click(
            fn=apply_style_transfer,
            inputs=[inp_content, inp_style, inp_steps],
            outputs=out_nst,
        )


if __name__ == "__main__":
    demo.launch()
