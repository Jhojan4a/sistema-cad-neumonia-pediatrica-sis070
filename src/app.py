import os
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import numpy as np
import cv2
import gradio as gr

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_model(weights_path="models/densenet121_neumonia.pth"):
    model = models.densenet121(weights=None)
    num_ftrs = model.classifier.in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(num_ftrs, 256),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(256, 1)
    )
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.to(device)
    model.eval()
    return model

model = load_model()

eval_tfms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def predecir_radiografia(imagen_pil, umbral):
    if imagen_pil is None:
        return None, "⚠️ Por favor, selecciona o sube una radiografía de tórax."

    raw_img = imagen_pil.convert("RGB").resize((224, 224))
    input_tensor = eval_tfms(raw_img).unsqueeze(0).to(device)

    activations, gradients = [], []
    target_layer = model.features.denseblock4
    h1 = target_layer.register_forward_hook(lambda m, i, o: activations.append(o))
    h2 = target_layer.register_full_backward_hook(lambda m, gi, go: gradients.append(go[0]))

    output = model(input_tensor)
    prob_neumonia = torch.sigmoid(output).item()
    model.zero_grad()
    output.backward()

    h1.remove()
    h2.remove()

    grads = gradients[0].cpu().data.numpy()[0]
    acts = activations[0].cpu().data.numpy()[0]
    weights = np.mean(grads, axis=(1, 2))
    cam = np.zeros(acts.shape[1:], dtype=np.float32)
    for i, w in enumerate(weights):
        cam += w * acts[i]
    cam = np.maximum(cam, 0)
    cam = cv2.resize(cam, (224, 224))
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    superimposed = np.uint8(0.6 * np.array(raw_img) + 0.4 * heatmap)

    es_neumonia = prob_neumonia >= umbral
    estado = "🔴 NEUMONÍA DETECTADA (Prioridad Alta de Atención)" if es_neumonia else "🟢 NORMAL (Sin signos radiológicos de neumonía)"
    confianza = prob_neumonia if es_neumonia else (1 - prob_neumonia)

    resumen = (
        f"## {estado}\n\n"
        f"| Indicador Clínico / Técnico | Valor |\n"
        f"| :--- | :--- |\n"
        f"| **Probabilidad de Neumonía** | **{prob_neumonia*100:.2f}%** |\n"
        f"| **Probabilidad Normal** | {(1-prob_neumonia)*100:.2f}% |\n"
        f"| **Confianza de Decisión** | {confianza*100:.2f}% |\n"
        f"| **Umbral de Triaje Aplicado** | {umbral:.2f} |\n"
        f"| **Arquitectura** | DenseNet-121 (Fine-Tuning) |\n\n"
        f"> **Aviso Ético y Regulatorio (Ley N.° 29733 / UNESCO):** Sistema de apoyo a la prelectura médica (CAD). "
        f"No reemplaza el juicio clínico y requiere validación obligatoria por un médico especialista."
    )
    return Image.fromarray(superimposed), resumen

ejemplos = [
    ["data/chest_xray/test/PNEUMONIA/person1_virus_6.jpeg", 0.50],
    ["data/chest_xray/test/NORMAL/IM-0001-0001.jpeg", 0.50]
] if os.path.exists("data/chest_xray/test") else None

demo = gr.Interface(
    fn=predecir_radiografia,
    inputs=[
        gr.Image(type="pil", label="Radiografía de Tórax Pediátrica (AP)"),
        gr.Slider(minimum=0.20, maximum=0.80, value=0.50, step=0.05, label="Umbral de Decisión Clínica (Menor = Mayor Sensibilidad)")
    ],
    outputs=[
        gr.Image(type="pil", label="Explicabilidad Visual Grad-CAM (Zonas de Consolidación)"),
        gr.Markdown(label="Reporte de Prelectura Asistida")
    ],
    title="Sistema CAD para Detección Temprana de Neumonía Pediátrica",
    description="Universidad Andina del Cusco — Ingeniería de Sistemas (SIS070) | Modelo DenseNet-121 con Explicabilidad Grad-CAM",
    examples=ejemplos,
    submit_btn="Analizar Radiografía",
    clear_btn="Limpiar",
    flagging_mode="never"
)

if __name__ == "__main__":
    demo.launch(share=False)