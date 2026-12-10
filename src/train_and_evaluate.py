import os, time, random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import cv2
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix, roc_auc_score, f1_score,
    recall_score, precision_score, roc_curve
)

# 1. REPRODUCIBILIDAD Y DISPOSITIVO
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Ejecutando en: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

os.makedirs("models", exist_ok=True)
os.makedirs("outputs/figures", exist_ok=True)

# 2. PARTICIÓN ESTRATIFICADA 85/15 + TEST INDEPENDIENTE
BASE_DIR = "data/chest_xray"
data_tv = []
for split in ["train", "val"]:
    for idx, cls in enumerate(["NORMAL", "PNEUMONIA"]):
        folder = os.path.join(BASE_DIR, split, cls)
        for f in os.listdir(folder):
            if f.lower().endswith((".png", ".jpg", ".jpeg")):
                data_tv.append({"filepath": os.path.join(folder, f), "label": idx})

df_tv = pd.DataFrame(data_tv)
train_df, val_df = train_test_split(df_tv, test_size=0.15, stratify=df_tv["label"], random_state=SEED)

data_test = []
for idx, cls in enumerate(["NORMAL", "PNEUMONIA"]):
    folder = os.path.join(BASE_DIR, "test", cls)
    for f in os.listdir(folder):
        if f.lower().endswith((".png", ".jpg", ".jpeg")):
            data_test.append({"filepath": os.path.join(folder, f), "label": idx})
test_df = pd.DataFrame(data_test)

print(f"Muestras -> Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

# Peso de clase positiva (desbalance 2.7:1)
n_norm = (train_df["label"] == 0).sum()
n_pneu = (train_df["label"] == 1).sum()
pos_weight = torch.tensor([n_norm / n_pneu], dtype=torch.float32).to(device)
print(f"Desbalance Normal/Neumonía: {n_norm}/{n_pneu} -> pos_weight: {pos_weight.item():.4f}")

# 3. DATASET Y TRANSFORMACIONES (Sin volteos anatómicos)
IMG_SIZE = 224
BATCH_SIZE = 16  # Óptimo para 4GB VRAM en RTX 3050

train_tfms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomRotation(10),
    transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.9, 1.1)),
    transforms.ColorJitter(brightness=0.1, contrast=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

eval_tfms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

class ChestXRayDataset(Dataset):
    def __init__(self, df, transform=None):
        self.paths = df["filepath"].values
        self.labels = df["label"].values
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, torch.tensor(self.labels[idx], dtype=torch.float32)

train_loader = DataLoader(ChestXRayDataset(train_df, train_tfms), batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
val_loader   = DataLoader(ChestXRayDataset(val_df, eval_tfms), batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)
test_loader  = DataLoader(ChestXRayDataset(test_df, eval_tfms), batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

# 4. DEFINICIÓN DE LAS 3 ARQUITECTURAS
class BaselineCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.4), nn.Linear(128, 1)
        )
    def forward(self, x):
        return self.classifier(self.features(x))

def build_densenet121():
    model = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
    for param in model.parameters():
        param.requires_grad = False
    num_ftrs = model.classifier.in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(num_ftrs, 256),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(256, 1)
    )
    return model

def build_resnet50():
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    for param in model.parameters():
        param.requires_grad = False
    num_ftrs = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(num_ftrs, 256),
        nn.ReLU(),
        nn.Linear(256, 1)
    )
    return model

# 5. FUNCIÓN DE ENTRENAMIENTO CON PRECISIÓN MIXTA (AMP) Y MEDICIÓN DE VRAM
def entrenar_modelo(model, optimizer, epochs, nombre_log):
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    scaler = torch.amp.GradScaler("cuda")
    history = {"train_loss": [], "val_loss": [], "val_auc": []}
    best_auc = 0.0
    best_weights = None

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device).unsqueeze(1)
            optimizer.zero_grad()
            with torch.amp.autocast("cuda"):
                outputs = model(imgs)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += loss.item() * imgs.size(0)

        train_loss = running_loss / len(train_df)

        # Validación
        model.eval()
        val_loss = 0.0
        y_true, y_prob = [], []
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device).unsqueeze(1)
                with torch.amp.autocast("cuda"):
                    outputs = model(imgs)
                    loss = criterion(outputs, labels)
                val_loss += loss.item() * imgs.size(0)
                probs = torch.sigmoid(outputs).cpu().numpy().ravel()
                y_prob.extend(probs)
                y_true.extend(labels.cpu().numpy().ravel())

        val_loss /= len(val_df)
        val_auc = roc_auc_score(y_true, y_prob)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_auc"].append(val_auc)

        print(f"[{nombre_log}] Época {epoch+1}/{epochs} - Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val AUC: {val_auc:.4f}")
        if val_auc >= best_auc:
            best_auc = val_auc
            best_weights = {k: v.cpu() for k, v in model.state_dict().items()}

    vram_gb = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
    model.load_state_dict({k: v.to(device) for k, v in best_weights.items()})
    return model, history, vram_gb

def evaluar_en_test(model, nombre, vram_gb):
    model.eval()
    y_true, y_prob = [], []
    # Calentamiento GPU
    dummy = torch.randn(1, 3, 224, 224).to(device)
    with torch.no_grad():
        _ = model(dummy)

    t0 = time.time()
    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs = imgs.to(device)
            outputs = model(imgs)
            probs = torch.sigmoid(outputs).cpu().numpy().ravel()
            y_prob.extend(probs)
            y_true.extend(labels.numpy().ravel())
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    latencia_ms = ((time.time() - t0) * 1000) / len(test_df)

    y_true = np.array(y_true)
    y_prob = np.array(y_prob)
    y_pred = (y_prob >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    especificidad = tn / (tn + fp)

    return {
        "Modelo": nombre,
        "Accuracy": round(np.mean(y_pred == y_true), 4),
        "Sensibilidad (Recall)": round(recall_score(y_true, y_pred), 4),
        "Especificidad": round(especificidad, 4),
        "Precision": round(precision_score(y_true, y_pred), 4),
        "F1-Score": round(f1_score(y_true, y_pred), 4),
        "AUC-ROC": round(roc_auc_score(y_true, y_prob), 4),
        "VRAM Pico (GB)": round(vram_gb, 2),
        "Latencia (ms/img)": round(latencia_ms, 2),
        "y_true": y_true, "y_prob": y_prob, "y_pred": y_pred
    }

if __name__ == "__main__":
    resultados = []

    # --- 1. BASELINE: CNN DESDE CERO ---
    print("\n=== 1. ENTRENANDO BASELINE (CNN DESDE CERO) ===")
    cnn_base = BaselineCNN().to(device)
    opt_base = optim.Adam(cnn_base.parameters(), lr=1e-3)
    cnn_base, hist_base, vram_base = entrenar_modelo(cnn_base, opt_base, epochs=8, nombre_log="Baseline CNN")
    resultados.append(evaluar_en_test(cnn_base, "Modelo Base (CNN desde cero)", vram_base))

    # --- 2. MODELO PRINCIPAL: DENSENET-121 (2 FASES) ---
    print("\n=== 2. ENTRENANDO DENSENET-121 (FASE 1: CABEZA) ===")
    densenet = build_densenet121().to(device)
    opt_dn1 = optim.Adam(densenet.classifier.parameters(), lr=1e-3)
    densenet, hist_dn1, vram_dn1 = entrenar_modelo(densenet, opt_dn1, epochs=6, nombre_log="DenseNet-F1")

    print("\n=== 2B. AJUSTANDO DENSENET-121 (FASE 2: FINE-TUNING DENSEBLOCK4) ===")
    for name, param in densenet.features.named_parameters():
        if "denseblock4" in name or "norm5" in name:
            param.requires_grad = True
    # Mantener BatchNorm en modo eval para estabilidad
    for m in densenet.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eval()

    opt_dn2 = optim.Adam(filter(lambda p: p.requires_grad, densenet.parameters()), lr=1e-5)
    densenet, hist_dn2, vram_dn2 = entrenar_modelo(densenet, opt_dn2, epochs=10, nombre_log="DenseNet-F2")
    res_dn = evaluar_en_test(densenet, "DenseNet-121 (Propuesto)", max(vram_dn1, vram_dn2))
    resultados.append(res_dn)
    torch.save(densenet.state_dict(), "models/densenet121_neumonia.pth")

    # --- 3. ARQUITECTURA ALTERNATIVA: RESNET-50 ---
    print("\n=== 3. ENTRENANDO ARQUITECTURA ALTERNATIVA (RESNET-50) ===")
    resnet = build_resnet50().to(device)
    opt_rn = optim.Adam(resnet.fc.parameters(), lr=1e-3)
    resnet, hist_rn, vram_rn = entrenar_modelo(resnet, opt_rn, epochs=8, nombre_log="ResNet-50")
    resultados.append(evaluar_en_test(resnet, "ResNet-50 (Alternativa)", vram_rn))

    # EXPORTAR TABLA 1
    df_tabla1 = pd.DataFrame(resultados).drop(columns=["y_true", "y_prob", "y_pred"])
    df_tabla1.to_csv("outputs/tabla1_resultados.csv", index=False)
    print("\n================ TABLA 1: RESULTADOS EXPERIMENTALES (TEST) ================")
    print(df_tabla1.to_string(index=False))

    # GRAFICAR FIGURA 1 (CURVAS DE CONVERGENCIA DENSENET-121)
    train_losses = hist_dn1["train_loss"] + hist_dn2["train_loss"]
    val_losses = hist_dn1["val_loss"] + hist_dn2["val_loss"]
    val_aucs = hist_dn1["val_auc"] + hist_dn2["val_auc"]
    epocas = range(1, len(train_losses) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.plot(epocas, train_losses, label="Pérdida Entrenamiento", marker="o")
    ax1.plot(epocas, val_losses, label="Pérdida Validación", marker="s")
    ax1.axvline(x=6.5, color="gray", linestyle="--", label="Inicio Fine-Tuning")
    ax1.set_title("Curvas de Pérdida (DenseNet-121)")
    ax1.set_xlabel("Época"); ax1.set_ylabel("BCE Loss"); ax1.legend(); ax1.grid(True, alpha=0.3)

    ax2.plot(epocas, val_aucs, color="green", label="AUC-ROC Validación", marker="^")
    ax2.axvline(x=6.5, color="gray", linestyle="--", label="Inicio Fine-Tuning")
    ax2.set_title("Evolución de AUC-ROC en Validación")
    ax2.set_xlabel("Época"); ax2.set_ylabel("AUC-ROC"); ax2.legend(); ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("outputs/figures/figura1_curvas_aprendizaje.png", dpi=300)
    plt.close()

    # GRAFICAR MATRIZ DE CONFUSIÓN Y CURVA ROC DE DENSENET-121
    cm = confusion_matrix(res_dn["y_true"], res_dn["y_pred"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["NORMAL", "NEUMONÍA"], yticklabels=["NORMAL", "NEUMONÍA"], ax=ax1)
    ax1.set_title("Matriz de Confusión (DenseNet-121 - Test)")
    ax1.set_xlabel("Predicción"); ax1.set_ylabel("Valor Real")

    fpr, tpr, _ = roc_curve(res_dn["y_true"], res_dn["y_prob"])
    ax2.plot(fpr, tpr, label=f"DenseNet-121 (AUC = {res_dn['AUC-ROC']:.4f})", lw=2)
    ax2.plot([0, 1], [0, 1], "k--", lw=1)
    ax2.set_title("Curva ROC en Conjunto de Prueba")
    ax2.set_xlabel("Tasa de Falsos Positivos (1 - Especificidad)"); ax2.set_ylabel("Sensibilidad (Recall)")
    ax2.legend(); ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("outputs/figures/figura2_matriz_roc.png", dpi=300)
    plt.close()

    # GENERAR MAPA GRAD-CAM SOBRE UNA RADIOGRAFÍA CON NEUMONÍA DEL TEST
    densenet.eval()
    target_layer = densenet.features.denseblock4
    activations, gradients = [], []
    target_layer.register_forward_hook(lambda m, i, o: activations.append(o))
    target_layer.register_full_backward_hook(lambda m, gi, go: gradients.append(go[0]))

    pneu_sample_path = test_df[test_df["label"] == 1]["filepath"].iloc[0]
    raw_img = Image.open(pneu_sample_path).convert("RGB").resize((224, 224))
    input_tensor = eval_tfms(raw_img).unsqueeze(0).to(device)

    output = densenet(input_tensor)
    prob_pneu = torch.sigmoid(output).item()
    densenet.zero_grad()
    output.backward()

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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 4))
    ax1.imshow(raw_img); ax1.set_title("Radiografía Original (Neumonía)"); ax1.axis("off")
    ax2.imshow(superimposed); ax2.set_title(f"Grad-CAM (Prob: {prob_pneu*100:.1f}%)"); ax2.axis("off")
    plt.tight_layout()
    plt.savefig("outputs/figures/figura3_gradcam.png", dpi=300)
    plt.close()
    print("\n¡Proceso terminado! Gráficas guardadas en outputs/figures/ y modelo en models/densenet121_neumonia.pth")