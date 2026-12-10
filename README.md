# Sistema de Diagnóstico Asistido por Computadora para la Detección Temprana de Neumonía Pediátrica en Radiografías de Tórax

**Asignatura:** Inteligencia Artificial (SIS070) — Semestre 2026-II  
**Universidad:** Universidad Andina del Cusco — Escuela Profesional de Ingeniería de Sistemas  
**Metodología:** CRISP-ML(Q)

## Estructura del Proyecto
- \data/\: Dataset *Chest X-Ray Images (Pneumonia)* (ignorado en Git por tamaño).
- \
otebooks/\: Cuadernos ejecutables (\.ipynb\) con EDA, entrenamiento comparativo (Baseline CNN, DenseNet-121, ResNet-50) y Grad-CAM.
- \src/\: Código modularizado y aplicación web interactiva (\pp.py\ en Gradio).
- \models/\: Pesos entrenados del modelo principal (\DenseNet-121\).
- \outputs/figures/\: Gráficas exportadas para el informe (curvas de aprendizaje, matriz de confusión, mapas Grad-CAM).
- \docs/\: Fichas de análisis crítico de los 5 papers en inglés y póster técnico.
