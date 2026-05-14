"""
Servidor FastAPI para clasificación de mascarillas.

Endpoints:
    GET  /            → Frontend HTML
    GET  /health      → Health check
    POST /predict     → Recibe una imagen, devuelve la predicción
    GET  /docs        → Swagger UI (auto-generado)
"""
import io
import json
import logging
import os
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from torchvision import transforms

# ─────────────────────────────────────────────────────────────────────────────
# Configuración y logging
# ─────────────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s — %(levelname)s — %(message)s",
)
log = logging.getLogger(__name__)

MODEL_PATH = os.getenv("MODEL_PATH", "mask_classifier.pt")
CLASS_MAPPING_PATH = os.getenv("CLASS_MAPPING_PATH", "class_mapping.json")
MAX_IMAGE_SIZE_MB = 10  # límite razonable para uploads

# Estadísticas de ImageNet (deben ser idénticas a las del entrenamiento)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Pipeline de inferencia (idéntico al de validación en el notebook)
preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

# ─────────────────────────────────────────────────────────────────────────────
# Estado global del modelo (lazy loading via lifespan)
# ─────────────────────────────────────────────────────────────────────────────
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: cargar modelo una sola vez
    log.info("Cargando modelo desde %s...", MODEL_PATH)
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"No se encontró el archivo del modelo en {MODEL_PATH}. "
            f"¿Olvidaste copiarlo desde el notebook de entrenamiento?"
        )

    model = torch.jit.load(MODEL_PATH, map_location="cpu")
    model.eval()
    state["model"] = model

    with open(CLASS_MAPPING_PATH, encoding="utf-8") as f:
        class_to_idx = json.load(f)
    state["idx_to_class"] = {v: k for k, v in class_to_idx.items()}

    log.info("Modelo cargado. Clases: %s", state["idx_to_class"])
    yield
    # Shutdown: cleanup
    state.clear()
    log.info("Servidor detenido.")


# ─────────────────────────────────────────────────────────────────────────────
# Aplicación FastAPI
# ─────────────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Mask Classifier API",
    description=(
        "API REST para clasificación binaria de mascarillas en imágenes. "
        "Modelo: MobileNetV2 fine-tuneada. "
        "Práctica de despliegue Maestría en IA."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# CORS — permitimos peticiones desde cualquier origen para que la página HTML
# funcione tanto en local como cuando esté desplegada
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Frontend estático (HTML, CSS, JS)
app.mount("/static", StaticFiles(directory="static"), name="static")


# ─────────────────────────────────────────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def root():
    """Sirve el frontend HTML principal."""
    with open("static/index.html", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())


@app.get("/health")
async def health():
    """Health check — útil para que Render verifique que el servicio está vivo."""
    return {
        "status": "ok",
        "model_loaded": "model" in state,
        "classes": list(state.get("idx_to_class", {}).values()),
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Clasifica una imagen como `with_mask` o `without_mask`.

    **Request:** form-data con campo `file` conteniendo una imagen (JPEG/PNG/WEBP).

    **Response:**
    ```json
    {
        "prediction": "with_mask",
        "confidence": 0.9837,
        "probabilities": {
            "with_mask": 0.9837,
            "without_mask": 0.0163
        }
    }
    ```
    """
    # Validación del archivo
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail=f"El archivo debe ser una imagen. Recibido: {file.content_type}",
        )

    # Lectura con límite de tamaño
    contents = await file.read()
    size_mb = len(contents) / 1e6
    if size_mb > MAX_IMAGE_SIZE_MB:
        raise HTTPException(
            status_code=413,
            detail=f"Imagen demasiado grande: {size_mb:.1f} MB (máximo {MAX_IMAGE_SIZE_MB} MB)",
        )

    # Decodificación robusta (algunas imágenes vienen con metadata raras)
    try:
        img = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"No se pudo decodificar la imagen: {e}",
        )

    # Preprocesamiento + inferencia
    x = preprocess(img).unsqueeze(0)

    with torch.no_grad():
        logits = state["model"](x)
        probas = torch.softmax(logits, dim=1)[0]

    pred_idx = int(probas.argmax().item())
    idx_to_class = state["idx_to_class"]

    response = {
        "prediction": idx_to_class[pred_idx],
        "confidence": round(float(probas[pred_idx].item()), 4),
        "probabilities": {
            idx_to_class[i]: round(float(probas[i].item()), 4)
            for i in range(len(probas))
        },
    }

    log.info(
        "Predicción: %s (confianza %.2f%%) — imagen %.1f MB",
        response["prediction"],
        response["confidence"] * 100,
        size_mb,
    )

    return JSONResponse(content=response)


# ─────────────────────────────────────────────────────────────────────────────
# Para correr localmente: `python app.py`
# (En producción usar: uvicorn app:app --host 0.0.0.0 --port $PORT)
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=False)