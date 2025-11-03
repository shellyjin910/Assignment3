# api.py
from fastapi import FastAPI, Query
from pydantic import BaseModel
import os

from inference import GANService


CKPT_PATH = os.getenv("GAN_CKPT", "runs/ckpt/generator_e10.pth")

app = FastAPI(title="MNIST-GAN API", version="1.0")


service = GANService(CKPT_PATH)

class GenerateResponse(BaseModel):
    n: int
    seed: int | None = None
    image_base64: str  # data:image/png;base64,...

@app.get("/health")
def health():
    return {"status": "ok", "ckpt": CKPT_PATH}

@app.get("/generate", response_model=GenerateResponse)
def generate(
    n: int = Query(16, ge=1, le=100),
    seed: int | None = Query(None, description="seed"),
    nrow: int | None = Query(None, description="nrow")
):
    img_b64 = service.sample_grid_b64(n=n, seed=seed, nrow=nrow)
    return GenerateResponse(n=n, seed=seed, image_base64=img_b64)
