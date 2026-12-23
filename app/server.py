import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.analyzer import ERAS, Analyzer

ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = ROOT / "web"
MODEL_DIR = Path(os.environ.get("MODEL_DIR", ROOT / "outputs" / "latin-bert-multitask"))
MAX_CHARS = 5000

state = {}


@asynccontextmanager
async def lifespan(app):
    if not (MODEL_DIR / "heads.pt").exists():
        raise RuntimeError(
            f"No trained model found in {MODEL_DIR}. Download latin-bert-multitask from Kaggle into "
            "outputs/, or set MODEL_DIR to its folder."
        )
    state["analyzer"] = Analyzer(MODEL_DIR)
    yield


app = FastAPI(title="Latin Reader", lifespan=lifespan)
# The frontend can be hosted separately (GitHub Pages, Netlify), so allow cross-origin calls.
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["*"])


class AnalyzeRequest(BaseModel):
    text: str = Field(..., max_length=MAX_CHARS)
    era: str = "classical"


@app.post("/api/analyze")
def analyze(req: AnalyzeRequest):
    if req.era not in ERAS:
        raise HTTPException(400, f"era must be one of {', '.join(ERAS)}")
    if not req.text.strip():
        raise HTTPException(400, "Enter some Latin text to analyze.")
    return state["analyzer"].analyze(req.text, req.era)


@app.get("/api/health")
def health():
    return {"status": "ok", "model_dir": str(MODEL_DIR)}


@app.get("/")
def index():
    return FileResponse(WEB_DIR / "index.html")


app.mount("/", StaticFiles(directory=WEB_DIR), name="web")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.server:app", host="127.0.0.1", port=int(os.environ.get("PORT", 8000)))
