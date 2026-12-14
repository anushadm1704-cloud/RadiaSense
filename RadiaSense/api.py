"""FastAPI service:  uvicorn api:app --reload   ->  http://127.0.0.1:8000/docs"""
import base64
import io
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, UploadFile

from src.predict import Analyzer, audit_log
from src.utils import load_image

app = FastAPI(title="RadiaSense API")
_an = None


def get_an():
    global _an
    if _an is None:
        _an = Analyzer()
    return _an


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    data = await file.read()
    with tempfile.NamedTemporaryFile(suffix=Path(file.filename).suffix, delete=False) as t:
        t.write(data)
    img = load_image(t.name)
    Path(t.name).unlink(missing_ok=True)
    res = get_an().analyze(img)
    audit_log(file.filename, data, res)
    buf = io.BytesIO()
    res["heatmap"].save(buf, format="PNG")
    return {"probabilities": res["probabilities"], "regions": res["regions"], "boxes": res["boxes"],
            "report": res["report"], "heatmap_png_base64": base64.b64encode(buf.getvalue()).decode()}
