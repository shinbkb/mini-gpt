"""Mint Glass web UI for the local MiniGPT-Sys checkpoints."""
from __future__ import annotations

import json
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from demo_app import MODEL_NAMES, MODEL_SPECS, TOKENIZER_PATH, _load_tokenizer, generate_text, run_niah

ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT / "web"
app = FastAPI(title="MiniGPT-Sys · Mint Glass", docs_url=None, redoc_url=None)


class GenerateRequest(BaseModel):
    model: str
    prompt: str = Field(min_length=1, max_length=30000)
    max_new_tokens: int = Field(default=128, ge=1, le=256)
    temperature: float = Field(default=0.8, ge=0.05, le=1.5)
    top_k: int = Field(default=40, ge=0, le=200)
    use_cache: bool = True
    precision: str = "Auto"
    seed: int = Field(default=42, ge=0, le=2**31 - 1)


class NiahRequest(BaseModel):
    model: str
    context_length: int = Field(default=512, ge=128, le=2040)
    position: float = Field(default=0.5, ge=0.1, le=0.9)
    use_cache: bool = True
    precision: str = "Auto"
    seed: int = Field(default=1234, ge=0, le=2**31 - 1)


def _json_report(name: str):
    path = ROOT / "reports" / name
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


@app.get("/", response_class=HTMLResponse)
def index():
    page = WEB_DIR / "index.html"
    if not page.is_file():
        raise HTTPException(500, "Không tìm thấy web/index.html")
    return HTMLResponse(page.read_text(encoding="utf-8"))


@app.get("/api/models")
def models():
    return {
        "models": [
            {"name": name, "available": Path(spec["path"]).expanduser().is_file(), "kind": spec["kind"]}
            for name, spec in MODEL_SPECS.items()
        ],
        "tokenizer_available": TOKENIZER_PATH.is_file(),
    }


@app.get("/api/health")
def health():
    """Lightweight health check used by the Local inference status control."""
    return {"status": "ok", "service": "MiniGPT-Sys inference API"}


@app.post("/api/generate")
def generate(request: GenerateRequest):
    started = time.perf_counter()
    try:
        full_text, info = generate_text(
            request.model, request.prompt, request.max_new_tokens, request.temperature,
            request.top_k, request.use_cache, request.precision, request.seed,
        )
        continuation = full_text[len(request.prompt):] if full_text.startswith(request.prompt) else full_text
        token_count = len(_load_tokenizer().encode(continuation))
        return {
            "continuation": continuation.strip(), "token_count": token_count,
            "elapsed_seconds": time.perf_counter() - started, "info": info,
        }
    except (ValueError, FileNotFoundError, RuntimeError) as error:
        raise HTTPException(400, str(error)) from error


@app.post("/api/niah")
def niah(request: NiahRequest):
    try:
        prompt, continuation, result = run_niah(
            request.model, request.context_length, request.position,
            request.use_cache, request.precision, request.seed,
        )
        return {"prompt": prompt, "continuation": continuation, "result": result}
    except (ValueError, FileNotFoundError, RuntimeError) as error:
        raise HTTPException(400, str(error)) from error


@app.get("/api/benchmarks")
def benchmarks():
    return {
        "moe": _json_report("benchmark_moe.json"),
        "kv": _json_report("benchmark_kv.json"),
        "int8": _json_report("benchmark_int8.json"),
        "int8_native": _json_report("benchmark_int8_native_cuda.json"),
        "niah": _json_report("benchmark_niah_v3_comparison.json"),
    }
