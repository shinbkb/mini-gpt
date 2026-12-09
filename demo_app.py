"""Inference helpers and local web server entry point for MiniGPT-Sys."""
from __future__ import annotations

import gc
import json
import os
import random
import threading
from pathlib import Path

import torch

from src.data.niah import make_keys, make_needle, make_prompt, make_query, parse_four_digit_answer
from src.models.gpt import GPT, GPTConfig
from src.tokenizer.bpe import ByteLevelBPE

ROOT = Path(__file__).resolve().parent
TOKENIZER_PATH = Path(os.environ.get("MINIGPT_TOKENIZER", ROOT / "artifacts/tokenizer.json"))
MODEL_SPECS = {
    "Dense · M2 (~70M)": {"path": os.environ.get("MINIGPT_DENSE_CHECKPOINT", ROOT / "runs/dense/best.zip"), "kind": "model"},
    "Dense Control · M4 (~70M)": {"path": os.environ.get("MINIGPT_DENSE_M4_CHECKPOINT", ROOT / "runs/dense_m4_control/best.zip"), "kind": "model"},
    "MoE-4 Top-2 · M4 (~119M total / ~72M active)": {"path": os.environ.get("MINIGPT_MOE_CHECKPOINT", ROOT / "runs/moe/best.zip"), "kind": "model"},
    "Dense Long-Context · M5 (2048)": {"path": os.environ.get("MINIGPT_LONG_CONTEXT_CHECKPOINT", ROOT / "runs/long_context/best.zip"), "kind": "model"},
    "Dense NIAH Curriculum · M9": {"path": os.environ.get("MINIGPT_NIAH_CHECKPOINT", ROOT / "runs/niah_curriculum_20261207_022834/tier3_long/best.zip"), "kind": "model"},
    "Dense INT8 weight-only · M6 (dequantized inference)": {"path": os.environ.get("MINIGPT_INT8_CHECKPOINT", ROOT / "reports/benchmark_int8.int8.zip"), "kind": "int8"},
    "Dense INT8 Native · M6 (CUDA hybrid)": {"path": os.environ.get("MINIGPT_NATIVE_INT8_CHECKPOINT", ROOT / "reports/benchmark_int8_native_cuda.zip"), "kind": "native_int8"},
}
MODEL_NAMES = list(MODEL_SPECS)
_LOCK = threading.RLock()
_ACTIVE_MODEL: GPT | None = None
_ACTIVE_MODEL_KEY: tuple[str, str, str] | None = None
_ACTIVE_CONFIG: GPTConfig | None = None
_TOKENIZER: ByteLevelBPE | None = None
_APP_THEME = None


def _device() -> torch.device:
    requested = os.environ.get("MINIGPT_DEVICE", "auto").lower()
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("MINIGPT_DEVICE=cuda nhưng CUDA không khả dụng.")
    return torch.device("cuda" if requested == "cuda" or (requested == "auto" and torch.cuda.is_available()) else "cpu")


def _precision_name(name: str, device: torch.device) -> str:
    if name == "Auto":
        return "fp16" if device.type == "cuda" else "fp32"
    if name == "FP16" and device.type != "cuda":
        raise ValueError("FP16 chỉ chạy khi có CUDA; hãy chọn Auto hoặc FP32.")
    return "fp16" if name == "FP16" else "fp32"


def _load_tokenizer() -> ByteLevelBPE:
    global _TOKENIZER
    if _TOKENIZER is None:
        if not TOKENIZER_PATH.is_file():
            raise FileNotFoundError(f"Không tìm thấy tokenizer: {TOKENIZER_PATH}")
        _TOKENIZER = ByteLevelBPE.load(TOKENIZER_PATH)
    return _TOKENIZER


def _load_model(name: str, precision: str) -> tuple[GPT, GPTConfig, torch.device, str]:
    """Load one checkpoint at a time; torch.load supports the saved Kaggle zip outputs."""
    global _ACTIVE_MODEL, _ACTIVE_MODEL_KEY, _ACTIVE_CONFIG
    if name not in MODEL_SPECS:
        raise ValueError("Hãy chọn một checkpoint trong danh sách.")
    spec = MODEL_SPECS[name]
    path = Path(spec["path"]).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Thiếu checkpoint: {path}. Tải output Kaggle về hoặc đặt biến MINIGPT_*_CHECKPOINT trỏ tới file đó.")
    device = _device()
    if spec["kind"] == "native_int8":
        if device.type != "cuda":
            raise RuntimeError("INT8 Native cần GPU CUDA hỗ trợ torch._int_mm; chọn checkpoint Dense/FP32 để chạy trên CPU.")
        if not hasattr(torch, "_int_mm"):
            raise RuntimeError("PyTorch hiện tại không hỗ trợ torch._int_mm; cần bản PyTorch CUDA có INT8 GEMM.")
        actual_precision = "INT8 Linear · non-Linear FP32"
    else:
        actual_precision = _precision_name(precision, device)
    cache_key = (name, str(path.resolve()), f"{device}:{actual_precision}")
    if _ACTIVE_MODEL is not None and _ACTIVE_MODEL_KEY == cache_key:
        assert _ACTIVE_CONFIG is not None
        return _ACTIVE_MODEL, _ACTIVE_CONFIG, device, actual_precision

    # Free the previous device allocation before bringing the next variant in.
    previous = _ACTIVE_MODEL
    _ACTIVE_MODEL, _ACTIVE_CONFIG, _ACTIVE_MODEL_KEY = None, None, None
    if previous is not None:
        del previous
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Local project checkpoints are trusted. weights_only=False is required by their metadata.
    raw = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    if spec["kind"] == "native_int8":
        if raw.get("format") != "mini-gpt-native-int8-linear-cuda-v1":
            raise ValueError("Định dạng checkpoint INT8 Native không được hỗ trợ.")
        from src.models.native_int8 import replace_linear_layers
        config_data = raw["model_config"]
        model = GPT(GPTConfig(**config_data))
        original_parameter_count = model.parameter_count()
        replaced = replace_linear_layers(model)
        if replaced != 49:
            raise ValueError(f"Checkpoint M6 cần 49 lớp Linear INT8; tìm thấy {replaced}.")
        model.load_state_dict(raw["state_dict"], strict=True)
        # Quantized Linear weights are buffers, so parameter_count() alone would
        # omit their 8-bit weights from the model's conceptual parameter count.
        model._display_parameter_count = original_parameter_count
        model.to(device=device).eval()  # Keep non-Linear operators in FP32.
        del raw
        _ACTIVE_MODEL, _ACTIVE_CONFIG, _ACTIVE_MODEL_KEY = model, model.config, cache_key
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return model, model.config, device, actual_precision
    elif spec["kind"] == "int8":
        if raw.get("format") != "mini-gpt-int8-weight-only-v1":
            raise ValueError("Định dạng checkpoint INT8 không được hỗ trợ.")
        from experiments.benchmark_int8 import dequantize_state
        model_state = dequantize_state(raw["state"])
        config_data = raw["model_config"]
    else:
        if "model_config" not in raw or "model_state" not in raw:
            raise ValueError("Checkpoint thiếu model_config hoặc model_state.")
        model_state = raw["model_state"]
        config_data = raw["model_config"]
    config = GPTConfig(**config_data)
    tokenizer = _load_tokenizer()
    if tokenizer.vocab_size != config.vocab_size:
        raise ValueError(f"Tokenizer vocab={tokenizer.vocab_size}; checkpoint vocab={config.vocab_size}.")
    model = GPT(config)
    model.load_state_dict(model_state)
    dtype = torch.float16 if actual_precision == "fp16" else torch.float32
    model.to(device=device, dtype=dtype).eval()
    del raw, model_state
    _ACTIVE_MODEL, _ACTIVE_CONFIG, _ACTIVE_MODEL_KEY = model, config, cache_key
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return model, config, device, actual_precision


def _generate(model: GPT, ids: list[int], *, max_new_tokens: int, temperature: float,
              top_k: int, use_cache: bool, seed: int, device: torch.device) -> list[int]:
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
    generator = torch.Generator(device=device).manual_seed(int(seed))
    output = model.generate(
        input_ids, int(max_new_tokens), temperature=float(temperature),
        top_k=int(top_k) if int(top_k) > 0 else None,
        eos_id=_load_tokenizer().eos_id, generator=generator, use_cache=bool(use_cache),
    )
    return output[0].tolist()


def generate_text(name: str, prompt: str, max_new_tokens: int, temperature: float,
                  top_k: int, use_cache: bool, precision: str, seed: int) -> tuple[str, str]:
    if not prompt.strip():
        raise ValueError("Nhập prompt trước khi sinh văn bản.")
    with _LOCK:
        model, config, device, actual_precision = _load_model(name, precision)
        tokenizer = _load_tokenizer()
        prompt_ids = tokenizer.encode(prompt)
        max_context = int(config.block_size * config.rope_scaling_factor)
        if len(prompt_ids) > max_context:
            raise ValueError(f"Prompt có {len(prompt_ids)} token, vượt context tối đa {max_context}.")
        output_ids = _generate(model, prompt_ids, max_new_tokens=max_new_tokens,
                               temperature=temperature, top_k=top_k, use_cache=use_cache,
                               seed=seed, device=device)
        decoded = tokenizer.decode(output_ids, skip_special_tokens=True)
        displayed_parameters = getattr(model, "_display_parameter_count", model.parameter_count())
        displayed_active_parameters = (
            displayed_parameters if MODEL_SPECS[name]["kind"] == "native_int8"
            else model.activated_parameter_count()
        )
        info = (
            f"**Checkpoint:** `{name}`  \n**Kiến trúc:** {config.model_type.upper()} · "
            f"**Tham số:** {displayed_parameters:,} (active {displayed_active_parameters:,})  \n"
            f"**Context tối đa:** {max_context:,} token · **Thiết bị:** {device} · "
            f"**Precision:** {actual_precision} · **KV Cache:** {'bật' if use_cache else 'tắt'}"
        )
        if MODEL_SPECS[name]["kind"] == "int8":
            info += "  \n*Trọng số được giải lượng tử khi nạp; inference chưa dùng native INT8.*"
        elif MODEL_SPECS[name]["kind"] == "native_int8":
            info += "  \n*CUDA INT8 GEMM được dùng trong 49 lớp Linear; embedding, attention và các phép toán còn lại chạy FP32.*"
        return decoded, info


def run_niah(name: str, context_length: int, position: float, use_cache: bool,
             precision: str, seed: int) -> tuple[str, str, str]:
    with _LOCK:
        model, config, device, actual_precision = _load_model(name, precision)
        context_length = int(context_length)
        max_context = int(config.block_size * config.rope_scaling_factor)
        if context_length > max_context:
            raise ValueError(f"Checkpoint hỗ trợ tối đa {max_context} token; đã chọn {context_length}.")
        tokenizer = _load_tokenizer()
        key = make_keys(1, seed=int(seed))[0]
        answer = f"{random.Random(int(seed) + 1).randrange(10000):04d}"
        prompt_ids, prompt_text = make_prompt(
            tokenizer, context_length, make_needle(key, answer), make_query(key), float(position)
        )
        ids = prompt_ids[0].tolist()
        output_ids = _generate(model, ids, max_new_tokens=8, temperature=0.01, top_k=1,
                               use_cache=use_cache, seed=seed, device=device)
        generated = tokenizer.decode(output_ids[len(ids):], skip_special_tokens=True)
        predicted = parse_four_digit_answer(generated)
        result = (
            f"**{'ĐÚNG' if predicted == answer else 'CHƯA ĐÚNG'}** · Mã bí mật `{answer}` · "
            f"Mô hình trả lời `{generated.strip() or '(rỗng)'}` · Parse `{predicted or 'không có'}`  \n"
            f"Key `{key}` · context {len(ids)} token · needle ở {float(position):.0%} · "
            f"KV Cache {'bật' if use_cache else 'tắt'} · {actual_precision} trên {device}"
        )
        result += "\n\nMột mẫu synthetic NIAH để trình diễn, không phải benchmark 240 câu. Kết quả tham chiếu M9: 239/240 với held-out keys."
        return prompt_text, generated, result


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "demo_web:app",
        host=os.environ.get("MINIGPT_HOST", "127.0.0.1"),
        port=int(os.environ.get("MINIGPT_PORT", "7860")),
        reload=False,
    )
