import os
import logging
import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

logger = logging.getLogger(__name__)

_MODEL_CACHE: dict[tuple[str, int, int, int], Any] = {}


def _normalize_provider(value: str | None) -> str:
    v = (value or "auto").strip().lower()
    if v in {"auto", "local", "hf", "huggingface"}:
        return "hf" if v == "huggingface" else v
    raise ValueError("TSFM_LLM_PROVIDER must be one of: auto, local, hf")


def _generate_with_hf_api(
    prompt: str,
    model: str | None,
    max_tokens: int,
    temperature: float,
    top_p: float,
    stop: list[str] | None,
) -> str:
    token = (os.getenv("HF_TOKEN") or "").strip() or None
    model = (model or os.getenv("TSFM_HF_MODEL") or "meta-llama/Llama-3.2-1B-Instruct").strip()
    logger.info("Using Hugging Face provider with model: %s", model)
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    # 1) Prefer router OpenAI-compatible endpoint.
    chat_url = "https://router.huggingface.co/v1/chat/completions"
    chat_payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "top_p": float(top_p),
    }
    if stop:
        chat_payload["stop"] = stop
        first_error = None
    try:
        req = urllib.request.Request(
            url=chat_url,
            data=json.dumps(chat_payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=180) as resp:
            raw = resp.read().decode("utf-8")
        data = json.loads(raw)
        return str(data["choices"][0]["message"]["content"]).strip()
    except Exception as e:
        first_error = e

    # 2) Fallback to HF inference route.
    infer_model = urllib.parse.quote(model, safe="/")
    infer_url = f"https://router.huggingface.co/hf-inference/models/{infer_model}"
    infer_payload = {
        "inputs": prompt,
        "parameters": {
            "max_new_tokens": int(max_tokens),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "return_full_text": False,
        },
    }
    if stop:
        infer_payload["parameters"]["stop"] = stop

    try:
        req = urllib.request.Request(
            url=infer_url,
            data=json.dumps(infer_payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=180) as resp:
            raw = resp.read().decode("utf-8")
        data = json.loads(raw)
        if isinstance(data, dict):
            if "error" in data:
                raise RuntimeError(str(data["error"]))
            return str(data.get("generated_text", "")).strip()
        if isinstance(data, list) and data and isinstance(data[0], dict):
            return str(data[0].get("generated_text", "")).strip()
        return str(data).strip()
    except urllib.error.HTTPError as e:
        detail = ""
        try:
            detail = e.read().decode("utf-8")
        except Exception:
            detail = str(e)
        raise RuntimeError(
            f"HF inference failed for model '{model}' (HTTP {e.code}). "
            f"First chat attempt: {first_error!r}. "
            f"Set TSFM_HF_MODEL to a served model. Details: {detail}"
        ) from e


def _resolve_threads(n_threads: int | None) -> int:
    if n_threads and n_threads > 0:
        return n_threads
    cpu = os.cpu_count() or 4
    return max(1, cpu - 1)


def _get_llm(
    model_path: str,
    n_ctx: int = 4096,
    n_threads: int | None = None,
    n_gpu_layers: int = 0,
):
    from llama_cpp import Llama

    threads = _resolve_threads(n_threads)
    key = (model_path, n_ctx, threads, n_gpu_layers)
    llm = _MODEL_CACHE.get(key)
    if llm is not None:
        return llm

    llm = Llama(
        model_path=model_path,
        n_ctx=n_ctx,
        n_threads=threads,
        n_gpu_layers=n_gpu_layers,
        verbose=False,
    )
    _MODEL_CACHE[key] = llm
    return llm


def generate_answer(
    prompt: str,
    model_path: str | None = None,
    provider: str | None = None,
    hf_model: str | None = None,
    max_tokens: int = 512,
    temperature: float = 0.1,
    top_p: float = 0.95,
    stop: list[str] | None = None,
    n_ctx: int = 4096,
    n_threads: int | None = None,
    n_gpu_layers: int = 0,
) -> str:
    """Generate a completion using HF API or local llama-cpp."""
    provider = _normalize_provider(provider or os.getenv("TSFM_LLM_PROVIDER"))

    if provider == "hf":
        return _generate_with_hf_api(
            prompt=prompt,
            model=hf_model,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop,
        )

    resolved_model_path = model_path or os.getenv("TSFM_LLM_MODEL_PATH")
    if provider == "auto" and not resolved_model_path:
        return _generate_with_hf_api(
            prompt=prompt,
            model=hf_model,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop,
        )

    if not resolved_model_path:
        raise ValueError(
            "Missing model path. Set llm.model_path (Hydra) or TSFM_LLM_MODEL_PATH, "
            "or use llm.provider=hf with llm.hf_model / TSFM_HF_MODEL."
        )

    logger.info("Using local llama.cpp model: %s", resolved_model_path)

    try:
        llm = _get_llm(
            model_path=resolved_model_path,
            n_ctx=n_ctx,
            n_threads=n_threads,
            n_gpu_layers=n_gpu_layers,
        )
    except ModuleNotFoundError as exc:
        if provider == "local":
            raise ModuleNotFoundError(
                "llama_cpp is not installed but TSFM_LLM_PROVIDER=local. "
                "Install llama-cpp-python or switch to TSFM_LLM_PROVIDER=hf."
            ) from exc
        return _generate_with_hf_api(
            prompt=prompt,
            model=hf_model,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop,
        )
    response = llm(
        prompt,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        stop=stop,
    )
    text = response["choices"][0]["text"]
    return str(text).strip()
