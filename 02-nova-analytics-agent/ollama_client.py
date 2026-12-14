# ollama_client.py
# Satu pintu untuk SEMUA panggilan ke Ollama (SQL generator, chat, insight, dll).
#
# KENAPA: Ollama me-reload model kalau num_ctx / num_thread beda antar request.
# Dengan satu set opsi di sini, model tetap "hangat" di memori dan KV-cache
# prompt (bagian awal yang sama) bisa dipakai ulang antar pertanyaan.

from __future__ import annotations

import os
import threading
import time

import requests

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/chat")
MODEL_NAME = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")

# JANGAN diubah per-panggilan. Ubah di sini saja.
# num_ctx 8192: prompt SQL Server (agent.py) ~4-5 ribu token, jadi 4096 kepotong.
RUNNER_OPTIONS = {
    "num_ctx": 8192,
    "num_thread": 6,   # samakan dengan jumlah core fisik CPU lu
}
KEEP_ALIVE = "30m"     # model tidak di-unload selama 30 menit idle

_session = requests.Session()


def chat(
    messages: list[dict],
    *,
    temperature: float = 0.0,
    num_predict: int = 1024,
    timeout: int = 240,
    label: str = "LLM",
) -> str:
    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "stream": False,
        "keep_alive": KEEP_ALIVE,
        "options": {
            **RUNNER_OPTIONS,
            "temperature": temperature,
            "num_predict": num_predict,
        },
    }

    started = time.perf_counter()

    try:
        response = _session.post(OLLAMA_URL, json=payload, timeout=timeout)
    except requests.exceptions.Timeout as exc:
        waited = time.perf_counter() - started
        print(
            f"[OLLAMA:{label}] TIMEOUT setelah {waited:.0f}s "
            f"(batas {timeout}s, num_predict={num_predict}). "
            f"Cek `ollama ps`: apakah model berjalan di GPU atau CPU?"
        )
        raise TimeoutError(
            f"Ollama belum selesai menjawab dalam {timeout} detik "
            f"(model terlalu lambat untuk jawaban sepanjang ini)."
        ) from exc

    response.raise_for_status()
    data = response.json()
    elapsed = time.perf_counter() - started

    load_s = data.get("load_duration", 0) / 1e9
    prompt_s = data.get("prompt_eval_duration", 0) / 1e9
    gen_s = data.get("eval_duration", 0) / 1e9
    out_tok = data.get("eval_count", 0)
    speed = out_tok / gen_s if gen_s > 0 else 0

    print(
        f"[OLLAMA:{label}] total={elapsed:.1f}s "
        f"load={load_s:.1f}s "
        f"prompt_eval={prompt_s:.1f}s ({data.get('prompt_eval_count', 0)} tok) "
        f"generate={gen_s:.1f}s ({out_tok} tok, {speed:.1f} tok/s)"
    )

    return data["message"]["content"].strip()


def warm_up() -> None:
    """Load model ke memori tanpa menunggu pertanyaan pertama."""
    try:
        chat(
            [{"role": "user", "content": "ok"}],
            num_predict=1,
            timeout=180,
            label="WARMUP",
        )
    except Exception as exc:  # Ollama belum jalan -> jangan bikin app crash
        print(f"[OLLAMA:WARMUP] dilewati: {exc}")


def warm_up_background() -> threading.Thread:
    thread = threading.Thread(target=warm_up, daemon=True)
    thread.start()
    return thread