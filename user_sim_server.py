#!/usr/bin/env python3
"""Lightweight local HTTP User Simulator server for tau-bench (zero external API required).

Runs Qwen3-8B (or Qwen3.5-9B) in deterministic non-thinking mode (temperature=0.0)
on a dedicated GPU (e.g. GPU 6) so multiple Agent GPUs can query it concurrently.
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_MODEL = Path("/mnt/docker-data/liuxiaoyu/models/Qwen3-8B")


class LocalChatEngine:
    def __init__(self, model_dir: Path, device: str = "cuda:0"):
        self.model_dir = str(model_dir)
        self.device = device
        self.lock = threading.Lock()
        print(f"[USER_SIM] Loading {model_dir} on {device}...", flush=True)
        t0 = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_dir,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map=device,
            local_files_only=True,
        ).eval()
        print(f"[USER_SIM] Ready in {time.perf_counter() - t0:.1f}s", flush=True)

    @torch.inference_mode()
    def chat(self, messages: list[dict[str, str]], max_new_tokens: int = 256, temperature: float = 0.0) -> str:
        with self.lock:
            try:
                prompt = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                prompt = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
            in_len = inputs["input_ids"].shape[1]
            gen_kwargs = {
                "max_new_tokens": int(max_new_tokens),
                "use_cache": True,
                "pad_token_id": self.tokenizer.eos_token_id,
            }
            if temperature <= 0.0:
                gen_kwargs["do_sample"] = False
            else:
                gen_kwargs["do_sample"] = True
                gen_kwargs["temperature"] = float(temperature)
                gen_kwargs["top_p"] = 0.95
            out = self.model.generate(**inputs, **gen_kwargs)
            gen_ids = out[0, in_len:]
            text = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            # Defensive strip if a model ever emits <think>...</think>
            if "</think>" in text:
                text = text.split("</think>", 1)[1].strip()
            return text


def make_handler(engine: LocalChatEngine):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return  # quiet access logs

        def _send_json(self, code: int, payload: dict):
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "model": engine.model_dir})
            else:
                self._send_json(404, {"error": "not_found"})

        def do_POST(self):
            if self.path != "/chat":
                self._send_json(404, {"error": "not_found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            try:
                req = json.loads(raw.decode("utf-8"))
                messages = req["messages"]
                max_new_tokens = int(req.get("max_new_tokens", 256))
                temperature = float(req.get("temperature", 0.0))
                content = engine.chat(messages, max_new_tokens=max_new_tokens, temperature=temperature)
                self._send_json(200, {"content": content})
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18960)
    args = ap.parse_args()

    engine = LocalChatEngine(args.model, device="cuda:0")
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    print(f"[USER_SIM] Serving on http://{args.host}:{args.port} (GET /health, POST /chat)", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
