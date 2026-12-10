"""OpenAI-compatible proxy in front of SiliconFlow, with pacing and retries.

Why:
  * Free tier enforces a low requests-per-minute ceiling; a naive client gets 429s
    and long frameworks (LightRAG / GraphRAG) abort.
  * Reasoning models burn the token budget on hidden thinking unless told not to.
    Here `enable_thinking: false` is injected by default (override with
    `--thinking-budget N`).

Endpoints: /v1/chat/completions, /v1/embeddings, /v1/models (stats only).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

UPSTREAM = "https://api.siliconflow.cn/v1"
KEY = os.environ["SF_KEY"].strip()
STATS = {"chat": 0, "embed": 0, "retries": 0, "errors": 0}
LOCK = threading.Lock()
PACER = threading.Lock()
LAST_CALL = [0.0]
CONFIG = {"min_interval": 6.0, "thinking_budget": 0, "retries": 40}


def pace():
    """Never issue upstream calls faster than one per `min_interval` seconds."""
    with PACER:
        delta = time.time() - LAST_CALL[0]
        wait = CONFIG["min_interval"] - delta
        if wait > 0:
            time.sleep(wait)
        LAST_CALL[0] = time.time()


def forward(path: str, payload: dict) -> tuple[int, bytes]:
    body = json.dumps(payload).encode()
    last = None
    for attempt in range(CONFIG["retries"]):
        pace()
        req = urllib.request.Request(
            UPSTREAM + path, data=body,
            headers={"Authorization": "Bearer " + KEY, "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as exc:
            data = exc.read()
            last = exc.code
            if exc.code in (429, 500, 502, 503, 504):
                with LOCK:
                    STATS["retries"] += 1
                time.sleep(5 + attempt * 0.5 + random.uniform(0, 2))
                continue
            return exc.code, data
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(min(10, 2 + attempt))
    with LOCK:
        STATS["errors"] += 1
    return 503, json.dumps({"error": f"proxy gave up: {last}"}).encode()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _send(self, code, body):
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        with LOCK:
            n = dict(STATS)
        self._send(200, json.dumps({"object": "list", "data": [], "stats": n}).encode())

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        try:
            payload = json.loads(self.rfile.read(n) or b"{}")
        except json.JSONDecodeError:
            self._send(400, b'{"error":"bad json"}')
            return
        if "embeddings" in self.path:
            with LOCK:
                STATS["embed"] += 1
            code, body = forward("/embeddings", payload)
        else:
            if CONFIG["thinking_budget"]:
                payload.setdefault("thinking_budget", CONFIG["thinking_budget"])
            else:
                payload.setdefault("enable_thinking", False)
            with LOCK:
                STATS["chat"] += 1
            code, body = forward("/chat/completions", payload)
        self._send(code, body)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8901)
    ap.add_argument("--min-interval", type=float, default=6.0)
    ap.add_argument("--thinking-budget", type=int, default=0)
    a = ap.parse_args()
    CONFIG["min_interval"] = a.min_interval
    CONFIG["thinking_budget"] = a.thinking_budget
    print(f"siliconflow proxy on :{a.port} interval={a.min_interval}s thinking={a.thinking_budget or 'off'}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()
