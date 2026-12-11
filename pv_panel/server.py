"""面板 HTTP 服务：stdlib http.server，无第三方 Web 依赖。

路由：
  GET  /                     面板页面
  GET  /app.js /styles.css   前端资源
  GET  /api/overview         样本库 / 站点 / 20 场阵雨元信息与口径
  POST /api/backtest         提交三方回测任务（配比、轮数、席位数）
  GET  /api/jobs/<id>        轮询任务进度与结果
"""

from __future__ import annotations

import argparse
import json
import threading
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from . import config as C
from .data import dataset_overview, ensure_dataset, load_library, load_showers
from .experiment import run_backtest

WEB_DIR = Path(__file__).resolve().parent / "web"
_CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
}


class JobManager:
    def __init__(self) -> None:
        self._jobs: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()
        self._lib = None
        self._showers = None

    def _assets(self) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        if self._lib is None:
            self._lib = load_library()
            self._showers = load_showers()
        return self._lib, self._showers  # type: ignore[return-value]

    def start_backtest(self, params: dict[str, Any]) -> str:
        job_id = uuid.uuid4().hex[:12]
        job = {
            "id": job_id,
            "status": "running",
            "progress": 0.0,
            "stage": "排队中…",
            "params": params,
            "result": None,
            "error": None,
        }
        with self._lock:
            self._jobs[job_id] = job
        thread = threading.Thread(target=self._run, args=(job_id, params), daemon=True)
        thread.start()
        return job_id

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return dict(job) if job is not None else None

    def _run(self, job_id: str, params: dict[str, Any]) -> None:
        job = self._jobs[job_id]
        try:
            lib, showers = self._assets()

            def progress(frac: float, stage: str) -> None:
                job["progress"] = round(float(frac), 4)
                job["stage"] = stage

            result = run_backtest(
                lib,
                showers,
                sunny_per_rain=int(params["sunny_per_rain"]),
                epochs=int(params["epochs"]),
                seats=int(params["seats"]),
                progress=progress,
            )
            job["result"] = result
            job["progress"] = 1.0
            job["stage"] = "回测完成"
            job["status"] = "done"
        except Exception:  # noqa: BLE001 - 面板需要把异常回传前端
            job["status"] = "error"
            job["error"] = traceback.format_exc()
            job["stage"] = "任务失败"


JOB_MANAGER = JobManager()


class PanelHandler(BaseHTTPRequestHandler):
    server_version = "PvPanel/1.0"

    def log_message(self, fmt: str, *args: Any) -> None:  # 精简日志
        print(f"[panel] {self.address_string()} {fmt % args}")

    def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_static(self, name: str) -> None:
        candidate = (WEB_DIR / name).resolve()
        web_root = WEB_DIR.resolve()
        if not candidate.is_relative_to(web_root) or not candidate.is_file():
            self._send_json({"error": "not found", "path": name}, status=404)
            return
        body = candidate.read_bytes()
        ctype = _CONTENT_TYPES.get(candidate.suffix, "application/octet-stream")
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            self._send_static("index.html")
        elif path in ("/app.js", "/styles.css"):
            self._send_static(path.lstrip("/"))
        elif path == "/api/overview":
            try:
                self._send_json(dataset_overview())
            except Exception as exc:  # noqa: BLE001
                self._send_json({"error": repr(exc)}, status=500)
        elif path.startswith("/api/jobs/"):
            job_id = path.rsplit("/", 1)[-1]
            job = JOB_MANAGER.get(job_id)
            if job is None:
                self._send_json({"error": "job not found"}, status=404)
            else:
                self._send_json(job)
        elif path == "/api/health":
            self._send_json({"ok": True})
        else:
            self._send_json({"error": "not found", "path": path}, status=404)

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path != "/api/backtest":
            self._send_json({"error": "not found"}, status=404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            params = json.loads(raw.decode("utf-8") or "{}")
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            self._send_json({"error": f"bad json: {exc}"}, status=400)
            return

        ratio = int(params.get("sunny_per_rain", C.DEFAULT_SUNNY_PER_RAIN))
        epochs = int(params.get("epochs", C.EPOCHS))
        seats = int(params.get("seats", C.N_SEATS))
        ratio = max(1, min(40, ratio))
        epochs = max(1, min(20, epochs))
        if seats not in (2, 4, 8):
            seats = C.N_SEATS
        job_id = JOB_MANAGER.start_backtest(
            {"sunny_per_rain": ratio, "epochs": epochs, "seats": seats}
        )
        self._send_json({"job_id": job_id})


def main() -> int:
    parser = argparse.ArgumentParser(description="日内出力训练面板")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    ensure_dataset()
    server = ThreadingHTTPServer((args.host, args.port), PanelHandler)
    print(f"日内出力训练面板已启动: http://{args.host}:{args.port}")
    print("按 Ctrl+C 停止。")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n停止面板。")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
