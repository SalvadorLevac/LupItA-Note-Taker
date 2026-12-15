"""Entry point: `python -m notetaker_ai --port 8765`. The desktop app starts this as a sidecar."""
from __future__ import annotations

import argparse
import logging
import os

import uvicorn

from .api import create_app
from .config import data_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="NoteTaker local AI service")
    parser.add_argument("--port", type=int, default=int(os.environ.get("NOTETAKER_PORT", "8765")))
    parser.add_argument("--token", default=os.environ.get("NOTETAKER_TOKEN", ""),
                        help="shared secret the UI must send (set by the desktop app)")
    args = parser.parse_args()
    log_file = data_dir() / "service.log"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(log_file, encoding="utf-8")])
    log = logging.getLogger("notetaker_ai")
    from .engines.stt import register_nvidia_dlls

    register_nvidia_dlls()
    print(f"NoteTaker AI service starting… (log file: {log_file})", flush=True)
    try:
        app = create_app(token=args.token)
    except Exception:
        log.exception("The service could not start")
        raise
    print(f"Ready: http://127.0.0.1:{args.port}  (keep this window open; Ctrl+C to stop)", flush=True)
    # 127.0.0.1 only: the service is never reachable from the network
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
