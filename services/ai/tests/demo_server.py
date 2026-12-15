"""Run the API with fake audio + fake AI engines, for UI development without a mic or models.

    python tests/demo_server.py   ->  http://127.0.0.1:8765 (no token)
"""
import sys
import tempfile
from pathlib import Path

import uvicorn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).parent))

from fakes import FakeBackend, FakeEngines  # noqa: E402
from notetaker_ai.api import create_app  # noqa: E402
from notetaker_ai.config import Settings  # noqa: E402
from notetaker_ai.service import Service  # noqa: E402

root = Path(tempfile.mkdtemp(prefix="notetaker-demo-"))
svc = Service(root=root, settings=Settings(root / "settings.json"), engines=FakeEngines(), backend=FakeBackend())
uvicorn.run(create_app(svc, token=""), host="127.0.0.1", port=8765, log_level="warning")
