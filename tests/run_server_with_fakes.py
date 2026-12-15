"""Starts the real MCP server process with fake retrieval modules (used by the
stdio integration test). FAKE_MODE=fail makes every backend call raise."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import fake_backend  # noqa: E402

fake_backend.install(fail=os.environ.get("FAKE_MODE") == "fail")

from backend import mcp_server  # noqa: E402

mcp_server.main()
