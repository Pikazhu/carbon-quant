from __future__ import annotations

import argparse
import sys
from pathlib import Path

import uvicorn

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from carbon_quant.api.app import app
from carbon_quant.config import get_settings
from carbon_quant.explorer import get_explorer_engine


def main() -> None:
    parser = argparse.ArgumentParser(description="Start CarbonQuant API & Web Workbench Server")
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--start-explorer-daemon", action="store_true", help="Auto-start background compute explorer thread")
    args = parser.parse_args()

    settings = get_settings()
    host = args.host or settings.host
    port = args.port or settings.port

    if args.start_explorer_daemon:
        get_explorer_engine().start_daemon()

    print(f"Starting CarbonQuant Server at http://{host}:{port} ...")
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
