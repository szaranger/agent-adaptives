#!/usr/bin/env python3
"""CLI script: route/generate with base or adapted model runners."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent_adaptives.cli import main


if __name__ == "__main__":
    raise SystemExit(main(["model-generate", *sys.argv[1:]]))
