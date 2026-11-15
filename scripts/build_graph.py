#!/usr/bin/env python3
"""CLI script: build a code knowledge graph from a codebase."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent_adaptives.cli import main


if __name__ == "__main__":
    raise SystemExit(main(["graph-build", *sys.argv[1:]]))
