#!/usr/bin/env python3
"""CLI script: list promoted skills or render Skill Box context."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent_adaptives.cli import main


if __name__ == "__main__":
    raise SystemExit(main(["skills", *sys.argv[1:]]))
