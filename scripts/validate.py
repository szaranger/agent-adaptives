#!/usr/bin/env python3
"""End-to-end validation: run scripts/examples and generate reproducible artifacts."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent_adaptives.cli import run_validation


def main() -> int:
    return run_validation(root=ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
