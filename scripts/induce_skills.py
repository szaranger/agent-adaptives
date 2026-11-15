#!/usr/bin/env python3
"""CLI script: induce skill drafts from agent traces."""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running from repo without installation.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent_adaptives.cli import main


if __name__ == "__main__":
    raise SystemExit(main(["induce", *sys.argv[1:]]))
