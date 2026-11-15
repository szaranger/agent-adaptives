#!/usr/bin/env python3
"""End-to-end validation: run scripts/examples and generate reproducible artifacts."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent_adaptives.cli import run_validation


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="End-to-end validation for agent-adaptives")
    p.add_argument("--skip-examples", action="store_true", help="Skip running example scripts")
    p.add_argument("--skip-tests", action="store_true", help="Skip running unit tests")
    args = p.parse_args(argv)
    return run_validation(root=ROOT, skip_examples=args.skip_examples, skip_tests=args.skip_tests)


if __name__ == "__main__":
    raise SystemExit(main())
