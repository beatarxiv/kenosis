"""Module entrypoint for `python3 -m kolmolib` and `score.pyz`."""

from __future__ import annotations

from kolmolib.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
