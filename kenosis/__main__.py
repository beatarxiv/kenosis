"""Module entrypoint for `python3 -m kenosis` and `score.pyz`."""

from __future__ import annotations

from kenosis.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
