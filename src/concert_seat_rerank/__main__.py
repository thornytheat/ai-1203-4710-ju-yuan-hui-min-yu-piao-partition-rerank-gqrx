from __future__ import annotations

import os
import sys

from concert_seat_rerank.cli_runner import main


def _ensure_utf8_streams() -> None:
    os.environ.setdefault("PYTHONUTF8", "1")
    for pipe in (sys.stdout, sys.stderr):
        reconf = getattr(pipe, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8")
            except OSError:
                pass


def launch() -> int:
    _ensure_utf8_streams()
    try:
        return main(sys.argv[1:])
    except KeyboardInterrupt:
        return 130
    except BrokenPipeError:
        return 0


if __name__ == "__main__":
    raise SystemExit(launch())
