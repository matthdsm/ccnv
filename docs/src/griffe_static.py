"""Invoke Griffe with binary inspection disabled (-X) so .pyi stubs stay authoritative."""

from __future__ import annotations

import sys

from griffe import main


def run() -> int:
    """Forward CLI arguments to griffe while injecting -X after the subcommand."""
    argv = sys.argv[1:]
    if argv and argv[0] == "dump":
        return int(main(["dump", "-X", *argv[1:]]) or 0)
    return int(main(argv) or 0)


if __name__ == "__main__":
    raise SystemExit(run())
