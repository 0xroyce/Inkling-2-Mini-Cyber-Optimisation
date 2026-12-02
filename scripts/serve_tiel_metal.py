#!/usr/bin/env python3
"""
Non-invasive MTPLX launcher that injects our custom zero-copy Apple Silicon
Metal Whole-MoE Fusion kernel (`scripts/oq4e_metal_moe.py`) into BOTH in-process
commands (`mtplx chat`/`tune`) and spawned server subprocesses (`mtplx serve`)
via `PYTHONPATH=scripts/metal_hook` (zero edits to `.venv` site-packages!).

Usage (drop-in replacement for `mtplx`):
    .venv/bin/python scripts/serve_tiel_metal.py serve --model /abs/path/to/model ...

Environment toggles:
    OQ4E_METAL_MOE=1          Enable custom oQ4e Whole-MoE Metal kernel (default: 1)
    OQ4E_METAL_MOE_MAX_ROWS=4 Max decode/verify rows fused by Metal kernel (default: 4)
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def _arm_environment() -> None:
    enabled = os.environ.get("OQ4E_METAL_MOE", "1").strip().lower() not in {
        "0", "false", "off", "no",
    }
    scripts_dir = Path(__file__).resolve().parent
    hook_dir = str(scripts_dir / "metal_hook")

    if not enabled:
        os.environ["OQ4E_METAL_MOE"] = "0"
        print("[oq4e-metal-moe] disabled via OQ4E_METAL_MOE=0", file=sys.stderr, flush=True)
        return

    os.environ["OQ4E_METAL_MOE"] = "1"
    existing_pp = os.environ.get("PYTHONPATH", "")
    pp_parts = [p for p in existing_pp.split(os.pathsep) if p]
    if hook_dir not in pp_parts:
        os.environ["PYTHONPATH"] = os.pathsep.join([hook_dir, *pp_parts])

    # Also arm the current process (in case mtplx runs in-process without spawning)
    if hook_dir not in sys.path:
        sys.path.insert(0, hook_dir)
    import sitecustomize  # noqa: F401


def main() -> None:
    _arm_environment()
    from mtplx.cli import main as mtplx_main
    sys.exit(mtplx_main())


if __name__ == "__main__":
    main()
