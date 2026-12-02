"""
Auto-loaded via PYTHONPATH by `scripts/serve_tiel_metal.py` so both in-process
commands (`mtplx chat`) and spawned daemon/server child processes (`mtplx serve`)
install our custom zero-copy Apple Silicon Metal Whole-MoE v7 kernel cleanly
without modifying `.venv` site-packages.

Controlled strictly by `OQ4E_METAL_MOE=1` (default off if unset).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def _maybe_arm_oq4e_metal_moe() -> None:
    if os.environ.get("OQ4E_METAL_MOE", "").strip().lower() not in {"1", "true", "yes", "on"}:
        return

    scripts_dir = str(Path(__file__).resolve().parent.parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)

    max_rows = int(os.environ.get("OQ4E_METAL_MOE_MAX_ROWS", "4"))

    # Install a lazy import hook on `mtplx.runtime` so we don't import MLX in
    # processes that never load a model (e.g. CLI wrapper / parent launcher).
    import importlib.abc
    import importlib.machinery

    def _wrap_runtime_module(mod) -> None:
        if getattr(mod, "_oq4e_metal_moe_wrapped", False):
            return
        orig_load = getattr(mod, "load", None)
        if not callable(orig_load):
            return

        def _wrapped_load(*args, **kwargs):
            runtime = orig_load(*args, **kwargs)
            model = getattr(runtime, "model", None)
            if model is not None:
                from oq4e_metal_moe import install_oq4e_metal_moe
                patched = install_oq4e_metal_moe(model, max_fused_rows=max_rows)
                print(
                    f"[oq4e-metal-moe] patched={patched} blocks (zero-copy v7, max_rows={max_rows})",
                    file=sys.stderr,
                    flush=True,
                )
            return runtime

        mod.load = _wrapped_load
        mod._oq4e_metal_moe_wrapped = True

    class _RuntimeLoaderWrapper(importlib.abc.Loader):
        def __init__(self, orig_loader):
            self._orig = orig_loader

        def create_module(self, spec):
            return self._orig.create_module(spec) if hasattr(self._orig, "create_module") else None

        def exec_module(self, module):
            self._orig.exec_module(module)
            _wrap_runtime_module(module)

    class _RuntimeFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname != "mtplx.runtime":
                return None
            # Remove ourselves temporarily to avoid recursion
            sys.meta_path.remove(self)
            try:
                spec = importlib.util.find_spec(fullname)
                if spec is not None and spec.loader is not None:
                    spec.loader = _RuntimeLoaderWrapper(spec.loader)
                return spec
            finally:
                sys.meta_path.insert(0, self)

    if "mtplx.runtime" in sys.modules:
        _wrap_runtime_module(sys.modules["mtplx.runtime"])
    else:
        import importlib.util
        sys.meta_path.insert(0, _RuntimeFinder())


_maybe_arm_oq4e_metal_moe()
