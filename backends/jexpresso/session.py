"""Starting Julia for the Jexpresso backend, and fetching the glue's functions.

An entry script calls start_julia() before anything imports numpy or torch,
then glue_handles(), and hands the result to JexpressoBackend
(backends/jexpresso/backend.py). This module imports neither numpy nor
juliacall at its top, so importing it is always safe.

The rules behind the checks are JEXPRESSO_BRIDGE_ENVIRONMENT.md section 1.3:
juliacall is never imported without its six variables, it is imported before
numpy and torch, and its version is the one Jexpresso's manifest fixes.
"""
from __future__ import annotations

import os
import sys

# The six variables juliacall is never imported without.
REQUIRED = (
    "PYTHON_JULIACALL_EXE",
    "PYTHON_JULIACALL_PROJECT",
    "JULIA_LOAD_PATH",
    "JULIA_CONDAPKG_BACKEND",
    "PYTHON_JULIACALL_STARTUP_FILE",
    "PYTHON_JULIACALL_THREADS",
)
JULIACALL_VERSION = "0.9.36"
# The glue's functions the backend calls, each fetched once and kept.
GLUE_NAMES = (
    "load_case", "build_mesh", "start_run", "reset_run", "mesh_state", "apply_marks", "adapt_report", "dry_run",
    "error_names", "aux_names", "compute_error", "step_interval", "failure_message", "ic_table", "get_snapshot",
)


def start_julia():
    """Import juliacall under its rules and return its Main module.

    Raises:
        RuntimeError: If one of the six variables is unset, if numpy or
            torch was imported before juliacall, if juliacall is not the
            pinned version, or if the import handed control to juliapkg.
    """
    missing = [name for name in REQUIRED if not os.environ.get(name)]
    if missing:
        raise RuntimeError(f"juliacall's variables are not set: {missing}")
    early = [name for name in ("numpy", "torch") if name in sys.modules]
    if early and "juliacall" not in sys.modules:
        raise RuntimeError(f"{early} imported before juliacall: call start_julia() first")

    import juliacall

    version = getattr(juliacall, "__version__", "unknown")
    if version != JULIACALL_VERSION:
        raise RuntimeError(f"juliacall is {version}, expected {JULIACALL_VERSION}")
    if "juliapkg" in sys.modules:
        raise RuntimeError("juliapkg was imported: juliacall did not take Julia from its variables")
    return juliacall.Main


def glue_handles(jl) -> dict:
    """Load JexpressoGlue in Julia and return its functions by name.

    Args:
        jl: juliacall's Main module, as start_julia() returns it.
    """
    jl.seval("using JexpressoGlue")
    return {name: jl.seval("JexpressoGlue." + name) for name in GLUE_NAMES}