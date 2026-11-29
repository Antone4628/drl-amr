"""Bridge roadmap B0.4: three readings of a process's own memory, and their control.

    python b04_mem.py
    python b04_mem.py --mib 512 --tolerance 0.05

`read()` returns, in bytes, for the calling process:

    rss         resident set size (psutil): every mapped page that is resident,
                pages shared with other processes included; macOS leaves a
                compressed page out of it
    uss         unique set size (psutil's memory_full_info): shared pages left out
    footprint   macOS's physical footprint, the figure Activity Monitor shows:
                shared pages left out, compressed pages kept in; read by
                proc_pid_rusage through ctypes
    ri_resident the resident size the same proc_pid_rusage call returns, printed
                beside psutil's rss as a check on the structure's layout
    maxrss      the peak resident set size (getrusage; bytes on macOS)

A reading that cannot be taken is None and prints as `-`. `system()` returns
the machine's memory and swap (psutil).

Run as a script, this file is signal I1's control: it reads, touches `--mib`
MiB of bytes that do not compress, reads again, and checks that footprint, uss
and rss each rose by that amount within `--tolerance`. It imports no juliacall.
"""

from __future__ import annotations

import argparse
import ctypes
import os
import resource
import sys

MIB = 1024 * 1024
RUSAGE_INFO_V2 = 2
KEYS = ("rss", "uss", "footprint", "ri_resident", "maxrss")
SYSTEM_KEYS = ("total", "available", "used", "swap_used")


class RusageInfoV2(ctypes.Structure):
    """`struct rusage_info_v2` of macOS's <sys/resource.h>, written from memory; I1 and ri_resident check it."""

    _fields_ = [
        ("ri_uuid", ctypes.c_uint8 * 16),
        ("ri_user_time", ctypes.c_uint64),
        ("ri_system_time", ctypes.c_uint64),
        ("ri_pkg_idle_wkups", ctypes.c_uint64),
        ("ri_interrupt_wkups", ctypes.c_uint64),
        ("ri_pageins", ctypes.c_uint64),
        ("ri_wired_size", ctypes.c_uint64),
        ("ri_resident_size", ctypes.c_uint64),
        ("ri_phys_footprint", ctypes.c_uint64),
        ("ri_proc_start_abstime", ctypes.c_uint64),
        ("ri_proc_exit_abstime", ctypes.c_uint64),
        ("ri_child_user_time", ctypes.c_uint64),
        ("ri_child_system_time", ctypes.c_uint64),
        ("ri_child_pkg_idle_wkups", ctypes.c_uint64),
        ("ri_child_interrupt_wkups", ctypes.c_uint64),
        ("ri_child_pageins", ctypes.c_uint64),
        ("ri_child_elapsed_abstime", ctypes.c_uint64),
        ("ri_diskio_bytesread", ctypes.c_uint64),
        ("ri_diskio_byteswritten", ctypes.c_uint64),
    ]


_LIBPROC: list = []


def _libproc():
    if not _LIBPROC:
        lib = None
        if sys.platform == "darwin":
            try:
                lib = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
                lib.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
                lib.proc_pid_rusage.restype = ctypes.c_int
            except (OSError, AttributeError):
                lib = None
        _LIBPROC.append(lib)
    return _LIBPROC[0]


def rusage_info() -> tuple[int | None, int | None]:
    """(physical footprint, resident size) of this process from proc_pid_rusage, or (None, None)."""
    lib = _libproc()
    if lib is None:
        return None, None
    info = RusageInfoV2()
    if lib.proc_pid_rusage(os.getpid(), RUSAGE_INFO_V2, ctypes.byref(info)) != 0:
        return None, None
    return int(info.ri_phys_footprint), int(info.ri_resident_size)


def read() -> dict[str, int | None]:
    """The readings of KEYS for the calling process."""
    out: dict[str, int | None] = dict.fromkeys(KEYS)
    try:
        import psutil

        proc = psutil.Process()
        out["rss"] = int(proc.memory_info().rss)
        try:
            out["uss"] = int(proc.memory_full_info().uss)
        except Exception:
            out["uss"] = None
    except Exception:
        pass
    out["footprint"], out["ri_resident"] = rusage_info()
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    out["maxrss"] = int(peak) if sys.platform == "darwin" else int(peak) * 1024
    return out


def system() -> dict[str, int | None]:
    """The machine's memory and swap, in bytes."""
    out: dict[str, int | None] = dict.fromkeys(SYSTEM_KEYS)
    try:
        import psutil

        vm = psutil.virtual_memory()
        out["total"], out["available"], out["used"] = int(vm.total), int(vm.available), int(vm.used)
        out["swap_used"] = int(psutil.swap_memory().used)
    except Exception:
        pass
    return out


def fields(values: dict, keys: tuple[str, ...] = KEYS) -> list[str]:
    """`key=value` strings, in MiB to one decimal, for one tab-separated line."""
    return [f"{k}_mib={'-' if values.get(k) is None else format(values[k] / MIB, '.1f')}" for k in keys]


def say(*parts: object) -> None:
    print(*parts, sep="\t", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mib", type=int, default=512)
    parser.add_argument("--tolerance", type=float, default=0.05)
    args = parser.parse_args(argv)

    import numpy as np

    say("mode", "mem_control", "pid", os.getpid(), "platform", sys.platform)
    say("record", "struct_bytes", ctypes.sizeof(RusageInfoV2))
    rng = np.random.default_rng(0)
    rng.integers(0, 256, size=MIB, dtype=np.uint8)
    before = read()
    say("mem", "before", *fields(before))
    block = rng.integers(0, 256, size=args.mib * MIB, dtype=np.uint8)
    after = read()
    say("mem", "after", *fields(after))
    say("record", "touched_mib", args.mib, "checksum", int(block[::4096].sum()))
    failures = 0
    want = args.mib * MIB
    for key in ("footprint", "uss", "rss"):
        if before[key] is None or after[key] is None:
            ok, detail = False, "unread"
        else:
            delta = after[key] - before[key]
            ok = abs(delta - want) <= args.tolerance * want
            detail = f"delta_mib={delta / MIB:.1f}"
        failures += not ok
        say("check", "I1", key, "OK" if ok else "FAIL", detail)
    if after["rss"] is not None and after["ri_resident"] is not None:
        say("record", "layout", "ri_resident_minus_rss_mib", f"{(after['ri_resident'] - after['rss']) / MIB:.1f}")
    del block
    say("mem", "released", *fields(read()))
    say("system", "now", *fields(system(), SYSTEM_KEYS))
    say("result", "mem_control", "OK" if failures == 0 else "FAIL", failures)
    say("mode_done", "mem_control")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
