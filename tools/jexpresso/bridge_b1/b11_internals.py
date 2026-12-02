"""Bridge B1.1: the internals check of the glue package (signal D1).

The solver contract v2, section 8, condition 1: every name the glue reaches
inside Jexpresso, GridapP4est, P4est_wrapper or Pkg is reached in one file,
``src/internals.jl``. This reads every ``.jl`` file under the package's ``src``
directory, comments and strings included, and looks for a qualified name of
one of those four modules (``Jexpresso.x``) or a selective import from one
(``using Jexpresso: x``). Each one found in ``internals.jl`` is listed as a
``reach`` line: that list is what the rebase's twin-drift survey reads. One
found in any other file is a ``stray`` line and fails the check. No Julia.

    python b11_internals.py /path/to/JexpressoGlue/src
"""

import argparse
import re
import sys
from pathlib import Path

MODULES = ("Jexpresso", "GridapP4est", "P4est_wrapper", "Pkg")
HOME = "internals.jl"
NAMES = "|".join(MODULES)
QUALIFIED = re.compile(rf"(?<![A-Za-z0-9_.])(?:{NAMES})(?:\.[A-Za-z_@][A-Za-z0-9_!]*)+")
SELECTIVE = re.compile(rf"\b(?:using|import)\s+(?:{NAMES})\s*:")


def line(*parts):
    print("\t".join(str(p) for p in parts), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("src", help="the glue package's src directory")
    args = parser.parse_args()

    src = Path(args.src)
    files = sorted(src.rglob("*.jl"))
    if not (src / HOME).is_file():
        line("refused", "no_internals_file", src / HOME)
        return 2

    reaches = 0
    strays = 0
    for path in files:
        relative = path.relative_to(src).as_posix()
        for number, text in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            found = QUALIFIED.findall(text) + SELECTIVE.findall(text)
            for name in found:
                if relative == HOME:
                    reaches += 1
                    line("reach", relative, number, name.strip())
                else:
                    strays += 1
                    line("stray", relative, number, name.strip(), text.strip())

    line("record", "files_read", len(files), ",".join(p.relative_to(src).as_posix() for p in files))
    line("record", "reaches", reaches)
    line("check", "D1", "OK" if strays == 0 else "FAIL", "strays", strays)
    line("result", "internals", "OK" if strays == 0 else "FAIL", strays)
    return 0 if strays == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
