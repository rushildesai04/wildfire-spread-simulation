#!/usr/bin/env python3
"""Apply the macOS arm64 build fixes to a freshly cloned command-line FARSITE tree.

The upstream source (github.com/mbedward/farsite, pinned in install.sh) builds cleanly on
Linux/GCC but not under Apple clang on macOS arm64, and crashes on any fire that reaches the
landscape boundary. This script applies five minimal, behaviour-preserving fixes, exactly and
idempotently (it is a no-op if already applied and fails loudly if a target is missing, so a
silent partial patch can never happen):

  1. Makefile: add ``-Wno-c++11-narrowing`` (clang errors, GCC warns, on narrowing in
     brace-init lists in fsxwmech.cpp). Also add ``-O2`` for a faster simulator.
  2. src/Farsite5.cpp: ``<sys/sendfile.h>`` is Linux-only; drop the include.
  3. src/Farsite5.cpp: replace the Linux ``sendfile(2)`` call in CopyFile() with a portable
     read/write loop (macOS ``sendfile`` has a socket-only signature).
  4. src/Farsite5.cpp: two clang hard errors -- an ordered comparison of a ``double*`` with
     ``0`` (-> explicit NULL check) and ``return (long) NULL;`` from a ``long*`` function
     (GetElevAddress -> ``return NULL;``).
  5. src/Farsite5.cpp: clamp the station-grid cell index in GetStationNumber so a coordinate
     on the far landscape edge (any fire reaching the domain boundary) does not index past
     grid.Grid[] -> read garbage -> dereference station -1 -> SIGSEGV in GetWindSpeed.

Usage: python3 apply_macos_patches.py <farsite_src_root>
where <farsite_src_root> is the clone root (containing the ``src/`` directory).
"""

from __future__ import annotations

import sys
from pathlib import Path

MAKEFILE_OLD = "CFLAGS=-c -std=c++11 -g -Wall -DUNIX -Wno-deprecated"
MAKEFILE_NEW = "CFLAGS=-c -std=c++11 -g -O2 -Wall -DUNIX -Wno-deprecated -Wno-c++11-narrowing"

INCLUDE_OLD = "#include <sys/sendfile.h>"
INCLUDE_NEW = "/* sys/sendfile.h removed: Linux-only, unused on macOS (see CopyFile patch) */"

SENDFILE_OLD = "    sendfile(write_fd, read_fd, &offset, stat_buf.st_size);"
SENDFILE_NEW = (
    "    /* macOS arm64 portability: sendfile(2) is Linux-specific with this signature. */\n"
    "    (void) offset;\n"
    "    {\n"
    "        char _cpbuf[65536];\n"
    "        ssize_t _nread;\n"
    "        while ((_nread = read(read_fd, _cpbuf, sizeof _cpbuf)) > 0) {\n"
    "            char *_cpp = _cpbuf;\n"
    "            ssize_t _nwrit;\n"
    "            while (_nread > 0 && (_nwrit = write(write_fd, _cpp, _nread)) > 0) {\n"
    "                _nread -= _nwrit;\n"
    "                _cpp += _nwrit;\n"
    "            }\n"
    "        }\n"
    "    }"
)

PERIM_OLD = "                if (perimeter1[NumFire] && perimeter1[NumFire] > 0)"
PERIM_NEW = "                if (perimeter1[NumFire] != NULL)"

ELEVADDR_OLD = (
    "long* Farsite5::GetElevAddress(long Num)\n{\n\tif (!GroundElev)\n\t\treturn (long) NULL;"
)
ELEVADDR_NEW = "long* Farsite5::GetElevAddress(long Num)\n{\n\tif (!GroundElev)\n\t\treturn NULL;"

# Robustness fix (not macOS-specific, but required for real fires): GetStationNumber does not
# clamp the station-grid index, so a perimeter/ignition coordinate ON the far landscape edge
# (x==HiEast or y==HiNorth) indexes one cell past grid.Grid[]. With the default 1x1 station
# grid that reads uninitialised memory, returns 0, and the caller dereferences station -1
# (SIGSEGV in GetWindSpeed). Any fire that reaches the domain boundary triggers it. Clamp the
# cell index to the grid; for the uniform single-station grid every cell maps to station 1.
STATIONGRID_OLD = (
    "\tlong XCell = (long)((xpt - GetLoEast()) / grid.Width);\n"
    "\tlong YCell = (long)((ypt - GetLoNorth()) / grid.Height);\n"
    "\tlong CellNum = XCell + YCell* grid.XDim;"
)
STATIONGRID_NEW = (
    "\tlong XCell = (long)((xpt - GetLoEast()) / grid.Width);\n"
    "\tlong YCell = (long)((ypt - GetLoNorth()) / grid.Height);\n"
    "\t/* macOS/robustness patch: clamp to the station grid so coordinates on the far\n"
    "\t   landscape boundary (fires reaching the domain edge) don't index past grid.Grid. */\n"
    "\tif (XCell < 0) XCell = 0;\n"
    "\tif (XCell > grid.XDim - 1) XCell = grid.XDim - 1;\n"
    "\tif (YCell < 0) YCell = 0;\n"
    "\tif (YCell > grid.YDim - 1) YCell = grid.YDim - 1;\n"
    "\tlong CellNum = XCell + YCell* grid.XDim;"
)


def _patch_file(path: Path, edits: list[tuple[str, str]], line_ending: str) -> int:
    """Apply (old -> new) edits to a file, preserving its line endings. Idempotent.

    ``old``/``new`` are written with ``\\n``; this converts them to the file's actual
    ``line_ending`` first. Returns the number of edits newly applied.
    """
    text = path.read_text(newline="")  # keep original newlines verbatim
    applied = 0
    for old_raw, new_raw in edits:
        old = old_raw.replace("\n", line_ending)
        new = new_raw.replace("\n", line_ending)
        if new in text and old not in text:
            continue  # already patched
        count = text.count(old)
        if count == 0:
            raise SystemExit(f"patch target not found in {path.name}: {old_raw.splitlines()[0]!r}")
        if count > 1:
            raise SystemExit(f"patch target is ambiguous ({count}x) in {path.name}: {old_raw!r}")
        text = text.replace(old, new)
        applied += 1
    path.write_text(text, newline="")
    return applied


def _detect_line_ending(path: Path) -> str:
    sample = path.read_bytes()[:65536]
    return "\r\n" if b"\r\n" in sample else "\n"


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(f"usage: {argv[0]} <farsite_src_root>", file=sys.stderr)
        return 2
    root = Path(argv[1]).resolve()
    makefile = root / "src" / "Makefile"
    farsite_cpp = root / "src" / "Farsite5.cpp"
    for p in (makefile, farsite_cpp):
        if not p.is_file():
            print(f"expected source file not found: {p}", file=sys.stderr)
            return 2

    total = 0
    total += _patch_file(makefile, [(MAKEFILE_OLD, MAKEFILE_NEW)], _detect_line_ending(makefile))
    total += _patch_file(
        farsite_cpp,
        [
            (INCLUDE_OLD, INCLUDE_NEW),
            (SENDFILE_OLD, SENDFILE_NEW),
            (PERIM_OLD, PERIM_NEW),
            (ELEVADDR_OLD, ELEVADDR_NEW),
            (STATIONGRID_OLD, STATIONGRID_NEW),
        ],
        _detect_line_ending(farsite_cpp),
    )
    print(f"macOS patches: {total} edit(s) newly applied (idempotent).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
