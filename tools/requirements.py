"""Prints the package list for GitHub to install: requirements-lock.txt (your laptop's exact versions,
from pip freeze) if it exists, else requirements.txt. Reads any encoding PowerShell may have saved it in
(UTF-16 or UTF-8, with or without a byte-order mark) and drops Windows-only packages."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WINDOWS_ONLY = {"pywin32", "pypiwin32", "pywinpty", "wmi", "comtypes", "winshell", "colorama"}


def read_any(p):
    b = p.read_bytes()
    if b[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return b.decode("utf-16")
    if b[:3] == b"\xef\xbb\xbf":
        return b[3:].decode("utf-8")
    if len(b) > 1 and b[1:2] == b"\x00":            # UTF-16 without a byte-order mark
        return b.decode("utf-16-le")
    return b.decode("utf-8", errors="replace")


src = ROOT / "requirements-lock.txt"
if not src.exists():
    src = ROOT / "requirements.txt"
lines = []
for line in read_any(src).splitlines():
    line = line.strip()
    if not line or line.startswith("#"):
        continue
    name = re.split(r"[=<>!~ \[;@]", line, maxsplit=1)[0].strip().lower()
    if name in WINDOWS_ONLY or " @ file:" in line:      # Windows-only, or a local file path from the laptop
        continue
    lines.append(line)
if not lines:
    raise SystemExit(f"{src.name} has no packages in it")
print("\n".join(lines))
