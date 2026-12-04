"""
fozan/console.py — paksa output terminal ke UTF-8.

Windows console default-nya cp1252; begitu model menghasilkan karakter
non-ASCII, print() melempar UnicodeEncodeError dan CLI mati di tengah
jawaban. Satu fungsi ini mencegahnya.
"""
from __future__ import annotations

import sys


def enable_utf8() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
