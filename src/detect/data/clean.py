"""Text normalization applied identically to human and AI texts."""

from __future__ import annotations

import re
import unicodedata

_WS = re.compile(r"[ \t  -​　]+")
_NL = re.compile(r"\s*\n\s*")


def normalize_whitespace(text: str) -> str:
    """NFC-normalize, collapse runs of spaces/tabs, collapse blank lines to one newline, strip.

    Applied to every text regardless of class, so whitespace cannot be a shortcut.
    """
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _WS.sub(" ", text)
    text = _NL.sub("\n", text)
    return text.strip()
