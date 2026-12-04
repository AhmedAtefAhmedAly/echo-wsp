"""Leak control: strings that would reveal the model, the project or the host must never reach the LLM.
`clean` redacts them from tool outputs before they are sent; `scan` checks everything that was sent."""
import getpass
import re
import socket
from pathlib import Path

from wsp import registry
from wsp.paths import ROOT

REDACTED = "[redacted]"


def deny_strings(model_names=True):
    """`model_names=False` for experiments that tell the model what it is (repair): only the host is hidden."""
    out = {str(ROOT), ROOT.name, str(Path.home()), getpass.getuser(), socket.gethostname()}
    if model_names:
        reg = registry.load()
        out |= set(reg)                                                  # registry keys = model names
        out |= {Path(e["checkpoint"]).name for e in reg.values()}       # checkpoint file names
    return sorted((s for s in out if len(s) >= 4), key=len, reverse=True)


def _pattern(strings):
    return re.compile("|".join(re.escape(s) for s in strings), re.IGNORECASE)


def clean(text, strings):
    return _pattern(strings).sub(REDACTED, text)


def scan(text, strings):
    return sorted({m.group(0) for m in _pattern(strings).finditer(text)})
