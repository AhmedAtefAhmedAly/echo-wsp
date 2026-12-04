"""Versioned prompts (prompts/<version>/): reading their files and fingerprinting what a run sends.

Every prompt family reads its files through `read`/`read_set` and fingerprints with `digest`, so the hash recorded in a
run's meta is always sha256 of its parts joined by NUL. Which parts a family hashes is fixed by that family (and pinned
in tests/test_prompt_pins.py), because the hashes recorded by past runs must keep matching.

`load` is the reading experiments' loader: the system text, the task text with its fields filled in, and the protocol
(how the harness replies to the model and reads its answer). Task fields come from their single sources: the run
budget (configs/run.yaml) and the part description (parts/<part>.md). A field the task uses but nobody provides
raises KeyError."""
import hashlib
from dataclasses import dataclass

import yaml

from wsp.paths import PROMPTS


def read(version: str, name: str) -> str:
    """prompts/<version>/<name> (".md" if no suffix is given), stripped."""
    file = PROMPTS / version / (name if "." in name else f"{name}.md")
    return file.read_text().strip()


def read_set(version: str, names, optional: bool = False) -> tuple[dict[str, str], str]:
    """The named texts of a version and the digest of all of them in `names` order. With `optional`, names whose
    file the version lacks are left out (of the texts and of the digest)."""
    if optional:
        names = [n for n in names if (PROMPTS / version / f"{n}.md").is_file()]
    texts = {n: read(version, n) for n in names}
    return texts, digest(*(texts[n] for n in names))


def digest(*parts: str) -> str:
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()


@dataclass(frozen=True)
class Prompt:
    system: str
    task: str
    protocol: dict
    sha256: str      # of everything the version can send: system, filled task, protocol


def load(version, part, fields):
    d = PROMPTS / version
    part_file = d / "parts" / f"{part}.md"
    if not part_file.exists():
        raise FileNotFoundError(f"prompt {version} has no description of part {part!r}: add {part_file}")
    system = read(version, "system")
    task = (d / "task.md").read_text().format(part_description=part_file.read_text().strip(), **fields).strip()
    protocol_text = (d / "protocol.yaml").read_text()
    return Prompt(system, task, yaml.safe_load(protocol_text), digest(system, task, protocol_text))
