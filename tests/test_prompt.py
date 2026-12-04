import re

import pytest
import yaml

from wsp import prompt
from wsp.paths import RUN_CONFIG

RUN = yaml.safe_load(RUN_CONFIG.read_text())
FIELDS = RUN["budget"]


def load():
    return prompt.load(RUN["prompt_version"], RUN["part"], FIELDS)


def test_fields_filled_from_their_sources():
    p = load()
    assert not re.search(r"\{\w+\}", p.task)
    assert "weights.txt" not in p.task                       # the model reads only W (weights.npz)
    assert f"up to {RUN['budget']['max_code_runs']} times" in p.task


def test_protocol_agrees_with_task():
    p = load()
    assert f"```{p.protocol['code_block']}" in p.task
    schema = p.protocol["answer"]
    assert f"{schema['choice']}: <" + " | ".join(schema["options"]) + ">" in p.task
    assert f"{schema['probabilities']}: " + " ".join(f"{o}=<p>" for o in schema["options"]) in p.task
    for reply in p.protocol["replies"].values():
        reply.format(**RUN["budget"])


def test_sha_changes_with_fields():
    assert load().sha256 != prompt.load(RUN["prompt_version"], RUN["part"], {**FIELDS, "cell_timeout_s": 1}).sha256


def test_unknown_part_fails_loudly():
    with pytest.raises(FileNotFoundError, match="no_such_part"):
        prompt.load(RUN["prompt_version"], "no_such_part", FIELDS)


def test_every_reader_names_a_known_provider():
    from wsp import readers
    for name, cfg in RUN["readers"].items():
        assert cfg["provider"] in readers.PROVIDERS, name
