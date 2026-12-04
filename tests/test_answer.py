import yaml

from wsp import answer
from wsp.paths import PROMPTS

SCHEMA = yaml.safe_load((PROMPTS / "v1" / "protocol.yaml").read_text())["answer"]


def test_plain():
    a = answer.parse("Reasoning: x\npretraining: C\nprobabilities: A=0.1 B=0.2 C=0.6 D=0.1\n", SCHEMA)
    assert a == {"choice": "C", "probabilities": {"A": .1, "B": .2, "C": .6, "D": .1}, "problems": []}


def test_markdown_case_and_punctuation():
    text = "**Pretraining:** c\n**Probabilities:** A=0.05, B=.05, C=0.8, D=0.10.\n"
    a = answer.parse(text, SCHEMA)
    assert a["choice"] == "C"
    assert a["probabilities"] == {"A": .05, "B": .05, "C": .8, "D": .1}
    assert a["problems"] == []


def test_missing_probabilities_line_is_reported_not_guessed():
    a = answer.parse("pretraining: B\nI think A=0.9 maybe\n", SCHEMA)
    assert a["probabilities"] == {}
    assert any("probabilities" in p for p in a["problems"])


def test_missing_choice_and_bad_sum():
    a = answer.parse("probabilities: A=0.5 B=0.5 C=0.5 D=0.5", SCHEMA)
    assert a["choice"] is None
    assert len(a["problems"]) == 2


def test_partial_probabilities():
    a = answer.parse("pretraining: A\nprobabilities: A=0.9 B=0.1", SCHEMA)
    assert a["problems"] == ["no probability for ['C', 'D']"]


def test_code_blocks():
    text = "x\n```python\nprint(1)\n```\ny\n```python  \r\nprint(2)\n```\n```py\nno\n```"
    assert answer.code_blocks(text, "python") == ["print(1)\n", "print(2)\n"]
