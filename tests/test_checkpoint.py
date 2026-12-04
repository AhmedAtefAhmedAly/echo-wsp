import pytest
import torch

from wsp import checkpoint, registry

STATE = {"m.features.1.w": torch.zeros(1), "m.features.10.w": torch.zeros(1), "m.head.w": torch.zeros(1),
         "m.features.2.w": torch.zeros(1), "other.w": torch.zeros(1), "m.step": 3}


def test_root_include_exclude_and_order():
    out = checkpoint.select(STATE, include=["features."], exclude=["features.2."], root="m.")
    assert list(out) == ["features.1.w", "features.10.w"]


def test_prefix_without_dot_overmatches():
    """Why registry prefixes must end in a dot: 'features.1' also matches 'features.10'."""
    assert list(checkpoint.select(STATE, include=["features.1"], root="m.")) == ["features.1.w", "features.10.w"]
    assert list(checkpoint.select(STATE, include=["features.1."], root="m.")) == ["features.1.w"]


def test_empty_selection_raises():
    with pytest.raises(ValueError):
        checkpoint.select(STATE, include=["nothing."])


def test_registry_prefixes_do_not_end_in_a_number():
    for model, entry in registry.load().items():
        for part, sel in entry["parts"].items():
            for prefix in [*(sel.get("include") or []), *(sel.get("exclude") or [])]:
                assert not prefix[-1].isdigit(), f"{model}/{part}: {prefix!r} would also match {prefix}0.."
