"""Pins every prompt hash a run records (meta.json prompt_sha256) and the rendered task prompts.

Past runs recorded these values, so a refactor of the prompt loaders or renderers must keep them byte-for-byte.
If a pin fails, the change altered what a writer would be sent: make that a new prompt version instead."""
import hashlib

import pytest
import yaml

from wsp import loop, open_arch, prompt, write_harness
from wsp.config import load_yaml
from wsp.open_torch import render_torch_prompt
from wsp.paths import OPEN_TORCH_CONFIG, OPEN_WRITE_CONFIG, RUN_CONFIG, WRITE_CONFIG


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


@pytest.mark.parametrize("version, sha", [
    ("write_v1", "a92e9cc74bf24b74813dd3be5d7f5a03701d3b9baad0ec377efcb545c553da00"),
    ("write_v2", "785605420cd7b89d1c007bc05fead7c2268939ced1f51d34c4c995240cb18449"),
])
def test_write_prompt_set(version, sha):
    assert write_harness.load_write_prompts(version)[1] == sha


def test_open_prompt_set_and_scratch():
    cfg = load_yaml(OPEN_WRITE_CONFIG)
    texts, sha = open_arch.load_open_prompts("open_write_v1")
    assert sha == "d40e40b73cb0461771a30d1b9bc7ccd3b1f3fc2c68c917680e513787bf17277f"
    assert _sha(open_arch.render_scratch(texts["scratch"], cfg, "open_exp1_views")) == \
        "be4feb44057b45cd4edc39a868e1d653a07f1e7556c9545d4cf5e07873190765"


@pytest.mark.parametrize("task, sha", [
    ("views32_5", "199b8b6fd4fa8641b0ffeed25388be8114ad14107d094755faf54a93eabc0e8f"),
    ("quality_bin", "1fcf516eba8a51ec186db9578afe7ac4c660a531d165d64e87b6f51c13d41a16"),
    ("quality_multi", "89c1e66b08a76515442b2e8821587dd78f83d261b735d9f67314821202fa8fe9"),
    ("severity_bin", "23b616157524ffa623a3119c343196e5bf6a8ddb2b14b2d73dedd2399ae3ea4e"),
    ("severity_multi", "7765b4e61cd8a22a21ff78b58d711bda201d8afac4d03ea96f1e2d55e1e35403"),
    ("ef_bin", "76a8a37026d3bfc14d62bbe612edd45d35a68e81eb8aadb3ce2095a366e4b2e1"),
    ("ef_reg", "d867f1e5fcba274031c9d67ded82f64f65c6410f4ea0a285d0e42956ca2bca18"),
    ("all_in_one", "4e87b83ec86e95750b7ecd53940821850437f7b437277c2c7fa3e0975e5eeb3a"),
])
def test_open_torch_prompt(task, sha):
    assert render_torch_prompt(task, load_yaml(OPEN_TORCH_CONFIG))[2] == sha


@pytest.mark.parametrize("version, sha", [
    ("v1", "666eb2387c10fe0d8607193ebbd900bda1f5a708dbd18c870cd5cc663864ace7"),
    ("v2", "6759157bd0f3fe66071d7c8657ba03b8474e48f160e0881fbede98a34a69c9c7"),
])
def test_reading_prompt(version, sha):
    assert prompt.load(version, "core_layers", yaml.safe_load(RUN_CONFIG.read_text()).get("budget", {})).sha256 == sha


WRITE_SCRATCH = {
    ("exp1_views", "small"): "10f35795f4e62c65e5bed27e4ee59be807684199e4f9c4577ef5326bf38fdb24",
    ("exp1_views", "big"): "04300a2a5a9b2ffcf37bff3368bdb6c9e0361ee757e2dee27f5af47c9906642a",
    ("exp2_quality", "small"): "a09be3874dc8b1f46283668e5320f3246894b186edf5a8127284b827cbc5b082",
    ("exp2_quality", "big"): "96ad76ea5cd82fd68b1b1dce1e71283847e7192b1fd54870c4e65818e12cbaea",
    ("exp3_severity", "small"): "4912a1ac34866161fb073479593d6aa7dd3a7460f68c92de1ae873b10a98e76f",
    ("exp3_severity", "big"): "01ebf5230054dd37e8339a5c44017c26425b52a739eaa069c54afb410ffaa91f",
    ("exp4_ef", "small"): "010c83185eca1b43cf5b38e3a19b91f169af877fee1f82b0038f6428d302ad75",
    ("exp4_ef", "big"): "89fa261ee8bd37fe8499a003d2519ef4f05a66bdbc07ba250b6f26de2dd661c0",
}


@pytest.mark.parametrize("exp, size", list(WRITE_SCRATCH))
def test_write_scratch_render(exp, size):
    cfg = load_yaml(WRITE_CONFIG)
    texts, _ = write_harness.load_write_prompts(cfg["prompt_version"])
    e = cfg["experiments"][exp]
    assert _sha(write_harness.render_scratch(texts["scratch"], e, e[size], cfg["model"])) == WRITE_SCRATCH[(exp, size)]


def test_loop_containers_send_the_same_prompts():
    inp = {"t_frames": 16, "img_size": 224}
    _, user, sha = loop.FixedContainer({"fixed": {"exp": "exp1_views", "size": "small"}}, inp).prompts()
    assert (_sha(user), sha) == ("10f35795f4e62c65e5bed27e4ee59be807684199e4f9c4577ef5326bf38fdb24",
                                 "785605420cd7b89d1c007bc05fead7c2268939ced1f51d34c4c995240cb18449")
    assert loop.OwnContainer({"open_torch_task": "views32_5"}, inp).prompts()[2] == \
        "68d1c491ec9af4c277bc55a24a9180b2d7951445dfd794cd5411162329b06a72"
