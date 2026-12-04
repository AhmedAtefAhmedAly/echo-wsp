"""Pure 1-turn PyTorch weight-space programming harness (`open_torch_v1`) supporting single-head, multi-head,
continuous regression, and unified all-in-one echocardiography models.

Executes `build_model()` and `set_weights(model)` inside the sealed sandbox (wsp.sandbox.run_torch) with read-only
PyTorch mounted, saving `model.py` and `weights.pt` plus a matched `seed=0` random-weight baseline
(`reset_parameters()` before `set_weights`).
"""
import json
import shutil
import sys
from pathlib import Path

import torch
import torch.nn as nn

from wsp import answer, guard, prompt, readers, runs, sandbox
from wsp.config import load_yaml
from wsp.paths import MODEL_PY, OPEN_TORCH_CONFIG, WEIGHTS_PT, WRITE_RUNS

WEIGHTS_RAND_PT = "rand_weights.pt"
_META_MARKER = "__WSP_TORCH_META__"


def render_torch_prompt(task_key: str, cfg: dict | None = None, prompt_version: str = "open_torch_v1") -> tuple[str, str, str]:
    """(system, user, sha256 of system NUL user) for one task of configs/open_torch_tasks.yaml."""
    cfg = cfg or load_yaml(OPEN_TORCH_CONFIG)
    tcfg = cfg["tasks"][task_key]
    sys_prompt = prompt.read(prompt_version, "system")
    user_prompt = prompt.read(prompt_version, "task_template").format(
        headline=tcfg["headline"].strip(),
        task_block=tcfg["task_block"].rstrip(),
        t_frames=int(cfg["t_frames"]),
        img_size=int(cfg["img_size"]),
        output_line=tcfg["output_line"].strip(),
    )
    return sys_prompt, user_prompt, prompt.digest(sys_prompt, user_prompt)


def exec_solution(code: str, name: str = "open_torch_model") -> dict:
    """Guard-check and execute an open_torch solution on the host; returns its namespace (build_model, set_weights)."""
    guard.scan(code, guard.TORCH)
    ns: dict = {"__name__": name}
    exec(compile(code, f"<{MODEL_PY}>", "exec"), ns, ns)
    return ns


def load_checkpoint(run_dir: Path) -> nn.Module:
    """Instantiate `build_model()` from `run_dir / model.py` and load `weights.pt` (`weights_only=True`)."""
    run_dir = Path(run_dir)
    model = exec_solution((run_dir / MODEL_PY).read_text())["build_model"]()
    if not isinstance(model, nn.Module):
        raise ValueError(f"build_model() must return nn.Module, got {type(model).__name__}")
    model.load_state_dict(torch.load(run_dir / WEIGHTS_PT, map_location="cpu", weights_only=True), strict=True)
    return model


def execute_in_torch_sandbox(
    code: str,
    out_weights_pt: Path,
    out_rand_pt: Path,
    head_dims: dict[str, int],
    single_tensor: bool = True,
    max_params: int = 10_000_000,
    t_frames: int = 32,
    img_size: int = 224,
    timeout: int = 180,
    py_prefix: Path | None = None,
) -> dict:
    """Run `build_model()` and `set_weights(model)` in the sealed sandbox; save the written and the random state
    dicts. Returns {total_params, nonzero_params, n_tensors}."""
    guard.scan(code, guard.TORCH)
    py_env = Path(py_prefix) if py_prefix is not None else Path(sys.executable).resolve().parents[1]
    expected_heads = head_dims

    with sandbox.scratch_dir("torch_sbx") as work_host:
        (work_host / "solution.py").write_text(code.rstrip() + "\n")
        driver = f"""
import json, math, torch, torch.nn as nn
import solution

expected_heads = {json.dumps(expected_heads)}
single_tensor = {bool(single_tensor)!r}

torch.manual_seed(0)
m_rand = solution.build_model()
if not isinstance(m_rand, nn.Module):
    raise ValueError(f"build_model() must return nn.Module, got {{type(m_rand).__name__}}")
n_params = sum(p.numel() for p in m_rand.parameters())
if n_params < 1 or n_params > {int(max_params)}:
    raise ValueError(f"parameter count {{n_params}} outside [1, {int(max_params)}]")

# Ensure genuine Kaiming/normal random init even if build_model() internally called set_weights()
torch.manual_seed(0)
owned = set()
for sub in m_rand.modules():
    if hasattr(sub, "reset_parameters"):
        sub.reset_parameters()
        for p in sub.parameters(recurse=False):
            owned.add(id(p))
with torch.no_grad():
    for p in m_rand.parameters():
        if id(p) not in owned and p.is_floating_point():
            if p.ndim >= 2:
                nn.init.normal_(p, mean=0.0, std=0.02)
            else:
                p.zero_()
torch.save({{k: v.detach().cpu().clone() for k, v in m_rand.state_dict().items()}}, "/work/{WEIGHTS_RAND_PT}")

m = solution.build_model()
with torch.no_grad():
    solution.set_weights(m)
m.eval()

g = torch.Generator().manual_seed(42)
x0 = 0.15 * torch.rand(({int(t_frames)}, {int(img_size)}, {int(img_size)}), generator=g, dtype=torch.float32)
x1 = 0.70 + 0.25 * torch.rand(({int(t_frames)}, {int(img_size)}, {int(img_size)}), generator=g, dtype=torch.float32)
x = torch.stack([x0, x1], dim=0)
with torch.no_grad():
    out = m(x)
    out1 = m(x[:1])

if single_tensor:
    h_only = next(iter(expected_heads))
    out_d = out if isinstance(out, dict) else {{h_only: out}}
    out1_d = out1 if isinstance(out1, dict) else {{h_only: out1}}
else:
    if not isinstance(out, dict):
        raise ValueError(f"expected dict output with keys {{list(expected_heads)}}, got {{type(out).__name__}}")
    out_d, out1_d = out, out1

missing_h = sorted(set(expected_heads) - set(out_d))
if missing_h:
    raise ValueError(f"output dict missing required head keys: {{missing_h}}")

for hk, hdim in expected_heads.items():
    t2, t1 = out_d[hk], out1_d[hk]
    if hdim == 1 and t2.ndim == 1 and t2.shape[0] == 2:
        t2, t1 = t2[:, None], t1[:, None]
    if tuple(t2.shape) != (2, hdim):
        raise ValueError(f"head {{hk!r}}: expected shape (2, {{hdim}}), got {{tuple(t2.shape)}}")
    if not torch.isfinite(t2).all():
        raise ValueError(f"head {{hk!r}} output contains NaN or Inf")
    if not torch.allclose(t2[:1], t1, atol=1e-4, rtol=1e-4):
        raise ValueError(f"head {{hk!r}} output is batch-dependent in eval() mode")

sd = {{k: v.detach().cpu().clone() for k, v in m.state_dict().items()}}
for k, v in sd.items():
    if v.is_floating_point() and not torch.isfinite(v).all():
        raise ValueError(f"state_dict[{{k!r}}] contains NaN or Inf")
torch.save(sd, "/work/{WEIGHTS_PT}")

nz = sum(int((v.abs() > 1e-6).sum().item()) for _, v in m.named_parameters())
print("{_META_MARKER}" + json.dumps({{"total_params": n_params, "nonzero_params": nz, "n_tensors": len(sd)}}))
"""
        (work_host / "_driver.py").write_text(driver)
        out, _, timed_out = sandbox.run_torch(work_host, "_driver.py", py_env, timeout)
        if timed_out:
            raise sandbox.SandboxError(f"PyTorch sandbox exceeded {timeout}s timeout")
        if _META_MARKER not in out:
            raise ValueError(f"PyTorch solution failed inside sandbox:\n{out[:3000]}")
        info = json.loads(out.split(_META_MARKER, 1)[1].splitlines()[0])
        for src, dst in ((WEIGHTS_PT, out_weights_pt), (WEIGHTS_RAND_PT, out_rand_pt)):
            Path(dst).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(work_host / src, dst)
        return info


def materialize(code: str, round_dir: Path, rand_dir: Path, tcfg: dict, max_params: int, t_frames: int,
                img_size: int, runner=None) -> dict:
    """Write `code` as model.py of the round and of its random twin, and run it in the sandbox to fill both
    weights.pt files. `tcfg` is one task of configs/open_torch_tasks.yaml. Returns the sandbox's parameter counts."""
    for d in (round_dir, rand_dir):
        runs.write_files(d, {MODEL_PY: code})
    return (runner or execute_in_torch_sandbox)(
        code, Path(round_dir) / WEIGHTS_PT, Path(rand_dir) / WEIGHTS_PT,
        head_dims={h: len(c) for h, c in tcfg["heads"].items()}, single_tensor=bool(tcfg["single_tensor"]),
        max_params=max_params, t_frames=t_frames, img_size=img_size)


def run_open_torch_oneshot(
    reader_name: str,
    task_key: str = "views32_5",
    model_override: str | None = None,
    prompt_version: str = "open_torch_v1",
    max_params: int | None = None,
    t_frames: int | None = None,
    img_size: int | None = None,
    max_tokens: int | None = None,
    exp_name: str | None = None,
    out_root: Path = WRITE_RUNS,
    reader_obj=None,
    sandbox_runner=None,
) -> tuple[Path, Path]:
    """Strictly 1-turn, zero-loop pure-PyTorch weight-writing run for any task in `configs/open_torch_tasks.yaml`."""
    cfg = load_yaml(OPEN_TORCH_CONFIG)
    if task_key not in cfg["tasks"]:
        raise ValueError(f"unknown task {task_key!r}; known: {list(cfg['tasks'])}")
    tcfg = cfg["tasks"][task_key]

    max_params = int(cfg["max_params"] if max_params is None else max_params)
    t_frames = int(cfg["t_frames"] if t_frames is None else t_frames)
    img_size = int(cfg["img_size"] if img_size is None else img_size)
    max_tokens = int(cfg["max_tokens"] if max_tokens is None else max_tokens)
    exp_name = exp_name or tcfg["exp"]

    sys_prompt, user_prompt, prompt_sha = render_torch_prompt(
        task_key, cfg={**cfg, "t_frames": t_frames, "img_size": img_size}, prompt_version=prompt_version
    )
    reader_obj, rinfo = readers.resolve(reader_name, max_tokens, model=model_override, reader=reader_obj)
    turn = reader_obj.respond(sys_prompt, [{"role": "user", "content": user_prompt}])

    run_tag = f"{task_key}_{reader_name}_{runs.stamp()}"
    out_dir = Path(out_root) / exp_name / "independent" / run_tag
    r0_dir = out_dir / "round0"
    runs.write_files(r0_dir, {"system.md": sys_prompt, "prompt.md": user_prompt, "reply.md": turn.text,
                              "raw_response.json": turn.raw})

    blocks = answer.code_blocks(turn.text, "python")
    if not blocks:
        raise ValueError(f"{reader_name} ({task_key}) reply contained no ```python``` block (stop={turn.stop})")
    rand_dir = Path(out_root) / exp_name / "random" / f"{run_tag}_seed0" / "round0"
    info = materialize(blocks[-1], r0_dir, rand_dir, tcfg, max_params, t_frames, img_size, runner=sandbox_runner)

    reg_heads = list(tcfg.get("regression_heads") or [])
    common = {
        "arch": "open_torch", "exp": exp_name, "size": "oneshot", "task_name": task_key,
        "single_tensor": bool(tcfg["single_tensor"]), "heads": tcfg["heads"],
        "regression": bool(reg_heads and tcfg["single_tensor"]), "regression_heads": reg_heads,
        "model_cfg": {"t_frames": t_frames, "img_size": img_size}, "max_params": max_params, **info,
    }
    runs.save_round(r0_dir, {
        **common, "arm": "independent", "reader": reader_name, "reader_cfg": rinfo,
        "prompt_version": prompt_version, "prompt_sha256": prompt_sha,
        "round": 0, "stop": turn.stop, "usage": turn.raw.get("usage", {}),
    })
    runs.write_summary(out_dir, 0, 0)
    runs.save_round(rand_dir, {**common, "arm": "random", "seed": 0, "source_round_dir": str(r0_dir)})
    return r0_dir, rand_dir
