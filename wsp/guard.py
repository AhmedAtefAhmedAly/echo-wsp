"""Static AST guards for code written by an LLM (or by hand) before it is run.

One scanner, one policy per kind of code:
  BUILDER   build_weights()/edit_weights() for a fixed architecture: numpy only, no I/O, fitting or optimisation
  MODEL     model.py of an open architecture: a declarative nn.Module, no buffers, no ROI slicing or tensors made
            inside forward()
  TORCH     an open_torch solution (build_model() + set_weights(model)): full PyTorch, no I/O, autograd or solvers
The sandbox is the real boundary; these guards reject the obvious cases early with a message the writer can act on.
"""
import ast
from dataclasses import dataclass, field
from typing import Callable

_IO = {"open", "exec", "eval", "compile", "__import__", "breakpoint",
       "os", "sys", "subprocess", "pathlib", "socket", "urllib", "http", "shutil"}
_SOLVERS = {"lstsq", "minimize", "curve_fit", "polyfit"}
_STDLIB = {"math", "typing", "collections", "functools", "itertools", "dataclasses"}


@dataclass(frozen=True)
class Policy:
    where: str                                  # how messages name the code, e.g. "builder code"
    allowed_imports: frozenset[str]
    banned_names: frozenset[str]
    import_roots: bool = False                  # allow `numpy.linalg` when `numpy` is allowed
    symbol_allowed: Callable[[str, str], bool] | None = None   # (module, name) -> ok, for `from module import name`
    private_attr_prefix: str | None = None      # ban attributes starting with this (except __init__)
    required_defs: tuple[str, ...] = ()         # top-level functions the code must define
    body_check: Callable[[ast.FunctionDef], None] | None = None   # extra rules for functions other than these:
    body_check_skip: tuple[str, ...] = field(default=())


def scan(code: str, policy: Policy) -> None:
    """Raise ValueError (or SyntaxError) if `code` breaks `policy`."""
    tree = ast.parse(code)
    p, where = policy, policy.where
    if p.required_defs:
        missing = set(p.required_defs) - {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
        if missing:
            raise ValueError(f"{where} must define top-level functions {sorted(missing)}")

    def allowed(module: str) -> bool:
        return (module.split(".", 1)[0] if p.import_roots else module) in p.allowed_imports

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if not allowed(alias.name):
                    raise ValueError(f"disallowed import {alias.name!r} in {where}")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if not allowed(mod):
                raise ValueError(f"disallowed import from {mod!r} in {where}")
            for alias in node.names:
                ok = p.symbol_allowed(mod, alias.name) if p.symbol_allowed else alias.name not in p.banned_names
                if not ok:
                    raise ValueError(f"disallowed symbol {mod}.{alias.name!r} imported in {where}")
        elif isinstance(node, ast.Name) and node.id in p.banned_names:
            raise ValueError(f"disallowed identifier {node.id!r} in {where}")
        elif isinstance(node, ast.Attribute):
            if node.attr in p.banned_names:
                raise ValueError(f"disallowed attribute {node.attr!r} in {where}")
            if p.private_attr_prefix and node.attr.startswith(p.private_attr_prefix) and node.attr != "__init__":
                raise ValueError(f"disallowed private/dunder attribute {node.attr!r} in {where}")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if p.body_check and node.name not in p.body_check_skip:
                p.body_check(node)


# ------------------------------------------------------------------ BUILDER
BUILDER = Policy(
    where="builder code",
    allowed_imports=frozenset({"numpy"} | _STDLIB),
    banned_names=frozenset(_IO | _SOLVERS | {"least_squares", "linregress", "torch", "backward", "grad", "autograd",
                                             "sklearn"}),
    import_roots=True,
)


# ------------------------------------------------------------------ MODEL (open architecture)
MODEL_IMPORTS = frozenset({"torch", "torch.nn", "torch.nn.functional"} | _STDLIB)
_MODEL_BANNED = frozenset(_IO | {
    "getattr", "setattr", "delattr", "globals", "locals", "vars", "dir",
    "backward", "autograd", "optim", "load", "save", "from_numpy", "jit", "fx",
    "fft", "linalg", "svd", "eigh", "lstsq", "pinv",
    "register_buffer", "meshgrid", "linspace", "arange",
})
_FORWARD_BANNED_CONSTRUCTORS = {
    "tensor", "as_tensor", "zeros", "ones", "full", "empty", "eye",
    "rand", "randn", "randint", "zeros_like", "ones_like", "full_like",
}


def _model_symbol_allowed(mod: str, name: str) -> bool:
    if name in _MODEL_BANNED or (mod == "torch" and name not in ("nn", "Tensor")):
        return f"{mod}.{name}" in MODEL_IMPORTS
    return True


def _check_forward_body(fn: ast.FunctionDef) -> None:
    """No tensors built inside the network and no hand-picked pixel regions: the computation is the layers'."""
    for node in ast.walk(fn):
        if isinstance(node, ast.Call):
            cname = (node.func.id if isinstance(node.func, ast.Name)
                     else node.func.attr if isinstance(node.func, ast.Attribute) else None)
            if cname in _FORWARD_BANNED_CONSTRUCTORS:
                raise ValueError(f"disallowed tensor constructor {cname!r} inside {fn.name}()")
        elif isinstance(node, ast.Slice):
            if node.lower is not None or node.upper is not None or node.step is not None:
                raise ValueError(f"disallowed range slice inside {fn.name}(); use nn layers, pooling, or chunk/unbind")
        elif isinstance(node, ast.Subscript):
            sl = node.slice
            for e in (sl.elts if isinstance(sl, ast.Tuple) else [sl]):
                val = None
                if isinstance(e, ast.Constant) and isinstance(e.value, int) and not isinstance(e.value, bool):
                    val = e.value
                elif (isinstance(e, ast.UnaryOp) and isinstance(e.op, ast.USub)
                      and isinstance(e.operand, ast.Constant) and isinstance(e.operand.value, int)):
                    val = -e.operand.value
                if val is not None and abs(val) > 4:
                    raise ValueError(f"disallowed coordinate subscript [{val}] inside {fn.name}()")


MODEL = Policy(
    where="model.py",
    allowed_imports=MODEL_IMPORTS,
    banned_names=_MODEL_BANNED,
    symbol_allowed=_model_symbol_allowed,
    private_attr_prefix="_",
    body_check=_check_forward_body,
    body_check_skip=("__init__", "build_model"),
)


# ------------------------------------------------------------------ TORCH (open_torch)
TORCH = Policy(
    where="the code block",
    allowed_imports=frozenset({"torch", "torch.nn", "torch.nn.functional", "torch.nn.init"} | _STDLIB),
    banned_names=frozenset(_IO | _SOLVERS | {"pickle", "optim", "backward", "autograd"}),
    private_attr_prefix="__",
    required_defs=("build_model", "set_weights"),
)
