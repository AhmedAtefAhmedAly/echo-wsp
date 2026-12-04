"""The one place that knows where things live in the project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "configs" / "models.yaml"
SANDBOX = ROOT / "sandbox"          # the only thing an LLM under test may see: one <id>/ folder per run
ANSWER_KEY = ROOT / "answer_key"    # what it must never see
SANDBOX_IMAGE = ROOT / "container" / "sandbox.sif"   # frozen; its sha256 is pinned in configs/sandbox.yaml
SANDBOX_CONFIG = ROOT / "configs" / "sandbox.yaml"
RUN_CONFIG = ROOT / "configs" / "run.yaml"
PROMPTS = ROOT / "prompts"
RUNS = ROOT / "runs"
EVAL_CONFIG = ROOT / "configs" / "eval_sets.yaml"
SLURM_CONFIG = ROOT / "configs" / "slurm.yaml"
EVAL_SETS = ANSWER_KEY / "eval_sets"
RESULTS = ROOT / "results"
SLURM_LOGS = ROOT / "logs" / "slurm"
JOB_TMP = ROOT / ".cache" / "jobtmp"
WRITE_CONFIG = ROOT / "configs" / "write_exp.yaml"
OPEN_WRITE_CONFIG = ROOT / "configs" / "open_write_exp.yaml"
OPEN_TORCH_CONFIG = ROOT / "configs" / "open_torch_tasks.yaml"
LOOP_CONFIG = ROOT / "configs" / "loop.yaml"
EDIT_SESSION_CONFIG = ROOT / "configs" / "edit_session.yaml"   # Question 2 rerun: edits with code runs / builder code
ANALYSIS_CONFIG = ROOT / "configs" / "weight_analysis.yaml"   # networks analysed by scripts/analyse_written_weights.py
WRITE_RUNS = ROOT / "write_runs"
HANDWRITTEN = ROOT / "handwritten"     # networks written by hand: handwritten/<name>/[roundN/]model.py (+ builder.py)

# File names inside each sandbox/<id>/ export folder (written by wsp.export, read inside the sandbox).
WEIGHTS_TXT = "weights.txt"
WEIGHTS_NPZ = "weights.npz"

# File names inside each written-network round folder (write_runs/<exp>/<arm>/<run>/roundN/).
META_JSON = "meta.json"
MODEL_PY = "model.py"          # open architectures: the writer's nn.Module
BUILDER_PY = "builder.py"      # build_weights() / edit_weights() source
WEIGHTS_PT = "weights.pt"      # open_torch state dict (torch.save); other families use WEIGHTS_NPZ
SUMMARY_JSON = "summary.json"

# Weight repair (configs/repair.yaml): a fault from Weight Lab is put into a trained encoder and a reader repairs it.
REPAIR_CONFIG = ROOT / "configs" / "repair.yaml"
REPAIR_KEY = ANSWER_KEY / "repair"          # per case: the fault and the tensors it touched; clean weights (*.npz)
REPAIR_SANDBOX = SANDBOX / "repair"         # per case: <id>/weights.npz, the faulty weights the reader sees
REPAIR_RUNS = RUNS / "repair"               # per reader x case: the session and its repair
REPAIR_RESULTS = RESULTS / "repair"         # scores of clean, faulty and repaired weights; the judged table

# Linear probes of the echo foundation models (reference for the weight-writing experiments).
PROBE_CONFIG = ROOT / "configs" / "probe.yaml"
PROBE_SETS = ANSWER_KEY / "probe_sets"      # labelled train/val pools + embedding manifests: never shown to an LLM
EMBEDDINGS = ROOT / "embeddings"            # <cohort>/<model>.npz, written by EchoVision's embedder

# Weight ablations of the echo foundation models (configs/ablations.yaml, scripts/ablate_weights.py).
ABLATION_CONFIG = ROOT / "configs" / "ablations.yaml"
ABLATION_EMBEDDINGS = EMBEDDINGS / "ablations"   # manifest.csv and <model>/<variant>.npz clip features
ABLATION_RESULTS = RESULTS / "ablations"         # <model>.json, <model>/<variant>/<task>_preds.csv, summary.csv
