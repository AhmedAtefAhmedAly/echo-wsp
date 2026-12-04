#!/usr/bin/env python3
"""The weight-repair experiment (configs/repair.yaml), one subcommand per step:

    prepare   clean weights, the faulty weights of every case and the answer key        (Weight Lab env)
    session   one reader on one case: investigate, then one repair; --resume continues one that stopped (API env)
    score     score clean, faulty and repaired weights not yet scored                     (Weight Lab env, GPU)
    judge     results/repair/table.csv: recovered and located, per session
    submit    the SLURM jobs for prepare, sessions or score, with the env each step needs

    python scripts/repair.py submit prepare
    python scripts/repair.py submit sessions --readers opus fable astra sol      # every case by default
    python scripts/repair.py submit resume runs/repair/<case>/<run id> ...   # continue stopped ones
    python scripts/repair.py submit score
    python scripts/repair.py judge
"""
import argparse
import shlex
import sys

from wsp import slurm
from wsp.config import load_yaml
from wsp.paths import ROOT, SLURM_CONFIG


def prepare(a):
    from wsp.repair import prepare as prep
    prep.prepare(models=a.models, force=a.force)


def session(a):
    from wsp.repair import session as sess
    rdir, meta = sess.run(a.reader, a.case, resume=a.resume, max_code_runs=a.max_code_runs, last_turn=a.last_turn)
    print(f"{meta['status']}: {rdir}  ({meta['requests']} requests, {meta['code_runs']} code runs, "
          f"{len(meta.get('changed', {}))} tensors changed)")


def score(a):
    from wsp.repair import scoring
    scoring.score(a.labels or list(scoring.missing()))


def judge(a):
    from wsp.repair import cases, judge as jd
    df = jd.table()
    out = cases.table_csv()
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, lineterminator="\n")
    print(df.to_string(index=False) if len(df) else "no sessions yet")
    print(f"-> {out}")


def submit(a):
    from wsp.repair import cases
    cfg = cases.config()
    job, base = cfg["job"], load_yaml(SLURM_CONFIG)
    me = str(ROOT / "scripts" / "repair.py")

    def cmd(env, *args):
        e = job[env]
        path = ":".join(str(ROOT / p) for p in [*e.get("extra_path", []), "."])
        return ["env", f"PYTHONPATH={path}", e["python"], me, *args]

    def go(name, command, env):
        res = {**base, **job[env].get("slurm", {})}
        print(name, shlex.join(command) if a.dry_run else slurm.submit(name, command, res), flush=True)

    runs_cap = ["--max-code-runs", str(a.max_code_runs)] if a.max_code_runs is not None else []
    runs_cap += ["--last-turn"] if getattr(a, "last_turn", False) else []
    if a.step == "prepare":                         # one process per model: the two labs' modules share names
        for c in cases.cases(cfg).values():
            c.export_id                             # allocate ids here, so parallel jobs never write ids.json
        for m in sorted({c.model for c in cases.cases(cfg).values()}):
            go(f"repair-prepare-{m}", cmd("weightlab", "prepare", "--models", m), "weightlab")
    elif a.step == "score":
        from wsp.repair import scoring
        for label in scoring.missing(cfg):              # one job per set of weights: each takes about 15-25 min
            if a.readers and label.startswith("fixed_") and not any(f"_{r}_" in label for r in a.readers):
                continue
            go(f"repair-score-{label}", cmd("weightlab", "score", "--labels", label), "weightlab")
    elif a.step == "resume":
        import json
        from pathlib import Path
        for rdir in a.runs:
            m = json.loads((Path(rdir) / "run.json").read_text())
            go(f"repair-{m['case']}-{m['reader']}-resume",
               cmd("api", "session", "--reader", m["reader"], "--case", m["case"], "--resume", str(Path(rdir).resolve()), *runs_cap), "api")
    else:
        for c in a.cases or cases.cases(cfg):
            for r in a.readers or cfg["readers"]:
                go(f"repair-{c}-{r}", cmd("api", "session", "--reader", r, "--case", c, *runs_cap), "api")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--models", nargs="+")
    p.add_argument("--force", action="store_true", help="rebuild cases whose files already exist")
    p.set_defaults(fn=prepare)
    p = sub.add_parser("session")
    p.add_argument("--reader", required=True, help="a key under readers: in configs/run.yaml")
    p.add_argument("--case", required=True, help="a key under cases: in configs/repair.yaml")
    p.add_argument("--resume", help="a run folder whose session stopped part-way: rebuild it and carry on")
    p.add_argument("--max-code-runs", type=int, help="code runs allowed in the session (default: budget.max_code_runs);"
                   " after the last one the reader is told the investigation is over and must repair")
    p.add_argument("--last-turn", action="store_true", help="with --resume: one more request only, told to repair now")
    p.set_defaults(fn=session)
    p = sub.add_parser("score")
    p.add_argument("--labels", nargs="+", help="clean_<model>, faulty_<case>, fixed_<run id>; default: all unscored")
    p.set_defaults(fn=score)
    p = sub.add_parser("judge")
    p.set_defaults(fn=judge)
    p = sub.add_parser("submit")
    p.add_argument("step", choices=["prepare", "sessions", "score", "resume"])
    p.add_argument("runs", nargs="*", help="resume: the run folders to continue")
    p.add_argument("--readers", nargs="+")
    p.add_argument("--cases", nargs="+")
    p.add_argument("--max-code-runs", type=int, help="sessions/resume: code runs allowed per session")
    p.add_argument("--last-turn", action="store_true", help="resume: one more request only, told to repair now")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(fn=submit)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
