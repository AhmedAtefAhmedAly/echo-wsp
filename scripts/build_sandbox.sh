#!/usr/bin/env bash
# Build the frozen sandbox image once, then pin its sha256 in configs/sandbox.yaml.
# Apptainer's build scratch and cache go to ~/.cache (never /tmp).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export APPTAINER_TMPDIR="$HOME/.cache/apptainer/tmp" APPTAINER_CACHEDIR="$HOME/.cache/apptainer/cache"
mkdir -p "$APPTAINER_TMPDIR" "$APPTAINER_CACHEDIR"
OUT="$ROOT/container/sandbox.sif"
[ -e "$OUT" ] && { echo "$OUT exists; the sandbox is frozen. Delete it deliberately to rebuild." >&2; exit 1; }
apptainer build --fakeroot "$OUT" "$ROOT/container/sandbox.def"
sha256sum "$OUT" | cut -d' ' -f1
