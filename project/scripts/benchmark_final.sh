#!/usr/bin/env bash
# Frozen ScreenSpot-V2 test comparison. Run from the project root.
set -euo pipefail
full=${1:?Pass the full G128 checkpoint}
mlp=${2:?Pass the MLP-only G64 checkpoint}
tiles=configs/gemv_3070ti.json
for file in "$full" "$mlp" "$tiles"; do
    test -r "$file" || { echo "Missing $file" >&2; exit 1; }
done
mkdir -p results/raw
out=$(mktemp -d results/raw/final-XXXXXX)
echo "Results in $out"
.venv/bin/python - <<'PY'
from src.evaluation.screenspot import load_tasks

dev, test = load_tasks("dev"), load_tasks("test")
screens = {t.screen_id for t in test}
if (len(test), len(screens)) != (1122, 632) or screens.intersection(t.screen_id for t in dev):
    raise ValueError("Unexpected held-out split")
if any(not t.image_path().is_file() for t in test):
    raise FileNotFoundError("Missing test images")
PY

benchmark_variant() {
    local pass=$1 variant=$2
    local args=()
    case "$variant" in
        bf16) ;;
        full) args=(--scope all --group-size 128 --checkpoint "$full" --gemv-config "$tiles") ;;
        mlp) args=(--scope mlp --group-size 64 --checkpoint "$mlp" --gemv-config "$tiles") ;;
        *) return 1 ;;
    esac
    echo "Pass $pass, model $variant"
    nvidia-smi --query-gpu=name,memory.free,memory.total,utilization.gpu,temperature.gpu --format=csv
    .venv/bin/python -m scripts.benchmark_bf16 --offline --split test --budget 1024 \
        --warmup 3 --repeats 1 --decode-mode graph --results "$out/pass-$pass" "${args[@]}"
}

for variant in bf16 full mlp; do benchmark_variant 1 "$variant"; done
for variant in mlp full bf16; do benchmark_variant 2 "$variant"; done
echo "Complete $out"
