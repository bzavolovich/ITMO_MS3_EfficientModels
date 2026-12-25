#!/usr/bin/env bash
# Run from the project root. Reuse the two packed checkpoints from stage 6.
set -euo pipefail
weights=${1:?Pass the directory with g128.pt and g64.pt}
tiles=${2:-configs/gemv_3070ti.json}
for file in "$tiles" "$weights/g128.pt" "$weights/g64.pt"; do
    test -r "$file" || { echo "Missing $file" >&2; exit 1; }
done
mkdir -p results/raw
out=$(mktemp -d results/raw/decode-XXXXXX)
echo "Results in $out"
nvidia-smi

run_decode() {
    local mode=$1 g=$2
    shift 2
    local args=()
    if [[ "$g" != bf16 ]]; then
        args=(--checkpoint "$weights/g$g.pt" --group-size "$g")
        if [[ "$mode" != gemm ]]; then args+=(--gemv-config "$tiles"); fi
    fi
    if [[ "$mode" == graph || "$mode" == split ]]; then args+=(--decode-mode "$mode"); fi
    .venv/bin/python -m scripts.benchmark_bf16 --offline --budget 1024 --warmup 3 "${args[@]}" "$@"
}

smoke() {
    run_decode "$1" "$2" --split smoke --repeats 2 --results "$out"
}

probe() {
    run_decode "$1" "$2" --task web-0052 --repeats 5 --trace-decode --results "$out/profiles/$1-$2"
}

for g in bf16 128 64; do smoke eager "$g"; done
probe graph 128
probe graph bf16
probe split 128
probe eager 128
probe gemm 128
probe eager bf16
probe split bf16
probe graph 64
probe eager 64
probe gemm 64
probe split 64
for g in 64 128 bf16 bf16 128 64; do smoke graph "$g"; done
for g in 64 128 bf16; do smoke eager "$g"; done

.venv/bin/python -m scripts.analyze_decode "$out/profiles"
.venv/bin/python -m scripts.summarize_decode "$out/profiles" --profiles --tiles "$tiles" > "$out/profiles.csv"
.venv/bin/python -m scripts.summarize_decode "$out/raw" --tiles "$tiles" --pairs "$out/pairs.csv" \
    > "$out/inference.csv"
.venv/bin/python -m scripts.plot_decode "$out/profiles.csv" "$out/inference.csv" "$out/decode.svg"
echo "Results in $out"
