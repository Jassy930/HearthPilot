#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD
bin=$(realpath "${1:-native/build/offline}")
ref=$root/exp/bin/Release/net10.0
run=$(mktemp -d)
trap 'if (( $? == 0 )); then rm -rf "$run"; else echo "检查失败，保留对照文件 $run" >&2; fi' EXIT

dotnet "$ref/Experiment.dll" v7-export-cards out="$run/cards.ref.json"
env -i PATH=/usr/bin:/bin HOME="$run" "$bin/Experiment" v7-export-cards out="$run/cards.json"
cmp "$run/cards.ref.json" "$run/cards.json"

# 两版各自创建随机池快照，不复用对方的文件，也不写仓库里的历史夹具。
mkdir "$run/ref" "$run/native"
games=0
for suite in classic modern death-knight-v1 offline-standard-pools-v1 standard-spike1 core-reprints core-2026 standard-batch-1; do
    args=(sim --suite "$suite" --seeds 0..0 --policy random --rng-trace "$suite.rng")
    (cd "$run/ref" && dotnet "$ref/HsSim.dll" "${args[@]}" > "$suite.jsonl")
    (cd "$run/native" && env -i PATH=/usr/bin:/bin HOME="$run" "$bin/HsSim" "${args[@]}" > "$suite.jsonl")
    test -s "$run/ref/$suite.jsonl"
    test -s "$run/ref/$suite.rng"
    cmp "$run/ref/$suite.rng" "$run/native/$suite.rng"
    cmp "$run/ref/$suite.jsonl" "$run/native/$suite.jsonl"
    n=$(wc -l < "$run/ref/$suite.jsonl")
    games=$((games + n))
    printf '%s %s games OK\n' "$suite" "$n"
done
test "$games" -eq 2250
diff -qr "$run/ref/tests/goldens/pools" "$run/native/tests/goldens/pools"
