#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD
bin=$(realpath "${1:-native/build/offline}")
ref=$root/exp/bin/Release/net10.0
run=$(mktemp -d)
trap 'if (( $? == 0 )); then rm -rf "$run"; else echo "检查失败，保留对照文件 $run" >&2; fi' EXIT

isolated=(env -i PATH=/usr/bin:/bin HOME="$run" TMPDIR="$run")
worker=("${isolated[@]}" "$bin/Experiment")
dotnet "$ref/Experiment.dll" v7-export-cards out="$run/cards.ref.json"
"${worker[@]}" v7-export-cards out="$run/卡牌 📋.json"
cmp "$run/cards.ref.json" "$run/卡牌 📋.json"

"${worker[@]}" advisor-live-smoke
"${worker[@]}" client-wire-verify
"${worker[@]}" autostone-beam-ev-verify

# 先用固定评估器生成候选，再核对实际写出的字段、空值和隐藏信息。
srb=(decks=exp/standard-decks-v3722.json workers=1)
for variant in ref native; do
    if [[ "$variant" == ref ]]; then
        app=(dotnet "$ref/Experiment.dll")
    else
        app=("${worker[@]}")
    fi
    "${app[@]}" autostone-srb-sample "${srb[@]}" fixture=1 score_s5=0 seeds=3 target_roots=4 \
        search_mode=gumbel rollout_k=16 out="$run/$variant.roots"
    "${app[@]}" autostone-srb-render "${srb[@]}" in="$run/$variant.roots" out="$run/$variant.render"
    test "$(wc -l < "$run/$variant.render")" -eq 4
done
cmp "$run/ref.roots" "$run/native.roots"
cmp "$run/ref.render" "$run/native.render"
"${worker[@]}" autostone-srb-render-verify "${srb[@]}" in="$run/native.roots" cases=4

# 两版各自创建随机池快照，不复用对方的文件，也不写仓库里的历史夹具。
mkdir "$run/ref" "$run/native"
games=0
for suite in classic modern death-knight-v1 offline-standard-pools-v1 standard-spike1 core-reprints core-2026 standard-batch-1; do
    args=(sim --suite "$suite" --seeds 0..0 --policy random --rng-trace "$suite.rng")
    (cd "$run/ref" && dotnet "$ref/HsSim.dll" "${args[@]}" > "$suite.jsonl")
    (cd "$run/native" && "${isolated[@]}" "$bin/HsSim" "${args[@]}" > "$suite.jsonl")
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

# 固定种子的断言依赖旧版随机池。与本次模拟生成的池分开校验，避免重录历史基准。
cd "$run/native"
ln -s "$root/fasterstone/engine" engine
ln -s "$root/fasterstone/tests/engine-proof" tests/engine-proof
pool=tests/goldens/pools/29ea592977fe61745aacb70dfe5f511ab240e9b051df570bdb2495b7b704b4d0.xml
if [[ -f "$root/fasterstone/$pool" ]]; then
    cp "$root/fasterstone/$pool" "$pool"
else
    curl -fsSL --retry 2 -o "$pool" "https://raw.githubusercontent.com/KeyStarr/SoloStone/8f586547d7b5050a39c3f19c9685c47c98913b07/$pool"
fi
echo f4b528f0ab868fd10125f925a1b29e96a9a53f5281f7b293ea4aedf3945ceebb > "$pool.sha256"
echo "$(cat "$pool.sha256")  $pool" | sha256sum -c -
# 这里只解析对照程序集中的 IL 字节，不执行其中的代码。
"${isolated[@]}" "$bin/EngineProof" --il-calls "$root/fasterstone/tests/engine-proof/bin/Release/net10.0/EngineProof.dll"
for suite in runtime shared-fixtures clone events hero-shield poisonous targeting achievement-history offline-pool-decisions snapshot-schema-ids rewind cross-class standard-sets; do
    "${isolated[@]}" "$bin/EngineProof" "--$suite-only"
done
"${isolated[@]}" "$bin/EngineProof" --decisions-only --full
"${isolated[@]}" "$bin/EngineProof" --snapshot-only --full
