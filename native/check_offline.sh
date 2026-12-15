#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD
bin=$(realpath "${1:-native/build/offline}")
ref=$root/exp/bin/Release/net10.0
run=$(mktemp -d)
trap 'if (( $? == 0 )); then rm -rf "$run"; else echo "检查失败，保留对照文件 $run" >&2; fi' EXIT

# 元数据缺失时转译器会返回空列表，程序仍可能正常退出。
isolated() {
    local status=0
    env -i PATH=/usr/bin:/bin HOME="$run" TMPDIR="$run" "$@" 2> "$run/native.err" || status=$?
    cat "$run/native.err" >&2
    if grep -qE '^no (constructors|custom attributes|fields|methods|properties):' "$run/native.err"; then
        echo "原生程序缺少反射元数据 $1 $2" >&2
        return 1
    fi
    return "$status"
}
worker=(isolated "$bin/Experiment")
dotnet "$ref/Experiment.dll" v7-export-cards out="$run/cards.ref.json"
"${worker[@]}" v7-export-cards out="$run/卡牌 📋.json"
cmp "$run/cards.ref.json" "$run/卡牌 📋.json"

"${worker[@]}" advisor-live-smoke
"${worker[@]}" client-wire-verify
"${worker[@]}" autostone-fair-verify
"${worker[@]}" autostone-beam-ev-verify

# 先用固定评估器生成候选，再核对实际写出的字段、空值和隐藏信息。
srb=(decks=exp/standard-decks-v3722.json workers=1)
echo '{"Turn0Samples":[{"State":{"Tokens":[{"CardId":"TAG_7","Zone":6}]}}],"EotSamples":[],"Steps":[],"EventsSeat1":[],"EventsSeat2":[]}' > "$run/audit.jsonl"
for variant in ref native; do
    if [[ "$variant" == ref ]]; then
        app=(dotnet "$ref/Experiment.dll")
    else
        app=("${worker[@]}")
    fi
    "${app[@]}" mulligan-sampling-verify > "$run/$variant.mulligan"
    grep -Fxq 'Mulligan sampling regression passed.' "$run/$variant.mulligan"
    "${app[@]}" autostone-srb-sample "${srb[@]}" fixture=1 score_s5=0 seeds=3 target_roots=4 \
        search_mode=gumbel rollout_k=16 out="$run/$variant.roots"
    "${app[@]}" autostone-srb-render "${srb[@]}" in="$run/$variant.roots" out="$run/$variant.render"
    test "$(wc -l < "$run/$variant.render")" -eq 4
    "${app[@]}" autostone-audit in="$run/audit.jsonl" > "$run/$variant.audit"
    grep -q '"effect_tokens":1,' "$run/$variant.audit"
    # 旧版分歧样本以默认 top50 牌表为基准，覆盖续打、评分和训练集转换。
    prefix=$run/$variant
    "${app[@]}" autostone-srb-disagree workers=1 fixture=1 seeds=5 target_roots=2 rollout_k=2 \
        b_eot_eval=neural_h b_eot_h_lambda=1 score_s5=0 out="$prefix.disagree"
    "${app[@]}" autostone-srb-rollout workers=1 fixture=1 n_rollouts=4 in="$prefix.disagree" out="$prefix.rollouts"
    "${app[@]}" autostone-srb-score-delta workers=1 fixture=1 in="$prefix.disagree" out="$prefix.scores"
    "${app[@]}" autostone-srb-to-delta workers=1 min_rollouts=4 score_v63=0 in="$prefix.disagree" \
        rollouts="$prefix.rollouts" out="$prefix.delta"
    # 此种子触发私有历史异常。若重抛进入同级 catch，终局仍可能相同，但应手评分会改变。
    "${app[@]}" meta-play 8200001 1 0.2 "$prefix.meta" decks=exp/standard-decks-top50.json floor=0.15 log=1 primary=-1
done
for stage in disagree rollouts scores delta meta; do
    test "$(wc -l < "$run/ref.$stage")" -eq 2
    cmp "$run/ref.$stage" "$run/native.$stage"
done
for stage in mulligan roots render audit; do
    cmp "$run/ref.$stage" "$run/native.$stage"
done
"${worker[@]}" autostone-srb-render-verify "${srb[@]}" in="$run/native.roots" cases=4

# 两版各自创建随机池快照，不复用对方的文件，也不写仓库里的历史夹具。
mkdir "$run/ref" "$run/native"
games=0
for suite in classic modern death-knight-v1 offline-standard-pools-v1 standard-spike1 core-reprints core-2026 standard-batch-1; do
    args=(sim --suite "$suite" --seeds 0..0 --policy random --rng-trace "$suite.rng")
    (cd "$run/ref" && dotnet "$ref/HsSim.dll" "${args[@]}" > "$suite.jsonl")
    (cd "$run/native" && isolated "$bin/HsSim" "${args[@]}" > "$suite.jsonl")
    test -s "$run/ref/$suite.jsonl"
    test -s "$run/ref/$suite.rng"
    cmp "$run/ref/$suite.rng" "$run/native/$suite.rng"
    cmp "$run/ref/$suite.jsonl" "$run/native/$suite.jsonl"
    n=$(wc -l < "$run/ref/$suite.jsonl")
    games=$((games + n))
    printf '%s %s games OK\n' "$suite" "$n"
done
test "$games" -eq 2250

# 临时用例包含子法术、元数据和完整实体，可以覆盖历史结构的全部破坏性自检。
for variant in ref native; do
    (
        cd "$run/$variant"
        if [[ "$variant" == ref ]]; then
            sim=(dotnet "$ref/HsSim.dll")
        else
            sim=(isolated "$bin/HsSim")
        fi
        head -1 core-2026.jsonl > first.json
        "${sim[@]}" replay first.json --dump
        "${sim[@]}" goldens record sample.json --suite core-2026 --seeds 0..0 --policy random
        "${sim[@]}" goldens check sample.json
        "${sim[@]}" goldens rerecord sample.json --dry-run
        "${sim[@]}" goldens history-selftest sample.json
    )
done
cmp "$run/ref/sample.json" "$run/native/sample.json"
diff -qr "$run/ref/sim/out" "$run/native/sim/out"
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
proof=$root/fasterstone/tests/engine-proof/bin/Release/net10.0/EngineProof.dll
isolated "$bin/EngineProof" --il-calls "$proof"
# 旧录制使用仓库随附的池。两端都要验证，避免各自能往返但定义、元数据或分支行为不同。
for suite in recorded-rules fair-ectoplasm suppressed-hand snapshot-definitions snapshot-field-metadata \
    fair-transfer fair-discard fair-augur fair-rat-burglar fair-autonomous-turn fair-autoplay fair-turn-expiry \
    ev-hooks-regressions b18-t-generated b15-assemble-cards b18-t-misc-rajh-cards; do
    fixtures="$root/fasterstone"
    if [[ "$suite" == recorded-rules ]]; then fixtures="$root/exp"; fi
    (cd "$fixtures" && dotnet "$proof" "--$suite-only") > "$run/ref/$suite.txt"
    (cd "$fixtures" && isolated "$bin/EngineProof" "--$suite-only") > "$run/native/$suite.txt"
    grep -q '^PASS ' "$run/ref/$suite.txt"
    cmp "$run/ref/$suite.txt" "$run/native/$suite.txt"
    cat "$run/native/$suite.txt"
done
# 两端独立写出，再交换读取并续打，避免只验证各自的编解码自洽。
dotnet "$proof" --snapshot-export "$run/ref/exchange"
isolated "$bin/EngineProof" --snapshot-export "$run/native/exchange"
for side in ref native; do
    test -s "$run/$side/exchange/observed.snapshot"
    test -s "$run/$side/exchange/observed.snapshot.known"
done
isolated "$bin/EngineProof" --snapshot-child "$run/ref/exchange"
dotnet "$proof" --snapshot-child "$run/native/exchange"
diff -qr "$run/ref/exchange" "$run/native/exchange"
for suite in runtime shared-fixtures clone mulligan-replacements events hero-shield poisonous targeting achievement-history offline-pool-decisions snapshot-schema-ids rewind cross-class standard-sets \
    opening-returns board-returns shatter-burns; do
    isolated "$bin/EngineProof" "--$suite-only"
done
isolated "$bin/EngineProof" --decisions-only --full
isolated "$bin/EngineProof" --snapshot-only --full
