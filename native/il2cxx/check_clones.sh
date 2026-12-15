#!/usr/bin/env bash
# 独立对照需 jq。每个克隆最多续打 20 步，最后一段一直检查到终局。
set -euo pipefail
cd "$(dirname "$0")/../.."
bin=$(realpath "${1:-native/build/cpp}")
ref=$PWD/exp/bin/Release/net10.0/HsSim.dll
run=$(mktemp -d)
trap 'if (( $? == 0 )); then rm -rf "$run"; else echo "检查失败，保留对照文件 $run" >&2; fi' EXIT
suites=(death-knight-v1 offline-standard-pools-v1)

for side in ref native; do
    mkdir "$run/$side"
    cd "$run/$side"
    export TMPDIR=$PWD
    if [[ $side == ref ]]; then
        sim=(dotnet "$ref")
    else
        sim=(env -i PATH=/usr/bin:/bin HOME="$PWD" TMPDIR="$PWD" "$bin/HsSim")
    fi
    for suite in "${suites[@]}"; do
        "${sim[@]}" sim --suite "$suite" --seeds 9151202..9151205 --policy random \
            --rng-trace "$suite.rng" > "$suite.jsonl" 2>> err
        test "$(wc -l < "$suite.rng")" -eq "$(jq -s 'map(1 + (.actions | length)) | add' "$suite.jsonl")"
    done
    if [[ $side == ref ]]; then
        # goldens check 只接受无历史摘要的记录。两版原始 JSONL 另作完整比较。
        jq -s '
            if (unique_by(.id) | length) != 52 or length != 52 or any(.actions | length == 0)
            then error("需要 52 局不同的完整记录")
            else {schema: 3, games: map(del(.historySha) | .clonePoints = [range(0; (.actions | length); 20)])}
            end
        ' *.jsonl > ../replay.json
    fi
    "${sim[@]}" goldens check ../replay.json 2>> err
    grep '^goldens: 52/52 match;' err | sed -E 's/; wall=[0-9.]+s$//' > summary
done

if grep -E '^no (constructors|custom attributes|fields|methods|properties):' "$run/native/err" >&2; then
    exit 1
fi
for suite in "${suites[@]}"; do
    cmp "$run/ref/$suite.rng" "$run/native/$suite.rng"
    cmp "$run/ref/$suite.jsonl" "$run/native/$suite.jsonl"
done
diff -qr "$run/ref/tests/goldens/pools" "$run/native/tests/goldens/pools"
cmp "$run/ref/summary" "$run/native/summary"
cat "$run/ref/summary"
jq -r '"actions=\([.games[].actions | length] | add) clonePoints=\([.games[].clonePoints | length] | add)"' "$run/replay.json"
