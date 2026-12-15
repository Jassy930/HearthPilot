#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
cd "$(dirname "$0")/.."
root=$PWD
fixtures=$(realpath "${1:?请指定固定版本 SoloStone 的根目录}")
bin=$(realpath "${2:-native/build/cpp}")
ref=$root/fasterstone/tests/engine-proof/bin/Release/net10.0/EngineProof.dll
dotnet=$(command -v dotnet)
test -f "$ref" && test -x "$bin/EngineProof" || { echo "请先构建对照版和原生版 EngineProof" >&2; exit 1; }
run=$(mktemp -d)
echo "测试结果保存在 $run"

# 每版使用自己的池和工作目录，旧回放只复制进临时目录。
for side in ref native; do
    mkdir "$run/$side"
    cp -R fasterstone "$run/$side/source"
    for path in tests/goldens tests/fixtures tests/transport-invariants/replays; do
        mkdir -p "$run/$side/source/$path"
        cp -R "$fixtures/$path/." "$run/$side/source/$path/"
    done
done

proofs=fasterstone/tests/engine-proof
{
    grep -oE '"--[a-z0-9-]+-only"' "$proofs/Program.cs" | sed 's/^"--//;s/-only"$//'
    grep -rhoE --include='*.cs' --exclude-dir=bin --exclude-dir=obj '\[GroupProof\("[a-z0-9-]+"' "$proofs" | cut -d'"' -f2
} | LC_ALL=C sort -u > "$run/suites"
test -s "$run/suites"

run_suite() (
    side=$1
    shift
    cd "$run/$side/source"
    logs=$run/$side/$suite
    mkdir "$logs"
    status=0
    timeout 1800 env -i HOME="$logs" TMPDIR="$logs" PATH=/usr/bin:/bin "$@" \
        < /dev/null > "$logs/out" 2> "$logs/err" || status=$?
    echo "$status" > "$logs/status"
    # 仅去除三种诊断计时，保留快照字节数、搜索节点数等实际结果。
    sed -E '/^ANNOUNCEMENT-HOOK /s/ ms=[0-9.]+$//; /^PASS history /s/wall=[0-9.]+ms/wall/; /^rewind snapshot: /s/save\+load=[0-9.]+ms$/save+load/' \
        "$logs/out" > "$logs/comparable"
)

compare() {
    local suite=$1 a b
    shift
    run_suite ref "$dotnet" "$ref" "$@"
    run_suite native "$bin/EngineProof" "$@"
    a=$run/ref/$suite
    b=$run/native/$suite
    if [[ $(<"$a/status") != 0 || $(<"$b/status") != 0 ]]; then
        echo "$suite 退出码 ref=$(<"$a/status") native=$(<"$b/status")"
    elif grep -qE '^no (constructors|custom attributes|fields|methods|properties):' "$b/err"; then
        echo "$suite 缺少反射元数据，详见 $b/err"
    elif ! cmp -s "$a/comparable" "$b/comparable"; then
        echo "$suite 输出不同"
    else
        passed=$((passed + 1))
        return
    fi
    failed=$((failed + 1))
}

passed=0
failed=0
while read -r suite; do
    compare "$suite" "--$suite-only"
done < "$run/suites"
compare renew-replay-selftest --renew-replay-selftest
compare lethal-discover --lethal-spell-only --discover
compare lethal-pending --lethal-spell-only --pending
compare lethal-discover-pending --lethal-spell-only --discover --pending
compare cross-class-keywords --cross-class-only --keywords
for suite in effect-context resolution decisions snapshot; do
    compare "$suite-full" "--$suite-only" --full
done
echo "通过 $passed 组，失败或输出不同 $failed 组"
test "$failed" -eq 0
