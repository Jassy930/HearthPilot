#!/usr/bin/env bash
# 仅在另行导出的干净源码中应用实验。普通工作树只做 --check。
set -euo pipefail
ulimit -c 0
cd "$(dirname "$0")/.."
patch=native/fork_tags.patch

# 零上下文补丁包含纯插入。必须逐文件比对完整 Git blob，不能只靠行号。
verify_fork_sources() {
    local side=$1 key value name rest file expected count=0
    while read -r key value name rest; do
        case "$key" in
            diff) file=${name#a/} ;;
            index)
                if [[ $side == before ]]; then expected=${value%%..*}; else expected=${value##*..}; fi
                if [[ ! -f $file || $(git hash-object --no-filters "$file") != "$expected" ]]; then
                    echo "标签试验源码不符 ($side) $file" >&2
                    exit 1
                fi
                count=$((count + 1)) ;;
        esac
    done < "$patch"
    (( count > 0 ))
}

if [[ ${1-} == --check ]]; then
    verify_fork_sources before
    exec git apply --check --unidiff-zero "$patch"
fi
if [[ -e .git || -L native/build || ( ${1-} == --proof && -e native/build/cpp ) ]]; then
    echo "仅在独立源码导出目录中运行试验" >&2
    exit 1
fi
export GIT_CEILING_DIRECTORIES="$(dirname "$PWD")"
export CUDA_VISIBLE_DEVICES="" DOTNET_PROCESSOR_COUNT=1 DOTNET_CLI_TELEMETRY_OPTOUT=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ ${1-} == --frames && $# == 6 ]]; then
    verify_fork_sources after
    shift
    log=$(mktemp native/build/tag-check.XXXXXXXX)
    "${PYTHON:-python3}" -B native/compare_search.py "$@" 2>&1 | tee "$log"
    if ! grep -qx TAG_FORK_REUSE "$log" || grep -q TAG_FORK_WRITE "$log"; then
        echo "未发生标签复用或检测到未分离写入，检查 $log" >&2
        exit 1
    fi
    echo "TAG_FRAMES_OK $log"
    exit 0
fi
if [[ ${1-} != --proof || $# != 1 ]]; then
    echo "用法：bash native/check_fork_tags.sh --check | --proof | --frames 原版 候选 词表包 首种子 种子数" >&2
    exit 2
fi
verify_fork_sources before
git apply --unidiff-zero "$patch"
verify_fork_sources after
git apply --reverse --check --unidiff-zero "$patch"

dotnet build fasterstone/tests/engine-proof/EngineProof.csproj -c Release -m:1 --disable-build-servers \
    -p:UseSharedCompilation=false -p:GeneratePackageOnBuild=false -p:NuGetAudit=false
cd fasterstone
proof=tests/engine-proof/bin/Release/net10.0/EngineProof.dll
for mode in off on; do
    flag=0
    if [[ $mode == on ]]; then flag=1; fi
    log=$(mktemp tests/engine-proof/bin/Release/net10.0/tag-proof.XXXXXXXX)
    AUTOSTONE_FORK_TAGS=$flag dotnet "$proof" --fork-tags-only 2>&1 | tee "$log"
    grep -qx "TAG_FORK_OK $mode" "$log"
    if grep -q TAG_FORK_WRITE "$log"; then exit 1; fi
done
AUTOSTONE_FORK_TAGS=1 dotnet "$proof" --lazy-clone-only
