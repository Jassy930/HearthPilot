#!/usr/bin/env bash
# 只用固定 .NET 10.0.13 的两个原归档作对照，无需重编业务代码。
set -euo pipefail
ulimit -c 0
pal=$(realpath -e "${1:?请指定含 libSystem.Native.a 和 libaotminipal.a 的原版目录}")
cd "$(dirname "$0")"
run=$(mktemp -d)
trap 'if (( $? == 0 )); then rm -rf "$run"; else echo "保留失败用例 $run" >&2; fi' EXIT
for variant in original linux; do
    provider="$pal/libaotminipal.a"
    if [[ $variant == linux ]]; then provider=minipal_linux.cc; fi
    "${CXX:-clang++}" -std=c++20 -O2 -Wall -Wextra -UNDEBUG -pthread -fuse-ld=gold \
        -Wl,--wrap=clock_gettime,--wrap=time,--wrap=open,--wrap=open64,--wrap=read \
        test_minipal.cc "$pal/libSystem.Native.a" "$provider" -o "$run/$variant"
    "$run/$variant" > "$run/$variant.out"
    "$run/$variant" missing
done
test "$(wc -c < "$run/original.out")" -eq 324
cmp "$run/original.out" "$run/linux.out"
echo 'PASS System.Native clocks, entropy, short reads, interrupts and failures'
