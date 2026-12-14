#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CC=${CC:-clang} CXX=${CXX:-clang++}
for name in HsSim Experiment EngineProof; do
    cmake -G Ninja -S "$name" -B "$name/build" -DPAL="$PWD/pal" -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CXX_FLAGS_RELEASE="${CPP_OPT:--O2} -DNDEBUG -fwrapv -fno-strict-aliasing -ffp-contract=off -Wno-narrowing" \
        -DCMAKE_EXE_LINKER_FLAGS=-fuse-ld=gold -DCMAKE_UNITY_BUILD=ON -DCMAKE_UNITY_BUILD_BATCH_SIZE=14
    cmake --build "$name/build" --parallel "${JOBS:-4}"
    install -Dm755 "$name/build/$name" "bin/$name"
done
cp -R fixtures/* bin/
