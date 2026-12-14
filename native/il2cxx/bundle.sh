#!/usr/bin/env bash
# 打包已生成的 C++ 源码与公开数据，跳过构建缓存、本地模型和对局记录。
set -euo pipefail
cd "$(dirname "$0")/../.."
src=$(realpath -e "${1:-native/build/cpp/..}")
for name in HsSim Experiment EngineProof; do
    test -s "$src/$name/main.cc" && test -s "$src/$name/CMakeLists.txt" ||
        { echo "缺少 $name 的转译结果" >&2; exit 1; }
done
# 旧的 CallerFilePath 可能指向另一份仍然存在的源码树，导致源码检查读错文件。
if LC_ALL=C grep -rq --exclude-dir=build --include='*.cc' -E 'u"/[^"]+\.cs"sv' "$src"/{HsSim,Experiment,EngineProof}; then
    echo "转译结果包含构建机的绝对源码路径，请重新生成" >&2
    exit 1
else
    test "$?" -eq 1
fi
git ls-files -z -- LICENSE NOTICE 'exp/*.json' fasterstone/LICENSE fasterstone/NOTICE fasterstone/LICENSES \
    fasterstone/engine/LICENSE 'fasterstone/*.xml' 'fasterstone/*.json' 'fasterstone/*.b64' 'fasterstone/*.txt' \
    'fasterstone/*.sha256' native/Makefile native/il2cxx/README.md native/RESULTS.md native/sample.sh \
    'native/*.tsv' 'native/*.cpp' 'native/*.h' |
    tar --create --file=- --exclude=build --transform='s|^native/il2cxx/README\.md$|README.md|;s|^native/RESULTS\.md$|RESULTS.md|' \
        --null --files-from=- --directory="$src" \
        HsSim Experiment EngineProof fixtures pal compile.sh IL2CXX-LICENSE | gzip -1
