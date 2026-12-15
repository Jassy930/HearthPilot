#!/usr/bin/env bash
set -euo pipefail

out=$(realpath "${1:?需要一个新建的生成目录}")
# MSBuild 以真实路径列出源文件，软链接工作目录也必须使用同一根路径。
cd -P "$(dirname "$0")/../.."
version=10.0.13
tool=$out/IL2CXX
mkdir "$tool" "$out/pal" "$out/fixtures"
git -C "$tool" init -q
git -C "$tool" fetch -q --depth 1 --no-tags https://github.com/shin1m/IL2CXX.git 26198063207b7120dd8822bbba22fc87bfe2195b
git -C "$tool" checkout -q --detach FETCH_HEAD
git -C "$tool" submodule update --init --depth 1 -- IL2CXX/src/recyclone
git -C "$tool" apply --unidiff-zero --whitespace=error-all "$PWD/native/il2cxx/engine.patch"
cp native/il2cxx/gc_engine.h "$tool/IL2CXX/src/"

project=$tool/IL2CXX.Console/IL2CXX.Console.csproj
dotnet build "$project" -c Release -p:PalVersion="$version"
packages=$(dotnet msbuild "$project" -getProperty:NuGetPackageRoot)
package=$packages/microsoft.netcore.app.runtime.nativeaot.linux-x64/$version
cp "$package"/{LICENSE.TXT,THIRD-PARTY-NOTICES.TXT} "$out/pal/"
cp "$package"/runtimes/linux-x64/native/{libSystem.Native,libSystem.Globalization.Native,libSystem.Security.Cryptography.Native.OpenSsl}.a "$out/pal/"
cp native/il2cxx/{minipal_linux,compression}.cc "$out/pal/"
cp native/il2cxx/{compile.sh,IL2CXX-LICENSE} "$out/"

mkdir "$out/sources"
for project in exp/Experiment.csproj fasterstone/tests/engine-proof/EngineProof.csproj; do
    # 让 CallerFilePath 记录相对路径，异机运行源码检查时不能回读构建机的文件。
    dotnet build "$project" -c Release --no-incremental -p:PathMap="$PWD=." -p:HearthPilotSources="$out/sources" \
        -p:CustomAfterMicrosoftCommonTargets="$PWD/native/il2cxx/SourceList.targets"
done

# 导出的源码树可以没有 .git。比对实际传入编译器的文件，防止整份源码未进入任何程序集。
(
    export LC_ALL=C
    cd "$out/sources"
    sort -u {SabberStoneCore,HsSim,Experiment,EngineProof}.txt > compiled
    cd - >/dev/null
    if [[ -e .git ]]; then
        git -c core.quotepath=false ls-files '*.cs' | sed "s|^|$PWD/|" | sort -u > "$out/sources/expected"
    else
        find "$PWD" \( -name bin -o -name obj -o -name .worktrees -o -path "$PWD/native/build" \) -prune \
            -o -type f -name '*.cs' -print | sort -u > "$out/sources/expected"
    fi
    cd "$out/sources"
    comm -23 expected compiled > missing
    if [[ -s missing ]]; then
        echo "以下 C# 源码未进入转译程序集" >&2
        cat missing >&2
        exit 1
    fi
    echo "C# sources covered: $(wc -l < expected)"
)
ref=exp/bin/Release/net10.0
proof=fasterstone/tests/engine-proof/bin/Release/net10.0
cmp "$ref/SabberStoneCore.dll" "$proof/SabberStoneCore.dll"
cp -R "$proof"/{event-traces,legacy-generation-v1.sha256} "$out/fixtures/"
for dll in "$ref/HsSim.dll" "$ref/Experiment.dll" "$proof/EngineProof.dll"; do
    name=$(basename "$dll" .dll)
    dotnet --fx-version "$version" "$tool/IL2CXX.Console/bin/Release/net10.0/IL2CXX.Console.dll" \
        --target Unix --check-null --out "$out/$name" "$PWD/$dll"
done
