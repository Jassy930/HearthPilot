#!/usr/bin/env bash
set -euo pipefail

out=$(realpath "${1:?需要一个新建的生成目录}")
cd "$(dirname "$0")/../.."
version=10.0.13
tool=$out/IL2CXX
mkdir "$tool" "$out/pal" "$out/fixtures"
git -C "$tool" init -q
git -C "$tool" fetch -q --depth 1 --no-tags https://github.com/shin1m/IL2CXX.git 26198063207b7120dd8822bbba22fc87bfe2195b
git -C "$tool" checkout -q --detach FETCH_HEAD
git -C "$tool" submodule update --init --depth 1 -- IL2CXX/src/recyclone
git -C "$tool" apply --unidiff-zero --whitespace=error-all "$PWD/native/il2cxx/engine.patch"

project=$tool/IL2CXX.Console/IL2CXX.Console.csproj
dotnet build "$project" -c Release -p:PalVersion="$version"
packages=$(dotnet msbuild "$project" -getProperty:NuGetPackageRoot)
package=$packages/microsoft.netcore.app.runtime.nativeaot.linux-x64/$version
cp "$package"/{LICENSE.TXT,THIRD-PARTY-NOTICES.TXT} "$out/pal/"
cp "$package"/runtimes/linux-x64/native/{libSystem.Native,libSystem.Globalization.Native,libSystem.Security.Cryptography.Native.OpenSsl,libSystem.IO.Compression.Native,libaotminipal}.a "$out/pal/"
cp native/il2cxx/{compile.sh,IL2CXX-LICENSE} "$out/"

dotnet build exp/Experiment.csproj -c Release
dotnet build fasterstone/tests/engine-proof/EngineProof.csproj -c Release
ref=exp/bin/Release/net10.0
proof=fasterstone/tests/engine-proof/bin/Release/net10.0
cmp "$ref/SabberStoneCore.dll" "$proof/SabberStoneCore.dll"
cp -R "$proof"/{event-traces,legacy-generation-v1.sha256} "$out/fixtures/"
for dll in "$ref/HsSim.dll" "$ref/Experiment.dll" "$proof/EngineProof.dll"; do
    name=$(basename "$dll" .dll)
    dotnet --fx-version "$version" "$tool/IL2CXX.Console/bin/Release/net10.0/IL2CXX.Console.dll" \
        --target Unix --check-null --out "$out/$name" "$PWD/$dll"
done
