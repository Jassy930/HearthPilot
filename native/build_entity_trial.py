"""为 Linux x86-64 的原生 Experiment 单独重链实体属性分派试验版。"""
import argparse
import os
from pathlib import Path
import shlex
import subprocess
from tempfile import TemporaryDirectory


def commands(work, target):
    result = subprocess.check_output(["ninja", "-C", work, "-t", "commands", target], text=True)
    return shlex.split(result.splitlines()[-1])


def symbols(path, kind, prefix):
    with subprocess.Popen(["nm", "--defined-only", "--no-sort", path], stdout=subprocess.PIPE, text=True) as proc:
        selected = {line.split()[-1] for line in proc.stdout if f" {kind} _ZN6il2cxx9{prefix}" in line}
        if proc.wait():
            raise RuntimeError(f"无法读取符号 {path}")
    return selected


def bind(obj, original, target):
    # 两个模板名等长，参数完全由本次编译器编码。只接管已有的弱入口。
    methods = symbols(obj, "W", "f__methodI")
    entries = symbols(obj, "T", "f__directI")
    changes = {name: name.replace("9f__directI", "9f__invokeI", 1) for name in entries}
    if len(methods) != 130 or len(changes) != 14 or symbols(obj, "W", "f__invokeI"):
        raise ValueError("当前编译产物与属性试验不兼容")
    expected = methods | set(changes.values())
    if expected - symbols(original, "W", "f__"):
        raise ValueError("原始 Experiment 缺少预期的弱分派入口，检查源码版本和符号表")
    rename = obj.with_suffix(".names")
    rename.write_text("".join(f"{a} {b}\n" for a, b in changes.items()))
    subprocess.run(["objcopy", "--redefine-syms", rename, obj, target], check=True)
    if symbols(target, "T", "f__invokeI") != set(changes.values()):
        raise ValueError("试验入口与原接口不符")


def build(project, output):
    work = project.resolve() / "build"
    output = output.absolute()
    if output.exists():
        raise FileExistsError(output)
    compile_args = commands(work, "CMakeFiles/Experiment.dir/Unity/unity_0_cxx.cxx.o")
    link = commands(work, "Experiment")
    if ("-include-pch" not in compile_args or "-MD" not in compile_args or
            link[:2] != [":", "&&"] or link[-2:] != ["&&", ":"] or "-fuse-ld=gold" not in link or
            link.count("-o") != 1 or link[link.index("-o") + 1] != "Experiment"):
        raise ValueError("需要带 Clang 预编译头和 gold 的原生 Experiment 构建目录")
    with TemporaryDirectory(dir=output.parent) as tmp:
        folder = Path(tmp)
        obj, trial = folder / "getters.o", folder / "trial.o"
        source = Path(__file__).resolve().with_name("entity_getters.cpp")
        subprocess.run([*compile_args[:compile_args.index("-MD")], "-c", source, "-o", obj], cwd=tmp, check=True)
        bind(obj, work / "Experiment", trial)
        link = [work / arg if arg.startswith("CMakeFiles/") else arg for arg in link[2:-2]]
        subprocess.run([*link, trial, "-Wl,--wrap=main,-s,--no-map-whole-files,--no-threads"], cwd=tmp, check=True)
        os.link(folder / "Experiment", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path, help="原始转译目录中的 Experiment 工程")
    parser.add_argument("output", type=Path, help="尚不存在的试验程序路径")
    opts = parser.parse_args()
    build(opts.project, opts.output)
