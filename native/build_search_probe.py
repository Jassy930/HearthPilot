"""用 Experiment 自己的 Ninja 编译参数和预编译头构建 Linux 异常探针。"""
import argparse
from pathlib import Path
import shlex
import subprocess
from tempfile import TemporaryDirectory


def build(project, output):
    work = project.resolve() / "build"
    target = "CMakeFiles/Experiment.dir/Unity/unity_0_cxx.cxx.o"
    commands = subprocess.check_output(["ninja", "-C", work, "-t", "commands", target], text=True)
    args = shlex.split(commands.splitlines()[-1])
    if "-include-pch" not in args or "-MD" not in args:
        raise ValueError("需要带 Clang 预编译头的 Experiment 构建目录")
    output = output.resolve()
    if output.exists():
        raise FileExistsError(output)
    source = Path(__file__).resolve().with_name("search_probe.cpp")
    with TemporaryDirectory(dir=output.parent) as tmp:
        probe = Path(tmp) / "probe.so"
        # 原生程序的 PIE 预编译头不能用 -fPIC 读取。只将类型访问器按原参数编译。
        reader = Path(tmp) / "exception.o"
        subprocess.run([*args[:args.index("-MD")], "-c", source.with_name("search_probe_exception.cpp"),
                        "-o", reader], cwd=work, check=True)
        subprocess.run([args[0], "-std=c++20", "-O2", "-fPIC", "-shared", "-Wl,-z,defs",
                        source, reader, "-ldl", "-o", probe], check=True)
        probe.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path, help="含 declarations.h 和 build 子目录的生成工程 Experiment")
    parser.add_argument("output", type=Path)
    opts = parser.parse_args()
    build(opts.project, opts.output)
