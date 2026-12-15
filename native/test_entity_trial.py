"""在已生成的 Linux Experiment 工程上检查绑定和异常路径，无需重链客户端。"""
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from build_entity_trial import bind, build, commands


def check(project, tmp):
    src = Path(__file__).resolve().parent
    work = project / "build"
    original = work / "Experiment"
    args = commands(work, "CMakeFiles/Experiment.dir/Unity/unity_0_cxx.cxx.o")
    obj = tmp / "getters.o"
    subprocess.run([*args[:args.index("-MD")], "-c", src / "entity_getters.cpp", "-o", obj], cwd=tmp, check=True)
    bind(obj, original, tmp / "trial.o")
    try:
        build(tmp, obj)
    except FileExistsError:
        pass
    else:
        raise AssertionError("允许覆盖原文件")

    # 非泛型接口的分派模板必须来自本次构建，不能由替身仿写。
    types = (project / "src/types.h").read_text()
    start = types.index("template<typename T_interface>\ninline const std::pair<void**, void**>* f__implementation")
    end = types.index("template<typename T_interface, size_t A_i, size_t A_j>", start)
    (tmp / "declarations.h").write_text("namespace il2cxx {\n" + types[start:end] + "}\n")
    test = tmp / "fixture"
    subprocess.run([args[0], "-std=c++20", "-O2", "-I", tmp, src / "test_entity_trial.cpp", "-o", test],
                   cwd=tmp, check=True)
    subprocess.run([test], cwd=tmp, check=True)
    try:
        bind(obj, test, tmp / "bad.o")
    except ValueError as error:
        if "缺少预期" not in str(error):
            raise
    else:
        raise AssertionError("无对应原始符号也允许构建")
    print("实体属性分派检查通过")


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        check(Path(sys.argv[1]).resolve(), Path(folder))
