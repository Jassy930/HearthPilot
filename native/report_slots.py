"""对照真实类型和按整链首槽归类的估计。只计单个未剥离符号的原生版本。"""
from collections import Counter
from pathlib import Path
import re
import subprocess
import sys


def parse(log):
    actual, first = Counter(), Counter()
    calls = samples = crossed = tail = overflow = foreign = mixed = 0
    slots = head_slots = expected_slots = expected_bytes = 0
    for row in log:
        if row.startswith("HP_SLOT_TOTAL "):
            _, n, k, gc, left, large, unknown, other, count, size = row.split()
            expected_slots += int(count)
            expected_bytes += int(size)
            calls += int(n)
            samples += int(k)
            crossed += int(gc)
            tail += int(left)
            overflow += int(large)
            foreign += int(unknown)
            mixed += int(other)
        elif row.startswith("HP_SLOT "):
            _, addr, n, size, heads, estimate = row.split()
            key = int(addr, 16)
            actual[key] += int(size)
            first[key] += int(estimate)
            slots += int(n)
            head_slots += int(heads)
    kept = samples - crossed - tail - overflow - foreign
    if not (0 < kept <= samples <= calls and 0 <= mixed <= slots == head_slots == expected_slots and
            kept <= slots and 0 < actual.total() == first.total() == expected_bytes):
        raise ValueError("探针记录不完整，检查程序退出码与日志")
    return actual, first, dict(calls=calls, sampled=samples, kept=kept, crossed=crossed, tail=tail,
                               overflow=overflow, foreign=foreign, mixed=mixed, slots=slots)


def symbols(lines, wanted):
    found = {}
    for row in lines:
        if "::v__instance" not in row:
            continue
        fields = row.split(None, 2)
        if len(fields) != 3 or fields[1] in ("U", "w", "v"):
            continue
        key = int(fields[0], 16)
        name = fields[2].strip()
        if key not in wanted or not name.endswith(">::v__instance") or "t__type_of<" not in name:
            continue
        name = name.split("t__type_of<", 1)[1].removesuffix(">::v__instance")
        name = name.replace("il2cxx::", "").removeprefix("t_")
        found[key] = re.sub(r"_(2e|2b|5b|5d|3c|3e|5f|7c|2c|60)", lambda m: chr(int(m[1], 16)), name)
    if missing := wanted - found.keys():
        raise ValueError(f"{len(missing)} 个类型无法解析，首个偏移为 {min(missing):x}，请核对同版未剥离符号的程序")
    return found


def main(binary, logs):
    actual, first = Counter(), Counter()
    for path in logs:
        with Path(path).open() as stream:
            a, b, stats = parse(stream)
        actual.update(a)
        first.update(b)
        print(path, stats)
    with subprocess.Popen(["nm", "-C", "--defined-only", "--no-sort", binary],
                          stdout=subprocess.PIPE, text=True) as p:
        names = symbols(p.stdout, actual.keys())
        if p.wait():
            raise RuntimeError("nm 未正常结束")
    total = actual.total()
    print("已识别样本字节", total, "类型数", len(names))
    print("实际字节\t首槽推算字节\t实际占比\t差值百分点\t类型")
    for k, size in actual.most_common(40):
        print(f"{size}\t{first[k]}\t{100*size/total:.2f}\t{100*(size-first[k])/total:+.2f}\t{names[k]}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit("用法: report_slots.py Experiment 分片日志 [...]")
    main(sys.argv[1], sys.argv[2:])
