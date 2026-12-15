"""统计已校验自博弈轨迹的零访问决策。单路原生探针可进一步按根决策关联异常。"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys


def read_probe(lines):
    totals = None
    events = defaultdict(Counter)
    for line in lines:
        if line.startswith("HP_SEARCH_TOTAL "):
            if totals is not None:
                raise ValueError("重复的探针汇总，必须按分片分别核对")
            _, roots, workers, reported = line.split()
            totals = int(roots), int(workers), int(reported)
        elif line.startswith("HP_SEARCH "):
            _, root, kind, site = line.split()
            if kind not in ("simulation", "private") or totals is not None:
                raise ValueError("异常记录的类别或位置无效")
            events[int(root)][kind + "/" + site] += 1
    if not totals or not 0 < totals[1] <= totals[0] or any(not 0 < k <= totals[0] for k in events):
        raise ValueError("缺少完整的探针汇总或异常序号越界")
    if sum(sum(c.values()) for c in events.values()) != totals[2]:
        raise ValueError("探针异常行数与汇总不同，不能关联截断的日志")
    return totals[0], totals[1], events


def report(lines, log=None, details=False, coverage=False):
    roots, workers, events = read_probe(log) if log is not None else (None, None, {})
    # 并发时各局按完成顺序写盘，根请求的编号无法确定属于哪一局。
    aligned = workers == 1
    counts = Counter()
    sources = Counter()
    kinds = Counter()
    by_source = defaultdict(Counter)
    rows = []
    for line in lines:
        game = json.loads(line)
        counts["games"] += 1
        watfin = set()
        previous = None
        for index, step in enumerate(game["Steps"]):
            counts["steps"] += 1
            root = counts["steps"]
            observed = events.get(root, {}) if aligned else {}
            actions = step["Actions"]
            if coverage and index:
                # 单动作也会推进选择阶段，只看当前步之前同一行动方实际选过的卡号。
                prior = game["Steps"][index - 1]
                chosen = prior["Actions"][prior["ChosenIdx"]]
                previous = (prior["Seat"], chosen["SourceCardId"]) if chosen["ActionType"] == 4 else None
                if previous and previous[1] == "JAIL_EVENT_100":
                    watfin.add((prior["Seat"], chosen["TargetCardId"]))
            if len(actions) == 1:
                if observed:
                    raise ValueError(f"单动作步骤出现搜索异常，根序号不匹配 {root}")
                continue
            visits = step["SearchVisits"]
            if len(actions) < 2 or len(visits) != len(actions) or any(type(v) is not int or v < 0 for v in visits):
                raise ValueError(f"搜索访问量无效 {root}")
            total = sum(visits)
            counts["search_visits"] += total
            counts["search_steps" if total else "zero_visit_steps"] += 1
            if total and not observed and not coverage:
                continue
            # 混合动作的第一项常为结束回合，不能以此推断失败原因。
            source = None
            if all(a["ActionType"] == 4 for a in actions):
                ids = {a["SourceCardId"] for a in actions}
                source = ids.pop() if len(ids) == 1 else None
            if coverage:
                stats = by_source[source or "other"]
                stats["steps"] += 1
                stats["zero"] += not total
                if source:
                    key = (step["Seat"], source)
                    for label, match in (("continued", key == previous), ("after_watfin", key in watfin),
                                         ("distinct_targets", len({a["TargetCardId"] for a in actions}) > 1)):
                        if match:
                            stats[label + "_steps"] += 1
                            stats[label + "_zero"] += not total
            if not total:
                sources[source or "other"] += 1
                if aligned:
                    kinds["+".join(sorted({k.split("/", 1)[0] for k in observed})) or "unattributed"] += 1
            if details and (not total or observed):
                rows.append(dict(seed=game["Seed"], seat=game["Seat"], group=game["GroupId"], step=index,
                                 actor=step["Seat"], turn=step["Turn"], root=root, visits=total,
                                 choice_source=source, exceptions=observed if aligned else None))
    if not counts["steps"] or (roots is not None and roots != counts["steps"]):
        raise ValueError(f"轨迹步数 {counts['steps']} 与根请求数 {roots} 不匹配")
    result = {k: counts[k] for k in ("games", "steps", "search_steps", "search_visits", "zero_visit_steps")}
    result["zero_by_choice_source"] = sources
    if coverage:
        result["coverage"] = by_source
    if log is not None:
        totals = Counter()
        for values in events.values():
            totals.update(values)
        result.update(probe_threads=workers, aligned=aligned, exceptions=totals)
        if aligned:
            result["zero_by_observed_exception"] = kinds
    if details:
        result["details"] = rows
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rollout", help="一个完整 JSONL 或逐局 zstd 分片，- 读取标准输入")
    parser.add_argument("--log", type=Path, help="同一分片的原生探针日志")
    parser.add_argument("--details", action="store_true", help="列出零访问或观察到异常的步骤")
    parser.add_argument("--coverage", action="store_true", help="按选择来源、相邻步骤和此前 Watfin 同号选择统计分母")
    opts = parser.parse_args()
    if opts.rollout == "-":
        lines = sys.stdin
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp"))
        from check_matchups import read_shard
        lines = read_shard(Path(opts.rollout))
    if opts.log:
        with opts.log.open() as log:
            result = report(lines, log, opts.details, opts.coverage)
    else:
        result = report(lines, details=opts.details, coverage=opts.coverage)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
