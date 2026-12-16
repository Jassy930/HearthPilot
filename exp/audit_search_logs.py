"""核对 sample.sh 分片日志，统计从 8ac4908 起可见的 Gumbel 模拟拒绝。"""
import argparse
import json
from pathlib import Path


def _root_counts(failures, details):
    # 只按方向和本局的主座归组。两位行动者可以有相同的决策序号。
    def key(row):
        return row["round"], row["seed"], row["primary"], row["group"]

    by_game = {}
    for row in details:
        roots = by_game.setdefault(key(row), {})
        index = row["actor"], row["decision"]
        if (index in roots or row["actor"] not in (1, 2) or row["decision"] <= 0
                or not 0 <= row["attempts"] <= row["budget"] or row["visits"] < 0
                or min(row["worlds"], row["actions"]) < 0 or not (row["worlds"] or row["actions"])
                or row["fallback"] not in (0, 1) or row["timed"] not in (0, 1)
                or (row["fallback"] and row["visits"])):
            raise ValueError(f"Invalid or duplicate root rejection: {row}")
        roots[index] = row
    missing = 0
    for failure in failures:
        roots = by_game.pop(key(failure), {})
        if not roots:
            missing += 1  # 旧程序只报告整局，不能推断有无回退。
            continue
        first = next(iter(roots.values()))
        if any(first[k] != int(v) for k, v in (item.split("=") for item in failure["first"].split())):
            raise ValueError(f"First root rejection disagrees: {key(failure)}")
        if any(sum(row[field] for row in roots.values()) != failure[field] for field in ("actions", "worlds")):
            raise ValueError(f"Root rejection totals disagree: {key(failure)}")
    if by_game:
        raise ValueError("Root rejection without a game summary")
    return dict(unreported_games=missing, reported=len(details), fallbacks=sum(r["fallback"] for r in details),
                full_rejections=sum(r["fallback"] and not r["timed"] and
                                    r["actions"] == r["attempts"] == r["budget"] > 0 for r in details),
                with_visits=sum(r["visits"] > 0 for r in details), observed=details)


def audit(directory, *, roots=False):
    plan = json.loads((directory / "plan.json").read_text())
    first, seeds = plan["First"], len(plan["Pairs"])
    duel = (directory / "duel.json").is_file()
    rounds = ("primary", "opponent") if duel else ("rollout",)
    n = len(list(directory.glob(f"{rounds[0]}-*.log")))
    if not 0 < n <= seeds:
        raise ValueError("Missing or invalid shard count")
    pool = directory / "population.json"
    size = len(json.loads(pool.read_text())) if pool.exists() else None
    failures, details = [], []
    for prefix in rounds:
        expected = {f"{prefix}-{i}" for i in range(n)}
        logs = {p.stem for p in directory.glob(f"{prefix}-*.log")}
        parts = [p.name.removesuffix(s) for s in (".jsonl", ".jsonl.zst")
                 for p in directory.glob(f"{prefix}-*{s}")]
        if logs != expected or len(parts) != n or set(parts) != expected:
            raise ValueError(f"Missing or duplicate {prefix} shard")
        seen = set()
        for i in range(n):
            path = directory / f"{prefix}-{i}.log"
            start, end = first + i * seeds // n, first + (i + 1) * seeds // n
            lines = path.read_text().splitlines()
            if "AutoStone opponent hand age: masked" not in lines:
                raise ValueError(f"Unconfirmed age mask in {path}")
            if size is not None and f"Public population installed: {size}" not in lines:
                raise ValueError(f"Unconfirmed public population in {path}")
            # 客户端缓存统计可能在 JSON 摘要之后才写入。
            stats, = (json.loads(line) for line in lines if line.startswith('{"games":'))
            games = 2 * (end - start)
            if stats["games"] != games or stats["errors"] or (duel and stats["valid"] != games):
                raise ValueError(f"Incomplete games in {path}")
            for line in lines:
                if roots and line.startswith("GUMBEL_ROOT_REJECT "):
                    row = {k: int(v) for k, v in (x.split("=") for x in line.split()[1:])}
                    if not start <= row["seed"] < end:
                        raise ValueError(f"Root rejection in wrong shard: {path}")
                    details.append(dict(round=prefix, **row))
                if not line.startswith("GUMBEL_REJECT "):
                    continue
                totals, where = line.removeprefix("GUMBEL_REJECT ").split(" first ")
                values = {k: int(v) for k, v in (x.split("=") for x in totals.split())}
                key = seed, seat = values["seed"], values["primary"]
                if (key in seen or not start <= seed < end or seat not in (1, 2) or values["group"] != 0
                        or min(values["worlds"], values["actions"]) < 0 or not (values["worlds"] or values["actions"])):
                    raise ValueError(f"Invalid or duplicate rejection in {path}")
                seen.add(key)
                # 首次拒绝的行动者不能代表同局其余失败分支的行动者。
                failures.append(dict(round=prefix, **values, first=where))
    result = dict(games=2 * seeds * len(rounds), affected_games=len(failures),
                  worlds=sum(x["worlds"] for x in failures), actions=sum(x["actions"] for x in failures),
                  observed=failures)
    if roots:
        result["roots"] = _root_counts(failures, details)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--roots", action="store_true", help="核对每次异常搜索的访问、回退及整局拒绝总数")
    args = parser.parse_args()
    print(json.dumps(audit(args.directory, roots=args.roots), ensure_ascii=False))
