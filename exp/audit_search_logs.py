"""核对 sample.sh 分片日志，统计从 8ac4908 起可见的 Gumbel 模拟拒绝。"""
import argparse
import json
from pathlib import Path


def audit(directory):
    plan = json.loads((directory / "plan.json").read_text())
    first, seeds = plan["First"], len(plan["Pairs"])
    duel = (directory / "duel.json").is_file()
    rounds = ("primary", "opponent") if duel else ("rollout",)
    n = len(list(directory.glob(f"{rounds[0]}-*.log")))
    if not 0 < n <= seeds:
        raise ValueError("Missing or invalid shard count")
    pool = directory / "population.json"
    size = len(json.loads(pool.read_text())) if pool.exists() else None
    failures = []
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
    return dict(games=2 * seeds * len(rounds), affected_games=len(failures),
                worlds=sum(x["worlds"] for x in failures), actions=sum(x["actions"] for x in failures),
                observed=failures)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(audit(parser.parse_args().directory), ensure_ascii=False))
