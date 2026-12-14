"""离线核对完整排表和自博弈轨迹，避免部分对局失败后仍按计划数计速。"""
import argparse
from collections import Counter
from itertools import chain
import json
import math
from pathlib import Path


def check(plan, lines, groups):
    labels = [d["Label"] for d in plan["Decks"]]
    first = plan["First"]
    pairs = plan["Pairs"]
    if (type(first) is not int or first < 0 or not pairs or first + len(pairs) > 2**31
            or len(labels) < 2 or len(set(labels)) != len(labels)
            or any(len(pair) != 2 or any(type(i) is not int or not 0 <= i < len(labels)
                                         for i in pair) for pair in pairs)):
        raise ValueError("Invalid match plan")
    if not 1 <= groups <= 8:
        raise ValueError("Expected a nonempty schedule and group_k in 1..8")
    seen, primary, opponent, stats = set(), set(), set(), Counter()
    for line in lines:
        game = json.loads(line)
        key = seed, seat, group = game["Seed"], game["Seat"], game["GroupId"]
        if (any(type(i) is not int for i in (*key, game["Winner"]))
                or key in seen or not 0 <= seed - first < len(pairs) or seat not in (1, 2)
                or not 0 <= group < groups or game["Winner"] not in (0, 1, 2)):
            raise ValueError(f"Invalid or duplicate game {key}")
        seen.add(key)
        a, b = pairs[seed - first]
        if (game["Primary"], game["Opponent"]) != (labels[a], labels[b]):
            raise ValueError(f"Wrong decks in {key}")
        primary.add(labels[a])
        opponent.add(labels[b])
        stats["mirrors"] += a == b
        searched = set()
        for step in game["Steps"]:
            n = len(step["Actions"])
            if (type(step["Seat"]) is not int or step["Seat"] not in (1, 2)
                    or type(step["ChosenIdx"]) is not int or not 0 <= step["ChosenIdx"] < n):
                raise ValueError(f"Invalid action in {key}")
            stats["steps"] += 1
            if n == 1:
                continue
            q, visits = step["SearchQ"], step["SearchVisits"]
            if (len(q) != n or len(visits) != n or not all(map(math.isfinite, q))
                    or not math.isfinite(step["RootValueLogit"])
                    or any(type(v) is not int or not 0 <= v < 2**31 for v in visits)):
                raise ValueError(f"Invalid search in {key}")
            count = sum(visits)
            stats["search_visits"] += count
            if count:
                searched.add(step["Seat"])
                stats["search_steps"] += 1
            else:
                stats["zero_visit_steps"] += 1
        if searched != {1, 2}:
            raise ValueError(f"Missing two-sided search in {key}")
    expected = 2 * groups * len(pairs)
    if len(seen) != expected:
        raise ValueError(f"Expected {expected} games, got {len(seen)}")
    decks = primary | opponent
    return dict(stats, games=expected, primary=len(primary), opponent=len(opponent), decks=len(decks),
                archetypes=len({label.rsplit(" #", 1)[0] for label in decks}))


def read_shard(path):
    with path.open(encoding="utf-8-sig") as f:
        yield from f


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("rollout", type=Path, nargs="+")
    parser.add_argument("--group-k", type=int, default=1)
    args = parser.parse_args()
    lines = chain.from_iterable(map(read_shard, args.rollout))
    print(json.dumps(check(json.loads(args.plan.read_text(encoding="utf-8")), lines, args.group_k)))
