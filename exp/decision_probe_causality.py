"""按完整双边行动顺序复核历史游标。仅适用于逐次记录决策的 rollout，不接受旁支或截断片段。"""

import argparse
from collections import Counter
import json
from pathlib import Path


def check_cursors(game):
    steps = game["Steps"]
    where = f"seed {game['Seed']}, primary {game['Seat']}"
    if any(row.get("EventCursor", 0) != 0 for row in game["Turn0Samples"]):
        raise ValueError(f"Opening has an event prefix at {where}")
    histories = (game["EventsSeat1"], game["EventsSeat2"])
    if len(histories[0]) != len(histories[1]):
        raise ValueError(f"Different history lengths at {where}")
    positions = []
    previous = 0
    for i, (a, b) in enumerate(zip(*histories, strict=True)):
        turn, kind = a["Turn"], a["EventType"]
        if (turn != b["Turn"] or kind != b["EventType"] or a["IsOwn"] == b["IsOwn"]
                or not previous <= turn <= game["Turns"] or not 1 <= kind <= 13):
            raise ValueError(f"Inconsistent seat histories at {where}, event {i}")
        previous = turn
        # 12 为开局自动触发，13 为爆牌。两者占原始游标位置，但没有对应的外部决策。
        if kind == 12 and (turn != 0 or positions):
            raise ValueError(f"Late opening trigger at {where}, event {i}")
        if kind <= 11:
            positions.append(i)
    if len(positions) != len(steps):
        raise ValueError(f"Expected one action event per step at {where}")
    ends = []
    for j, (step, i) in enumerate(zip(steps, positions, strict=True)):
        seat, turn = step["Seat"], step["Turn"]
        kind = step["Actions"][step["ChosenIdx"]]["ActionType"] + 1
        event = histories[0][i]
        if (step["EventCursor"] != i or seat != (1 if event["IsOwn"] else 2)
                or turn != event["Turn"] or turn != step["State"]["Turn"] or kind != event["EventType"]):
            raise ValueError(f"Misaligned decision at {where}, step {j}, expected cursor {i}")
        if kind == 6 and j + 1 < len(steps):
            # 结束回合的观测包含切换时的爆牌，游标停在下一个决策之前。终局不再写入 EOT。
            ends.append((seat, steps[j + 1]["Turn"], positions[j + 1]))
    if len(ends) != len(game["EotSamples"]):
        raise ValueError(f"Wrong number of EOT samples at {where}")
    for j, (row, expected) in enumerate(zip(game["EotSamples"], ends, strict=True)):
        if (row["Seat"], row["Turn"], row["EventCursor"]) != expected or row["State"]["Turn"] != row["Turn"]:
            raise ValueError(f"Misaligned EOT at {where}, sample {j}, expected {expected}")


def audit(directories, seeds):
    from decision_probe import read_selected
    from deck_pool import read_plan

    counts = Counter()
    for directory in directories:
        plan = read_plan(directory / "plan.json", {})
        selected = set(sorted(plan)[:seeds])
        for game in read_selected(directory, plan, selected, partial=seeds is not None):
            check_cursors(game)
            counts["games"] += 1
            for key in ("Steps", "EotSamples", "Turn0Samples", "EventsSeat1", "EventsSeat2"):
                counts[key] += len(game[key])
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline-dirs", type=Path, nargs="+", required=True, help="已校验的双座位排表")
    parser.add_argument("--seeds", type=int, help="每份排表取前 N 个种子的双边对局，默认全量")
    args = parser.parse_args()
    if args.seeds is not None and args.seeds < 1:
        parser.error("Expected positive --seeds")
    print(json.dumps(audit(args.offline_dirs, args.seeds)))
