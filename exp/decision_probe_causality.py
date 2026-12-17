"""按完整双边行动顺序复核历史游标。仅适用于逐次记录决策的 rollout，不接受旁支或截断片段。"""

import argparse
from collections import Counter
import json
from pathlib import Path


def _rewind(game, histories, positions, i, j):
    # 只有前一条原始事件正是该座的重来应答，下一次决策才可能回到 T。
    # 还原后可能先追加 T 的爆牌，因此下降位置 i 不一定是下一次决策的游标。
    steps = game["Steps"]
    if not 0 < j < len(steps) - 1 or positions[j] != i - 1:
        return False
    before, answer, after = steps[j - 1:j + 2]
    seat, turn = after["Seat"], after["Turn"]
    if (not before["Seat"] == answer["Seat"] == seat
            or not 0 < turn == before["Turn"] == answer["Turn"] - 1 == histories[0][i]["Turn"]):
        return False
    actions = answer["Actions"]
    chosen = actions[answer["ChosenIdx"]]
    source = chosen.get("SourceCardId")
    # RewindRules.WouldBegin 只允许打牌和英雄技能发起。结算中可插入选择，重试后来源也可能变形。
    for k in range(j - 1, -1, -1):
        start = steps[k]
        action = start["Actions"][start["ChosenIdx"]]
        if action["ActionType"] != 4:
            if (action["ActionType"] not in (0, 3) or start["Seat"] != seat or start["Turn"] != turn
                    or not source or source != action.get("SourceCardId")
                    or source != histories[seat - 1][positions[k]].get("SourceCardId")):
                return False
            break
    else:
        return False
    options = [(k, t["CardId"]) for k, t in enumerate(answer["State"].get("Tokens", ()), 1) if t["Zone"] == 8]
    own, other = histories[seat - 1][i - 1], histories[2 - seat][i - 1]
    return (len(actions) == 2 and chosen.get("TargetCardId") == "TIME_000tb"
            and {a.get("TargetCardId") for a in actions} == {"TIME_000ta", "TIME_000tb"}
            and all(a["ActionType"] == 4 and a.get("HasTarget") and a.get("SourceCardId") == source for a in actions)
            and [(a.get("TargetTokenIdx"), a["TargetCardId"]) for a in actions] == options
            and (own.get("SourceCardId"), own.get("TargetCardId"), own.get("TargetSide")) == (source, "TIME_000tb", 5)
            and (other.get("SourceCardId"), other.get("TargetCardId"), other.get("TargetSide")) == ("", "", 0))


def check_cursors(game):
    steps = game["Steps"]
    where = f"seed {game['Seed']}, primary {game['Seat']}"
    if any(type(cursor) is not int or cursor != 0 for cursor in (row.get("EventCursor", 0) for row in game["Turn0Samples"])):
        raise ValueError(f"Opening has an event prefix at {where}")
    histories = (game["EventsSeat1"], game["EventsSeat2"])
    if len(histories[0]) != len(histories[1]):
        raise ValueError(f"Different history lengths at {where}")
    positions, drops = [], []
    previous = 0
    for i, (a, b) in enumerate(zip(*histories, strict=True)):
        turn, kind = a["Turn"], a["EventType"]
        if (type(turn) is not int or type(kind) is not int or turn != b["Turn"] or kind != b["EventType"]
                or (a["IsOwn"], b["IsOwn"]) not in ((True, False), (False, True))
                or not 0 <= turn <= game["Turns"] + 1 or not 1 <= kind <= 13):
            raise ValueError(f"Inconsistent seat histories or order at {where}, event {i}")
        if turn < previous:
            drops.append((i, len(positions) - 1))
        previous = turn
        # 12 为开局自动触发，13 为爆牌。两者占原始游标位置，但没有对应的外部决策。
        if kind == 12 and (turn != 0 or positions):
            raise ValueError(f"Late opening trigger at {where}, event {i}")
        if kind <= 11:
            positions.append(i)
    if previous > game["Turns"]:
        raise ValueError(f"Invalid final history order at {where}")
    if len(positions) != len(steps):
        raise ValueError(f"Expected one action event per step at {where}")
    ends = []
    for j, (step, i) in enumerate(zip(steps, positions, strict=True)):
        seat, turn = step["Seat"], step["Turn"]
        if type(step["ChosenIdx"]) is not int or not 0 <= step["ChosenIdx"] < len(step["Actions"]):
            raise ValueError(f"Invalid chosen action at {where}, step {j}")
        kind = step["Actions"][step["ChosenIdx"]]["ActionType"] + 1
        event = histories[0][i]
        if (type(step["EventCursor"]) is not int or step["EventCursor"] != i or seat != (1 if event["IsOwn"] else 2)
                or turn != event["Turn"] or turn != step["State"]["Turn"] or kind != event["EventType"]):
            raise ValueError(f"Misaligned decision at {where}, step {j}, expected cursor {i}")
        if kind == 6 and j + 1 < len(steps):
            # 结束回合的观测包含切换时的爆牌，游标停在下一个决策之前。终局不再写入 EOT。
            ends.append((seat, steps[j + 1]["Turn"], positions[j + 1]))
    if drops:
        opening = game["Turn0Samples"]
        if len(opening) != 2 or {row["Seat"] for row in opening} != {1, 2}:
            raise ValueError(f"Missing both openings for rewind at {where}")
        for i, j in drops:
            if not _rewind(game, histories, positions, i, j):
                raise ValueError(f"Invalid history order without matching rewind at {where}, event {i}")
    if len(ends) != len(game["EotSamples"]):
        raise ValueError(f"Wrong number of EOT samples at {where}")
    for j, (row, expected) in enumerate(zip(game["EotSamples"], ends, strict=True)):
        if (type(row["EventCursor"]) is not int or (row["Seat"], row["Turn"], row["EventCursor"]) != expected
                or row["State"]["Turn"] != row["Turn"]):
            raise ValueError(f"Misaligned EOT or future prefix at {where}, sample {j}, expected {expected}")
    return len(drops)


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
