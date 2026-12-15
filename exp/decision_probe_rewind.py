"""筛查重来后连续应答重复写入的公开爆牌。轨迹没有实体序号，命中需要查权威日志。"""

import argparse
from collections import Counter
import json
from pathlib import Path

from decision_probe_causality import check_cursors


def inspect_game(game, counts, candidates):
    check_cursors(game)
    left, right = game["EventsSeat1"], game["EventsSeat2"]
    steps = game["Steps"]
    counts["games"] += 1
    counts["steps"] += len(steps)
    burns, raw = {}, Counter()
    step = -1
    for a, b in zip(left, right, strict=True):
        if a["EventType"] <= 11:
            step += 1
        if a["EventType"] != 13:
            continue
        if a["SourceCardId"] != b["SourceCardId"]:
            raise ValueError(f"Burn identity differs between seats in seed {game['Seed']}")
        card = (a["Turn"], 1 if a["IsOwn"] else 2, a["SourceCardId"])
        raw[card] += 1
        burns.setdefault(step, []).append((*card, a["TargetCardId"], b["TargetCardId"]))
    total = raw.total()
    counts["burns"] += total
    counts["same_name_extra"] += total - len(raw)
    counts["same_name_games"] += total > len(raw)

    retry = None
    for i, row in enumerate(steps):
        action = row["Actions"][row["ChosenIdx"]]
        if action["ActionType"] != 4:
            retry = None
            continue
        counts["choices"] += 1
        offer = len(row["Actions"]) == 2 and {a["TargetCardId"] for a in row["Actions"]} == {"TIME_000ta", "TIME_000tb"}
        if offer:
            counts["offers"] += 1
            retry = i if action["TargetCardId"] == "TIME_000tb" else None
            if retry is not None:
                counts["retries"] += 1
                counts["retries_with_burn"] += i in burns
            continue
        if retry is None or steps[retry]["Turn"] != row["Turn"]:
            continue
        counts["following_choices"] += 1
        if i == retry + 1:
            counts["retries_with_choice"] += 1
        before, after = burns.get(i - 1, []), burns.get(i, [])
        counts["following_choices_with_burn"] += bool(after)
        # 同一回合可合法爆两张同名牌。单列归属、卡号和两座可见来源均相同的整段前缀。
        if {a[:3] for a in before}.intersection(a[:3] for a in after):
            prefix = before == after[:len(before)]
            counts["matching_prefixes"] += prefix
            candidates.append(dict(seed=game["Seed"], primary=game["Seat"], turn=row["Turn"],
                                   retry_cursor=steps[retry]["EventCursor"], answer_cursor=row["EventCursor"],
                                   before=before, after=after, prefix=prefix))


def audit(directories):
    from decision_probe import read_selected
    from deck_pool import read_plan

    counts, candidates = Counter(matching_prefixes=0), []
    for directory in directories:
        plan = read_plan(directory / "plan.json", {})
        for game in read_selected(directory, plan, plan):
            inspect_game(game, counts, candidates)
    return dict(counts=counts, candidates=candidates)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline-dirs", type=Path, nargs="+", required=True, help="完整双座位排表和轨迹目录")
    print(json.dumps(audit(parser.parse_args().offline_dirs), ensure_ascii=False))
