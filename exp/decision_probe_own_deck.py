"""用下一条对手决策的事后标签检查本方回合末已知牌数量。无需模型、排表或训练环境。"""

import argparse
from collections import Counter
from contextlib import ExitStack
import csv
import json
from pathlib import Path

from check_matchups import read_shard
from decision_probe_causality import check_cursors


def amounts(items):
    result = Counter()
    for item in items:
        result[item["Id"]] += item["Count"]
    return result


def paired_decks(game):
    # 先对齐完整行动序列，不能跳过同游标的下一步去找更晚的对手标签。
    check_cursors(game)
    steps = game["Steps"]
    positions = {step["EventCursor"]: j for j, step in enumerate(steps)}
    for i, row in enumerate(game["EotSamples"]):
        j = positions[row["EventCursor"]]
        nxt = steps[j]
        if nxt["Seat"] == row["Seat"] or nxt.get("OppDeckCounts") is None:
            continue
        known = amounts(row["State"]["OwnDeck"])
        truth = amounts(nxt["OppDeckCounts"])
        extra = known - truth
        # Watfin 在公开列表中使用原牌号，标签保留伪装号，无法只凭计数还原原卡。
        alias = max(0, truth["JAIL_EVENT_100t"] - known["JAIL_EVENT_100t"])
        yield i, j, known, truth, extra, alias


def audit(paths, details=None, replay=None):
    counts = Counter(deck_excess=0, deck_alias=0, min_extra_copies=0)
    seeds, cards = Counter(), Counter()
    seen = set()
    if details is not None:
        writer = csv.writer(details)
        writer.writerow(("seed", "primary", "group", "seat", "turn", "cursor", "eot", "step", "card",
                         "known", "actual", "extra", "watfin_slots"))
    for path in paths:
        for line in read_shard(path):
            game = json.loads(line)
            key = game["Seed"], game["Seat"], game.get("GroupId", 0)
            if game.get("Error") or key in seen:
                raise ValueError(f"Failed or duplicate game {key}")
            seen.add(key)
            counts["games"] += 1
            counts["eot"] += len(game["EotSamples"])
            selected = False
            for i, j, known, truth, extra, alias in paired_decks(game):
                counts["paired_eot"] += 1
                counts["partial"] += int(known.total() < truth.total())
                counts["oversized"] += int(known.total() > truth.total())
                if not extra:
                    continue
                if replay is not None and not selected:
                    replay.write(line.rstrip("\r\n") + "\n")
                    selected = True
                row = game["EotSamples"][i]
                if alias >= extra.total():
                    counts["deck_alias"] += 1
                else:
                    counts["deck_excess"] += 1
                    counts["min_extra_copies"] += extra.total() - alias
                    seeds[game["Seed"]] += 1
                    if not alias:
                        cards.update(extra)
                if details is not None:
                    for card, delta in sorted(extra.items()):
                        writer.writerow((*key, row["Seat"], row["Turn"], row["EventCursor"], i, j, card,
                                         known[card], truth[card], delta, alias))
    if not counts["paired_eot"]:
        raise ValueError("No same-cursor opposite-seat OppDeckCounts labels")
    return dict(counts=counts, excess_eot_by_seed=seeds, extra_copies_by_card_without_alias=cards)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rollout", type=Path, nargs="+", help="一份或多份原始 .jsonl 或逐局 .jsonl.zst")
    parser.add_argument("--details", type=Path, help="新建逐卡差异 CSV，索引从零起，含可能的伪装号差异")
    parser.add_argument("--replay", type=Path, help="新建含差异的原局 JSONL，保留事后标签，仅供离线复放")
    args = parser.parse_args()
    with ExitStack() as stack:
        details, replay = [stack.enter_context(p.open("x", encoding="utf-8", newline="")) if p else None
                           for p in (args.details, args.replay)]
        report = audit(args.rollout, details, replay)
    print(json.dumps(report, sort_keys=True))
