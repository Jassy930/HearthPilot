"""核对轨迹中 Dense128[84:89] 与实时顾问按当前手牌数新建记录的差异。"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from check_matchups import read_shard


def hand_features(turn, first_seen):
    """对应 MetaLab.ComputeTemporalBase。0 表示首次非换牌决策就在任一方手中。"""
    ages = [max(0, turn - first) for first in first_seen]
    return [sum(a >= 4 for a in ages) / 10, sum(a >= 8 for a in ages) / 10, first_seen.count(0) / 4,
            min(20, max(ages, default=0)) / 20, min(20, sum(ages) / max(1, len(ages))) / 20]


def without_hand_age(batch):
    """只屏蔽存在跨隐藏区域身份依赖的五项。公开手牌数仍在第 17 列。"""
    dense = batch["dense"].clone()
    dense[:, 84:89] = 0
    return dict(batch, dense=dense)


def check_models(game, models, stats):
    import torch
    from decision_probe import public_batch, select

    steps = [step for _, step, *_ in select(game, Counter())]
    if not steps:
        return
    with torch.inference_mode():
        for name, (model, vocab, decks) in models.items():
            batch = public_batch(game, steps, model.config, vocab, decks)
            strict = without_hand_age(batch)
            altered = batch["dense"].clone()
            altered[:, 84:89] = 1 - altered[:, 84:89]
            repeated = without_hand_age(dict(batch, dense=altered))
            torch.testing.assert_close(strict, repeated, atol=0, rtol=0)
            before, after = model(batch), model(strict)
            torch.testing.assert_close(after, model(repeated), atol=0, rtol=0)
            diff = before["policy_logits"].argmax(-1) != after["policy_logits"].argmax(-1)
            value = (before["value_logit"].sigmoid() - after["value_logit"].sigmoid()).abs()
            row = stats[name]
            row["rows"] += len(steps)
            row["top_changed"] += int(diff.sum())
            row["max_value_change"] = max(row["max_value_change"], float(value.max()))


def audit_games(games, models=None):
    counts, examples = Counter(), {}
    changed = [0] * 5
    stats = defaultdict(Counter)
    for game in games:
        counts["games"] += 1
        if models:
            check_models(game, models, stats)
        previous = {}
        for i, step in enumerate(game["Steps"]):
            seat, turn = step["Seat"], step["Turn"]
            dense = step["State"]["Dense128"]
            n = int(dense[17])
            if n != dense[17] or n < 0 or len(dense) != 128:
                raise ValueError("Invalid V3 hand count or dense width")
            stored = dense[84:89]
            reset = hand_features(turn, [0] * n)
            diff = [abs(x - y) > 1e-6 for x, y in zip(stored, reset)]
            changed = [x + y for x, y in zip(changed, diff)]
            counts["steps"] += 1
            counts["changed"] += any(diff)
            prev = previous.get(seat)
            if not prev or prev["turn"] != turn:
                counts["turns"] += 1
                counts["changed_turns"] += any(diff)
            cursor = step["EventCursor"]
            start = prev["cursor"] if prev else 0
            events = game[f"EventsSeat{seat}"]
            if not start <= cursor <= len(events):
                raise ValueError("Invalid event cursor")
            row = dict(index=i, turn=turn, n=n, stored=stored, cursor=cursor)
            evidence = dict(seed=game["Seed"], primary_seat=game["Seat"], seat=seat, previous=prev, current=row)
            if any(diff) and "reset" not in examples:
                examples["reset"] = dict(evidence, reset=reset)
            if prev:
                flags = dict(same_size_and_turn=turn == prev["turn"] and n == prev["n"] and stored != prev["stored"],
                             more_opening_cards=stored[2] > prev["stored"][2], gain_two=n >= prev["n"] + 2,
                             trade=any(not e["IsOwn"] and e["EventType"] == 8 for e in events[start:cursor]))
                for key, hit in flags.items():
                    counts[key] += hit
                    if hit:
                        examples.setdefault(key, evidence)
            previous[seat] = row
    if not counts["steps"]:
        raise ValueError("No decision steps")
    return dict(counts=counts, changed_by_field=changed, examples=examples, masked=stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rollouts", type=Path, nargs="+", help="已核对的原生对局 JSONL 或逐局 zstd 分片")
    parser.add_argument("--model", action="append", help="NAME=CHECKPOINT，附加专项决策的屏蔽对照")
    args = parser.parse_args()
    models = {}
    if args.model:
        from decision_probe import load_models
        from deck_pool import read_plan
        decks = {}
        for directory in {p.parent for p in args.rollouts}:
            read_plan(directory / "plan.json", decks)
        models = load_models(args.model, decks)
    records = (json.loads(line) for path in args.rollouts for line in read_shard(path))
    print(json.dumps(audit_games(records, models), indent=2, allow_nan=False))
