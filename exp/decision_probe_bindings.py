"""离线检查盗宝邪魔与地图的绑定实体号。排表和手牌真值只用于事后核对。"""

import argparse
from collections import Counter, defaultdict
from itertools import islice
import json
import math
from pathlib import Path
from types import SimpleNamespace

from check_matchups import offline_rollout_shards, read_shard
from deck_pool import read_plan


PAIR = "BE_EVENT_103e"
EFFECTS = (PAIR, "TLC_435e", "TLC_442e", "TLC_900e")


def binding(token):
    # 旧词表把此卡和其他缺词卡都编码为 0，必须在原始记录里精确查找。
    return token["CardId"] in EFFECTS and token["Zone"] in (6, 7)


def hand_slots(step):
    return sorted(t["Slot"] + 1 for t in step["State"]["Tokens"] if t["Zone"] == 3)


def visible_pair(pair, slots, two=True):
    if len(pair) != 2 or not all(math.isfinite(x) and 0 <= x <= math.log1p(max(slots, default=0)) + 1e-6
                                 for x in pair):
        return False
    a, b = (round(math.expm1(x)) for x in pair)
    valid = (a < b or a == b == 0) if two else b == 0
    return valid and all(x == 0 or i in slots and abs(math.log1p(i) - x) < 1e-6 for x, i in zip(pair, (a, b)))


def inspect_game(game, decks, counts):
    seats = {game["Seat"]: decks[game["Primary"]], 3 - game["Seat"]: decks[game["Opponent"]]}
    seen, selected = set(), defaultdict(list)
    marked = set()
    for key in ("Steps", "EotSamples", "Turn0Samples"):
        for step in game.get(key, ()):
            counts[key] += 1
            sides = set()
            for token in step["State"]["Tokens"]:
                if not binding(token):
                    continue
                own = token["Zone"] == 6
                side = "own" if own else "opponent"
                marked.add(side)
                counts[f"{side}_{key}"] += 1
                counts[f"{side}_tokens"] += 1
                counts[f"{side}_{token['CardId']}"] += 1
                pair = token["Attrs"][8:10]
                two = token["CardId"] == PAIR
                if own and not visible_pair(pair, hand_slots(step), two):
                    counts["invalid_slots"] += 1
                if key != "Steps":
                    continue
                sides.add(side)
                if own or not two or not any(pair):
                    continue
                seat = step["Seat"]
                ids = tuple(round(math.expm1(x)) for x in pair)
                if (seat, ids) in seen:
                    continue
                seen.add((seat, ids))
                counts["first_pairs"] += 1
                if step.get("OppHandIds") is None:
                    counts["unlabeled_pairs"] += 1
                    continue
                # ImportedDeck 按牌码展开，Game 在双方英雄和技能之后、洗牌前逐张建实体。
                start = 8 + (seats[1].main.total() if seat == 1 else 0)
                deck = list(seats[3 - seat].main.elements())
                candidates = Counter(deck[i - start] for i in ids if start <= i < start + len(deck))
                counts["in_range"] += candidates.total()
                counts["in_hand"] += (candidates & Counter(step["OppHandIds"])).total()
            if sides and len(step["Actions"]) > 1:
                for side in sorted(sides):
                    selected[side].append(step)
    for side in sorted(marked):
        counts[f"{side}_games"] += 1
    return selected


def perturb(step, mode):
    tokens, indices = [], {}
    slots = hand_slots(step)
    for i, token in enumerate(step["State"]["Tokens"], 1):
        if binding(token) and token["Zone"] == 7 and mode == "drop":
            continue
        if binding(token) and token["Zone"] == (6 if mode == "example_slots" else 7):
            attrs = token["Attrs"].copy()
            if mode == "example_slots":
                # 旧日志缺失手牌实体到槽位的对应关系。只做可见示例，不能作为还原后的训练输入。
                first, second = map(math.log1p, (slots + [0, 0])[:2])
                attrs[8:10] = sorted([first, second]) if token["CardId"] == PAIR else [first, 0.]
            elif mode == "swap":
                if token["CardId"] == PAIR:
                    attrs[8:10] = attrs[8:10][::-1]
            else:
                attrs[8:10] = [0., 0.]
            token = dict(token, Attrs=attrs)
        if mode == "drop" and token["Zone"] == 7:
            token = dict(token, Slot=token["Slot"] - (i - 1 - len(tokens)))
        tokens.append(token)
        indices[i] = len(tokens)
    actions = [a.copy() for a in step["Actions"]]
    for action in actions:
        for key in ("SourceTokenIdx", "TargetTokenIdx"):
            if action[key] > 0:
                action[key] = indices[action[key]]
    return dict(step, State=dict(step["State"], Tokens=tokens), Actions=actions)


def compare(game, steps, side, model, vocab, decks):
    import torch
    import train_autostone as auto

    args = SimpleNamespace(decks=decks, turn0_weight=1.5, in_turn_vf_weight=.25)

    modes = ("swap", "zero", "drop") if side == "opponent" else ("example_slots",)
    rows = steps + [perturb(s, mode) for mode in modes for s in steps]
    with torch.inference_mode():
        sample = dict(game, Steps=rows, Turn0Samples=[], EotSamples=[])
        inputs, _ = auto.trajectory_batch([sample], vocab, "cpu", args, config=model.config)
        assert not (auto.PRIVATE_FIELDS.keys() & inputs[0].keys())
        out = model.forward_game_trajectory(*inputs)
        p, *others = out["policy_logits"].softmax(-1).split(len(steps))
        v, *values = out["value_logit"].sigmoid().split(len(steps))
        return {mode: dict(policy_tv=((p - q).abs().sum(1) / 2).tolist(), value_abs=(v - w).abs().tolist(),
                           top1=p.argmax(1).ne(q.argmax(1)).tolist())
                for mode, q, w in zip(modes, others, values, strict=True)}


def audit(directories, games_per_shard, specs):
    decks, counts, changes = {}, Counter(), defaultdict(list)
    plans = {root: read_plan(root / "plan.json", decks) for root in directories}
    models = {}
    if specs:
        from decision_probe import load_models
        models = load_models(specs, decks)
    for root, plan in plans.items():
        for shard in offline_rollout_shards(root):
            if not shard.name.startswith("rollout-"):
                continue
            for line in islice(read_shard(shard), games_per_shard):
                game = json.loads(line)
                if game.get("Error") or plan[game["Seed"]] != (game["Primary"], game["Opponent"]):
                    raise ValueError(f"Invalid rollout at seed {game['Seed']}")
                counts["games"] += 1
                for side, steps in inspect_game(game, decks, counts).items():
                    counts[f"{side}_multi"] += len(steps)
                    for name, model in models.items():
                        for mode, metrics in compare(game, steps, side, *model).items():
                            for key, values in metrics.items():
                                changes[f"{name}/{mode}/{key}"].extend(values)
    if not counts["games"]:
        raise ValueError("No rollouts")
    return dict(counts=counts, changes={
        key: dict(changed=sum(v != 0 for v in values), mean=sum(values) / len(values), maximum=max(values))
        for key, values in changes.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline-dirs", type=Path, nargs="+", required=True)
    parser.add_argument("--games-per-shard", type=int, help="按文件顺序取每片前 N 局，默认全片")
    parser.add_argument("--model", action="append", help="NAME=CHECKPOINT，另做同形状 CPU FP32 敏感度核对")
    parser.add_argument("--require-visible", action="store_true", help="对手仍含绑定或己方槽位格式错误就报错")
    args = parser.parse_args()
    result = audit(args.offline_dirs, args.games_per_shard, args.model)
    print(json.dumps(result))
    if args.require_visible and any(result["counts"][k] for k in ("invalid_slots", "opponent_tokens")):
        raise SystemExit("Invalid hand binding visibility")
