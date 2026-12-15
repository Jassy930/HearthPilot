"""离线定位 Watfin 的答案标记。私有真值单列，模型敏感度只测原始选择。"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from decision_probe import load_models, read_selected
from deck_pool import read_plan
import train_autostone as auto


SOURCE = "JAIL_EVENT_100"
ANSWER = "JAIL_EVENT_100t"


def inspect_game(game):
    counts, offers = Counter(), []
    for key in ("Steps", "EotSamples", "Turn0Samples"):
        for step in game[key]:
            state, actions = step["State"], step.get("Actions", ())
            watfin = any(a["ActionType"] == 4 and a["SourceCardId"] == SOURCE for a in actions)
            if watfin:
                counts["choices"] += 1
            marked = False
            for pos, token in enumerate(state["Tokens"], 1):
                zone, card = token["Zone"], token["CardId"]
                children, roles = token.get("CompIds", ()), token.get("CompRoles", ())
                if ANSWER in children:
                    counts[f"{key}/component/{zone}"] += 1
                if watfin and zone == 8:
                    # 只替换卡号也可能残留指回自身的部件或孤立的部件标志。
                    if any(role == 1 and child == card for child, role in zip(children, roles, strict=True)):
                        counts["self_part"] += 1
                    if token["Attrs"][20] and not {1, 2}.intersection(roles):
                        counts["orphan_flag"] += 1
                if card != ANSWER:
                    continue
                marked = True
                counts[f"{key}/token/{zone}"] += 1
                if watfin and zone == 8:
                    indices = [i for i, a in enumerate(actions) if a["TargetTokenIdx"] == pos]
                    if len(indices) != 1:
                        raise ValueError("Expected one Watfin action pointing to the marked offer")
                    offers.append((step, indices[0]))
                    counts["marked_choices"] += 1
                    counts["selected"] += int(step["ChosenIdx"] == indices[0])
                    counts["unique_flag"] += int(token["Attrs"][20] == 1 and sum(
                        t["Attrs"][20] for t in state["Tokens"] if t["Zone"] == 8) == 1)
            if marked:
                counts[f"{key}/marked_states"] += 1
                counts["multi"] += int(len(actions) > 1)
            for field in ("OwnDeck", "OppPlayed"):
                if any(item["Id"] == ANSWER for item in state[field]):
                    counts[f"{key}/{field}"] += 1
            for action in actions:
                for field in ("SourceCardId", "TargetCardId"):
                    if action[field] == ANSWER:
                        counts[f"action/{field}/{action['ActionType']}"] += 1
            if ANSWER in (step.get("OppHandIds") or ()):
                counts["label/hand"] += 1
            if any(item["Id"] == ANSWER for item in step.get("OppDeckCounts") or ()):
                counts["label/deck"] += 1
    for seat in (1, 2):
        for event in game[f"EventsSeat{seat}"]:
            for field in ("SourceCardId", "TargetCardId"):
                if event[field] == ANSWER:
                    side = "own" if event["IsOwn"] else "enemy"
                    counts[f"event/{field}/{event['EventType']}/{side}"] += 1
    counts["exposed"] = int(any(n and k.startswith(("Steps/", "EotSamples/", "Turn0Samples/", "action/", "event/",
                                                   "self_part", "orphan_flag")) for k, n in counts.items()))
    return counts, offers


def project_offer(step, index):
    """只对旧批单部件选项做同形状扰动。保留费用和身材，不改轨迹及搜索目标。"""
    tokens = step["State"]["Tokens"].copy()
    actions = step["Actions"].copy()
    pos = actions[index]["TargetTokenIdx"] - 1
    if not 0 <= pos < len(tokens):
        raise ValueError("Missing Watfin target token")
    token = tokens[pos]
    if (token["Zone"] != 8 or token["CardId"] != ANSWER or token.get("CompRoles") != [1]
            or len(token["CompIds"]) != 1):
        raise ValueError("Expected a single original card on the marked Watfin offer")
    card = token["CompIds"][0]
    attrs = token["Attrs"].copy()
    attrs[20] = 0.
    tokens[pos] = dict(token, CardId=card, CompIds=[], CompRoles=[], Attrs=attrs)
    actions[index] = dict(actions[index], TargetCardId=card)
    return dict(step, State=dict(step["State"], Tokens=tokens), Actions=actions)


@torch.inference_mode()
def compare(game, offers, model, vocab, decks):
    args = SimpleNamespace(decks=decks, turn0_weight=1.5, in_turn_vf_weight=.25)
    steps = [s for s, _ in offers] + [project_offer(s, i) for s, i in offers]
    inputs, _ = auto.trajectory_batch([dict(game, Steps=steps, Turn0Samples=[], EotSamples=[])],
                                      vocab, "cpu", args, config=model.config)
    if auto.PRIVATE_FIELDS.keys() & inputs[0].keys():
        raise ValueError("Private labels in policy inputs")
    output = model.forward_game_trajectory(*inputs)
    p, q = output["policy_logits"].softmax(-1).chunk(2)
    v, w = output["value_logit"].sigmoid().chunk(2)
    rows, indices = torch.arange(len(offers)), [i for _, i in offers]
    return dict(tv=(p - q).abs().sum(1) / 2, value_abs=(v - w).abs(), top_changed=p.argmax(1) != q.argmax(1),
                before=p[rows, indices], after=q[rows, indices])


def audit(directories, specs, seeds=None):
    decks, plans, seen = {}, {}, set()
    for path in directories:
        plan = read_plan(path / "plan.json", decks)
        if seen.intersection(plan):
            raise ValueError("Overlapping seed ranges")
        seen.update(plan)
        plans[path] = plan
    models = load_models(specs, decks)
    counts = {"train": Counter(), "validation": Counter()}
    changes = defaultdict(list)
    for path, plan in plans.items():
        selected = set(sorted(plan)[:seeds])
        for game in read_selected(path, plan, selected, partial=seeds is not None):
            split = "train" if game["Seed"] % 10 else "validation"
            stats = counts[split]
            stats["games"] += 1
            found, offers = inspect_game(game)
            stats.update(found)
            stats.update(f"games/{k}" for k, n in found.items() if n and k != "exposed")
            if offers and split == "validation":
                for name, model in models.items():
                    for key, values in compare(game, offers, *model).items():
                        changes[f"{name}/{key}"].extend(values.tolist())
    return dict(counts=counts, validation_changes={
        k: dict(n=len(v), total=sum(v), mean=sum(v) / len(v), maximum=max(v)) for k, v in changes.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline-dirs", type=Path, nargs="+", required=True, help="已校验的双边完整排表")
    parser.add_argument("--seeds", type=int, help="每份排表取前 N 个种子的双边对局，默认全量")
    parser.add_argument("--model", action="append", default=[], help="NAME=CHECKPOINT，验证集同批 FP32 扰动")
    parser.add_argument("--require-visible", action="store_true", help="公开字段残留答案标记时失败")
    args = parser.parse_args()
    if args.seeds is not None and args.seeds < 1:
        parser.error("Expected positive --seeds")
    result = audit(args.offline_dirs, args.model, args.seeds)
    print(json.dumps(result, allow_nan=False))
    if args.require_visible and any(c["exposed"] for c in result["counts"].values()):
        raise SystemExit("Watfin answer exposed")
