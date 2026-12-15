"""复核双边轨迹的可见输入，并测算共享采样牌池先验的影响。"""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch

from decision_probe import load_models, public_batch, read_selected, select
from deck_pool import read_holdout, read_plan
from opponent_posterior import HEROES
import train_autostone as auto


def peak_prior(decks):
    """对应 DeckInference.PosteriorCore。候选均匀，分母 30 在归一化时消去。"""
    by_class = defaultdict(list)
    for deck in decks:
        by_class[deck.hero_class].append(deck.main)

    @lru_cache(maxsize=2048)
    def peak(hero, plays):
        logs = [sum(math.log(.1 + .9 * max(0, main[card] - i)) for card, n in plays for i in range(n))
                for main in by_class[hero]]
        if not logs:
            return 0.
        best = max(logs)
        return 1 / sum(math.exp(x - best) for x in logs)

    return peak


def check_private(game, step, model, vocab, decks):
    seat = step["Seat"]
    events = f"EventsSeat{seat}"
    prefix = game[events][:step["EventCursor"]]
    altered = dict(game, Winner=-1, Seed=-1, Turns=-1)
    altered["Opponent" if seat == game["Seat"] else "Primary"] = "unused"
    altered[events] = prefix + [dict(EventType=7, IsOwn=True)] * 11
    altered[f"EventsSeat{3-seat}"] = []
    alternate = dict(step, SearchVisits=[], SearchQ=[], RootValueLogit=1, OppHandIds=["x"],
                     OppDeckCounts=[], ChosenIdx=-1, OldLogProb=5, OldValueProb=1, SoftProbs=None)
    x = public_batch(game, [step], model.config, vocab, decks)
    y = public_batch(altered, [alternate], model.config, vocab, decks)
    torch.testing.assert_close(x, y, atol=0, rtol=0)
    torch.testing.assert_close(model(x), model(y), atol=0, rtol=0)


def compare(game, steps, replacements, model, vocab, decks):
    batch = public_batch(game, steps + game["Turn0Samples"], model.config, vocab, decks)
    args = SimpleNamespace(in_turn_vf_weight=.25, turn0_weight=1.5, decks=decks)
    reference, _ = auto.trajectory_batch([dict(game, Steps=steps, EotSamples=[])], vocab, "cpu", args,
                                         config=model.config)
    torch.testing.assert_close(batch, reference[0], atol=0, rtol=0)
    if auto.PRIVATE_FIELDS.keys() & batch.keys():
        raise AssertionError("Private features in public batch")
    n = len(steps)
    if not n:
        return torch.empty(0, 3)
    changed = batch["dense"].clone()
    changed[:n, 95] = torch.tensor(replacements)
    before, after = model(batch), model(dict(batch, dense=changed))
    p, q = [out["policy_logits"][:n].softmax(-1) for out in (before, after)]
    v, w = [out["value_logit"][:n].sigmoid() for out in (before, after)]
    return torch.stack(((p.argmax(-1) != q.argmax(-1)).float(), (p - q).abs().sum(-1) / 2, (v - w).abs()), dim=1)


@torch.inference_mode()
def audit(args):
    held = read_holdout(args.holdout_seeds)
    decks, pairs = {}, {}
    for directory in args.offline_dirs:
        pool = {}
        plan = read_plan(directory / "plan.json", pool)
        if (decks and decks != pool) or pairs.keys() & plan.keys():
            raise ValueError("Expected identical deck pools and disjoint plans")
        if not decks:
            decks = pool
            selected = sorted(plan)[:args.seeds]
        pairs.update(plan)
    train = {label for s, pair in pairs.items() if s % 10 and s not in held for label in pair}
    if held - pairs.keys() or not train or len(selected) != args.seeds:
        raise ValueError("Incomplete split")
    full_peak = peak_prior(decks.values())
    train_peak = peak_prior(deck for label, deck in decks.items() if label in train)
    models = load_models(args.model, decks)
    counts = Counter(full_pool=len(decks), train_pool=len(train), unresolved_targets=0)
    errors, changes = [], []
    values = defaultdict(list)
    for game in read_selected(args.offline_dirs[0], pairs, selected, partial=True):
        heroes = {s["Seat"]: HEROES[round(s["State"]["Dense128"][127] * 14)] for s in game["Turn0Samples"]}
        if set(heroes) != {1, 2} or len(game["Turn0Samples"]) != 2:
            raise ValueError("Expected both opening classes")
        counts["games"] += 1
        counts["openings"] += 2
        replacements = []
        for step in game["Steps"]:
            state = step["State"]
            dense = state["Dense128"]
            plays = tuple((c["Id"], c["Count"]) for c in state["OppPlayed"])
            hero = heroes[step["Seat"]]
            errors.append(abs(full_peak(hero, plays) - dense[95]))
            replacements.append(train_peak(hero, plays))
            changes.append(abs(replacements[-1] - dense[95]))
            counts["age_nonzero"] += int(any(dense[84:89]))
            counts["prior_nonzero"] += int(dense[95] != 0)
            counts["unresolved_targets"] += sum(1 for a in step["Actions"]
                                                if a.get("TargetCardId") and a["TargetTokenIdx"] <= 0)
        indices = [i for i, *_ in select(game, Counter())]
        steps = [game["Steps"][i] for i in indices]
        counts["selected"] += len(steps)
        for name, model in models.items():
            values[name].append(compare(game, steps, [replacements[i] for i in indices], *model))
            if counts["games"] <= 8:
                endpoints = [steps[0], steps[-1]] if len(steps) > 1 else steps
                for step in endpoints:
                    check_private(game, step, *model)
                    counts["mutated_model_rows"] += 1
    if not counts["selected"]:
        raise ValueError("No selected decisions")
    if max(errors) > 1e-6:
        raise ValueError("Stored Dense128[95] does not match the supplied sampling pool")
    report = {}
    for name, batches in values.items():
        rows = torch.cat(batches)
        report[name] = dict(top_changed=int(rows[:, 0].sum()), mean_tv=float(rows[:, 1].mean()),
                            mean_value_change=float(rows[:, 2].mean()), max_value_change=float(rows[:, 2].max()))
    return dict(counts=counts, steps=len(errors), max_reconstruction_error=max(errors),
                changed_steps=sum(x > 1e-6 for x in changes), mean_change=sum(changes) / len(changes), models=report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline-dirs", type=Path, nargs="+", required=True, help="共享公开牌池的各批排表")
    parser.add_argument("--holdout-seeds", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=32, help="在首目录抽查前 N 个种子，含训练局")
    parser.add_argument("--model", action="append", required=True, help="NAME=CHECKPOINT，可重复")
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("Expected positive --seeds")
    print(json.dumps(audit(args), ensure_ascii=False, allow_nan=False, indent=2))
