"""同一批回合末，按牌表与配对曝光比较 board-clear 单项和基线的价值及清场预测。"""

import argparse
from collections import defaultdict
from dataclasses import replace
import json
import math
from pathlib import Path

import numpy as np
import torch

from decision_probe_causality import check_cursors
from deck_pool import read_holdout, read_plans, similar_groups
from distill_aux import board_clear_labels, logits
from distill_data import prepare_data
from distill_probe import value_metrics
from eval_opponent import deck_exposure, paired_gain, training_seeds
from holdout_audit import validation_pairs
from multideck import load_decks
import train_autostone as auto


def strata(pairs, decks, held):
    train = training_seeds(pairs, held)
    val = pairs.keys() - held - train
    kinds = validation_pairs(pairs, train, val, {k: v.key() for k, v in decks.items()}, similar_groups(decks))
    levels = deck_exposure(decks, pairs, train)[0]
    groups = {s: (name, name) for s, name in kinds.items()}
    for s in held:
        a, b = (levels[k].removeprefix("held_") for k in pairs[s])
        groups[s] = (f"own_{a}/opp_{b}", f"own_{b}/opp_{a}")
    return groups


def summarize(rows):
    seeds, y, risk, outcome, old, new = np.asarray(rows).T
    unique, cluster = np.unique(seeds, return_inverse=True)
    loss = np.logaddexp(0., new) - np.logaddexp(0., old) - outcome * (new - old)
    report = dict(seeds=len(unique), baseline=value_metrics(outcome, old), candidate=value_metrics(outcome, new),
                  value_loss_delta=paired_gain(loss, cluster))
    valid = y >= 0
    report["empty_from_2"] = dict(positives=int(y[valid].sum()), **value_metrics(y[valid], risk[valid]))
    return report


def load_run(folder, device):
    if not (folder / "final.pt").is_file():
        raise ValueError("Expected a completed run")
    path = folder / "resume.pt"
    saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    settings, steps = saved["settings"], saved["history"][-1]["step"]
    del saved
    model, vocab = auto.load_checkpoint(path, device)
    return model.eval(), vocab, settings, steps


@torch.no_grad()
def run(args):
    base, vocab, settings, steps = load_run(args.baseline, args.device)
    model, other, variant, n = load_run(args.candidate, args.device)
    c = model.config
    if (c.aux_task != "board-clear" or c.public_history == "counts" or not c.mask_hand_age
            or c.use_omniscient_critic or auto.eot_mask_settings(c) != (True, 3)
            or base.config != replace(c, aux_task=None, aux_weight=base.config.aux_weight)
            or other != vocab or steps != n or not torch.equal(base.dense_mean, model.dense_mean)
            or not torch.equal(base.dense_std, model.dense_std)
            or variant != dict(settings, aux_task="board-clear", aux_weight=c.aux_weight, privileged_supervision=False)):
        raise ValueError("Expected matched public runs differing only in board-clear supervision")
    train, val, test, source = prepare_data(args, base, keep_stats=True)
    if settings["source"] != source or steps != math.ceil(len(train) / settings["batch_games"]) * settings["epochs"]:
        raise ValueError("Wrong training split or budget")
    decks = {}
    pairs = read_plans([p / "plan.json" for p in args.offline_dirs], decks)
    held = read_holdout(args.holdout_seeds)
    levels = strata(pairs, decks, held)
    args.decks = load_decks(args.offline_dirs, vocab)
    selected = test if args.split == "holdout" else val
    wanted = held if args.split == "holdout" else levels.keys() - held
    remaining = {(s, seat) for s in wanted for seat in (1, 2)}
    rows = defaultdict(list)
    for entries in auto.batches(selected, args.batch_games):
        games = auto.load_indexed_games(entries)
        parts, labels, info = [], [], []
        for game, entry in zip(games, entries, strict=True):
            seed, seat = game["Seed"], game["Seat"]
            if ((seed, seat) not in remaining or entry.seed != seed or game.get("Error") or game["GroupId"] != 0
                    or game["Winner"] not in (0, 1, 2)
                    or pairs[seed] != (game["Primary"], game["Opponent"])):
                raise ValueError("Unexpected evaluation seed, seat or pair")
            remaining.remove((seed, seat))
            check_cursors(game)
            if not game["EotSamples"]:
                continue
            part = auto.encode_trajectory(dict(game, Steps=[], Turn0Samples=[]), vocab, args, config=c)
            parts.append(part)
            labels.extend(board_clear_labels(game, part[1])[:, 0])
            for eot in game["EotSamples"]:
                exposed = levels[seed][int(eot["Seat"] != seat)]
                at_risk = sum(t["Zone"] == 4 for t in eot["State"]["Tokens"]) >= 2
                info.append((seed, exposed, at_risk))
        if not parts:
            continue
        inputs, targets = auto.pack_trajectories(parts, args.device, config=c)
        with auto.autocast(args):
            old = base(inputs[0])["value_logit"]
            output = model(inputs[0], return_rep=True)
            risk = logits(model, output, args)[:, 0]
        scores = torch.stack((risk, targets["outcome"], old, output["value_logit"]), 1).double().cpu().tolist()
        for (seed, group, at_risk), y, values in zip(info, labels, scores, strict=True):
            row = (seed, y, *values)
            rows["all"].append(row)
            rows[group].append(row)
            # 价值比较按当前占位筛选，保留下一回合直接终局的样本。只有辅助头按未来可观测性删失。
            if at_risk:
                rows["at_risk"].append(row)
    if remaining or not rows:
        raise ValueError("Missing evaluation games or end-of-turn samples")
    return dict(split=args.split, seed=settings["seed"], step=steps, games=len(selected),
                metrics={k: summarize(v) for k, v in rows.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--offline-dirs", required=True, type=Path, nargs="+")
    parser.add_argument("--holdout-seeds", type=Path)
    parser.add_argument("--data-index", required=True, type=Path)
    parser.add_argument("--split", choices=("val", "holdout"), default="val")
    parser.add_argument("--batch-games", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--bf16", action="store_true")
    parser.set_defaults(evaluate=True, in_turn_vf_weight=.25, turn0_weight=1.5)
    args = parser.parse_args()
    if args.batch_games < 1:
        parser.error("Expected positive batch size")
    print(json.dumps(run(args), allow_nan=False, indent=2))
