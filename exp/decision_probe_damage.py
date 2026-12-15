"""只在训练局拟合伤害或空场风险读出，在独立种子上比较公开面板和冻结学生的回合末表示。"""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import distill_aux
from decision_probe_causality import check_cursors
from distill_data import prepare_data
from distill_probe import value_metrics
from eval_opponent import paired_gain
from multideck import load_decks
import train_autostone as auto


def training_subset(entries, per_directory):
    seeds = defaultdict(set)
    for row in entries:
        seeds[row.path.parent].add(row.seed)
    selected = {p: set(sorted(s)[:per_directory]) for p, s in seeds.items()}
    return [row for row in entries if row.seed in selected[row.path.parent]]


@torch.no_grad()
def collect(model, vocab, args, entries):
    label_fn = distill_aux.board_clear_labels if args.task == "board-clear" else distill_aux.damage_labels
    dense, states, targets, turns, seeds = [], [], [], [], []
    for entry in entries:
        game, = auto.load_indexed_games([entry])
        if game["Seed"] != entry.seed:
            raise ValueError("Trajectory index does not match game seed")
        check_cursors(game)
        if not game["EotSamples"]:
            continue
        # 决策输入只打包回合末。带后续步骤的原局只用来单独生成标签。
        view = dict(game, Steps=[], Turn0Samples=[])
        history, rows = auto.encode_trajectory(view, vocab, args, config=model.config)
        inputs, _ = auto.pack_trajectories([(history, rows)], "cpu", config=model.config)
        dense.append(model.normalized_dense(inputs[0]["dense"]))
        states.append(model(inputs[0], return_rep=True)["state_rep"])
        targets.append(torch.from_numpy(label_fn(game, rows)))
        turns.extend(row[7] for row in rows)
        seeds.extend([entry.seed] * len(rows))
    if not targets or not any((y >= 0).any() for y in targets):
        raise ValueError("No labeled end-of-turn states")
    return torch.cat(dense), torch.cat(states), torch.cat(targets), torch.tensor(turns), np.array(seeds)


def fit(x, y, test, task):
    config = SimpleNamespace(d_model=x.size(1) // 2, aux_task=task)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42 ^ 0xE2)
        head = distill_aux.make_head(config)
    probe = SimpleNamespace(config=config, aux_head=head)
    optimizer = torch.optim.AdamW(head.parameters(), lr=.001, weight_decay=.01)
    rng = torch.Generator().manual_seed(42)
    for _ in range(8):
        for batch in torch.randperm(len(x), generator=rng).split(128):
            if not (y[batch] >= 0).any():
                continue
            optimizer.zero_grad(set_to_none=True)
            logits = distill_aux.logits(probe, {"state_rep": x[batch]}, None)
            distill_aux.loss(logits, y[batch], task).backward()
            optimizer.step()
    with torch.no_grad():
        return distill_aux.logits(probe, {"state_rep": test}, None)


def compare(train, test, task="damage"):
    d, x, y, t, seeds = train
    dv, xv, yv, tv, ids = test
    if np.intersect1d(seeds, ids).size:
        raise ValueError("Training and evaluation seeds overlap")

    def counts(mask):
        # 后期回合少，22 回合起合并。每个阈值只对已观测的窗口计数。
        bins = torch.zeros(23, y.size(1)).index_add_(0, t.clamp_max(22), mask.float())
        return bins[tv.clamp_max(22)]

    prior = torch.logit((counts(y == 1) + 1) / (counts(y >= 0) + 2))
    scores = dict(turn=prior, dense=fit(d, y, dv, task), full=fit(x, y, xv, task))
    for name, part, held in zip(("cls", "deck_history"), x.chunk(2, 1), xv.chunk(2, 1), strict=True):
        scores[name] = fit(part, y, held, task)
    results = {}
    for i, key in enumerate(distill_aux.SCALARS[task]):
        valid = yv[:, i] >= 0
        target = yv[valid, i].double().numpy()
        unique, group = np.unique(ids[valid.numpy()], return_inverse=True)
        row = results[key] = dict(seeds=len(unique), count=len(target), positives=int(target.sum()))
        losses = {}
        for name, score in scores.items():
            z = score[valid, i].double().numpy()
            row[name] = value_metrics(target, z)
            losses[name] = np.logaddexp(0., z) - target * z
        if len(target):
            row["full_minus_dense"] = paired_gain(losses["full"] - losses["dense"], group)
    return dict(train_eot=len(y), test_eot=len(yv), metrics=results)


def run(args):
    if not (args.run / "final.pt").is_file():
        raise ValueError("Need a completed training run")
    path = args.run / "resume.pt"
    saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    settings, last = saved["settings"], saved["history"][-1]
    del saved
    model, vocab = auto.load_checkpoint(path, "cpu")
    model.eval().requires_grad_(False)
    c = model.config
    if (not c.use_deck_context or not c.mask_hand_age or c.public_history == "counts"
            or auto.eot_mask_settings(c) != (True, 3) or c.aux_task or c.use_omniscient_critic):
        raise ValueError("Expected a masked public deck student trained without auxiliary targets")
    train, val, held, source = prepare_data(args, model, keep_stats=True)
    steps = math.ceil(len(train) / settings["batch_games"]) * settings["epochs"]
    if settings["source"] != source or last["step"] != steps:
        raise ValueError("Expected the final checkpoint and its original split")
    args.decks = load_decks(args.offline_dirs, vocab)
    train = training_subset(train, 128)
    test = val if args.split == "val" else held
    if not test:
        raise ValueError("Requested split is empty")
    result = compare(collect(model, vocab, args, train), collect(model, vocab, args, test), args.task)
    return dict(**c.variants(), task=args.task, seed=settings["seed"], split=args.split, train_games=len(train),
                test_games=len(test), **result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="已结束且保留 resume.pt 的训练目录")
    parser.add_argument("--offline-dirs", type=Path, nargs="+", required=True)
    parser.add_argument("--data-index", type=Path, required=True)
    parser.add_argument("--holdout-seeds", type=Path)
    parser.add_argument("--split", choices=("val", "holdout"), default="val")
    parser.add_argument("--task", choices=("damage", "board-clear"), default="damage")
    parser.set_defaults(evaluate=True, in_turn_vf_weight=.25, turn0_weight=1.5)
    print(json.dumps(run(parser.parse_args()), allow_nan=False))
