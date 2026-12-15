"""按动作类型、来源、目标和剩余分支分解同一搜索目标的策略 KL。"""

import argparse
from collections import defaultdict
from dataclasses import replace
from functools import partial
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from decision_probe import public_batch, run, search_scores
from eval_opponent import paired_gain
import train_autostone as auto


def divergence(target, prediction):
    return torch.xlogy(target, target) - torch.xlogy(target, prediction)


def groups(batch):
    """按模型使用的指针分组。没有实体时使用卡号，零表示无指针且无已知卡号。"""
    valid = batch["act_mask"]
    info = batch["act_info"][valid]
    entity = torch.where(info[:, 1:3] > 0, info[:, 1:3], -batch["act_ids"][valid])
    keys = torch.cat((valid.nonzero()[:, :1], info[:, :1], entity), dim=1)
    return [torch.unique(keys[:, :n], dim=0, return_inverse=True) for n in (2, 3, 4)]


def scores(batch, levels, target, prior, logits):
    mask = batch["act_mask"]
    prediction = logits.double().softmax(-1)
    total = divergence(target, prediction).sum(-1)
    parts, previous = {}, torch.zeros_like(total)
    for label, (keys, index) in zip(("type", "source", "target"), levels, strict=True):
        p, q = (total.new_zeros(len(keys)).scatter_add_(0, index, x[mask]) for x in (target, prediction))
        marginal = torch.zeros_like(total).scatter_add_(0, keys[:, 0], divergence(p, q))
        parts[label] = marginal - previous
        previous = marginal
    parts["branch"] = total - previous
    top = prediction.argmax(-1)
    result = dict(kl=total, prior_to_model=divergence(prior, prediction).sum(-1),
                  top1=(top == target.argmax(-1)).double(), entropy=-torch.xlogy(prediction, prediction).sum(-1),
                  **parts)
    for t in (.7, .85, 1.15, 1.3):
        result[f"kl_T{t}"] = divergence(target, (logits.double() / t).softmax(-1)).sum(-1)
    return result


class DistillProbe:
    def __init__(self, models, *, mask_hand_age=False):
        self.models = models
        self.seeds = set()
        self.games = 0
        self.rows = defaultdict(list)
        self.strict = mask_hand_age or any(net.config.mask_hand_age for net, _, _ in models.values())
        teacher, vocab, decks = models["collector"]
        for net, mapping, _ in models.values():
            if mapping != vocab or auto.eot_mask_settings(net.config) != auto.eot_mask_settings(teacher.config):
                raise ValueError("Different vocabularies or EOT preprocessing")
            if self.strict:
                net.config = replace(net.config, mask_hand_age=True)
        self.args = SimpleNamespace(in_turn_vf_weight=.25, turn0_weight=1.5, decks=decks, gumbel_cvisit=10.,
                                    gumbel_cscale=.5, q_norm="none", q_norm_eps=.01)

    @torch.inference_mode()
    def add(self, game):
        self.seeds.add(game["Seed"])
        self.games += 1
        steps = [s for s in game["Steps"] if len(s["Actions"]) > 1 and search_scores(s)]
        if not steps:
            return
        teacher, vocab, _ = self.models["collector"]
        subset = dict(game, Steps=steps, Turn0Samples=[], EotSamples=[])
        inputs, labels = auto.trajectory_batch([subset], vocab, "cpu", self.args, config=teacher.config)
        batch = inputs[0]
        output = teacher.forward_game_trajectory(*inputs)
        target = auto.search_policy_target(output, batch, labels, labels["has_search_q"], self.args).double()
        target /= target.sum(-1, keepdim=True)
        prior = output["policy_logits"].double().softmax(-1)
        levels = groups(batch)
        self.rows["seed"].append(torch.full((len(steps),), game["Seed"]))
        self.rows["actions"].append(batch["act_mask"].sum(-1))
        self.rows["kind"].append(batch["act_info"][torch.arange(len(steps)), target.argmax(-1), 0])
        self.rows["entropy"].append(-torch.xlogy(target, target).sum(-1))
        for name, (model, _, decks) in self.models.items():
            logits = (output if name == "collector" else
                      model(public_batch(game, steps, model.config, vocab, decks)))["policy_logits"]
            for metric, values in scores(batch, levels, target, prior, logits).items():
                self.rows[name, metric].append(values)

    def report(self):
        if not self.rows:
            raise ValueError("No visited multi-action policy targets")
        data = {k: torch.cat(v).numpy() for k, v in self.rows.items()}
        n, kind = data["actions"], data["kind"]
        _, cluster = np.unique(data["seed"], return_inverse=True)
        strata = {f"kind_{k}": kind == k for k in np.unique(kind)}
        strata.update(actions_2=n == 2, actions_3_7=(n >= 3) & (n <= 7), actions_8_plus=n >= 8)
        results = {}
        for name in self.models:
            kl = data[name, "kl"]
            metrics = {k[1]: float(v.mean()) for k, v in data.items() if isinstance(k, tuple) and k[0] == name}
            metrics["segments"] = {key: dict(rows=int(mask.sum()), kl=float(kl[mask].mean()),
                                              contribution=float(kl[mask].sum() / len(n)))
                                   for key, mask in strata.items() if mask.any()}
            results[name] = metrics
        students = [name for name in self.models if name != "collector"]
        reference = students[0]
        for name in students[1:]:
            results[name]["delta_kl_vs_" + reference] = paired_gain(data[name, "kl"] - data[reference, "kl"], cluster)
        return dict(mask_hand_age=self.strict, games=self.games, seeds=len(self.seeds), rows=len(n),
                    target_entropy=float(data["entropy"].mean()), models=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    auto.add_hand_age_option(parser)
    parser.add_argument("--offline-dirs", type=Path, nargs="+", required=True)
    parser.add_argument("--holdout-seeds", type=Path)
    parser.add_argument("--per-dir", type=int, default=16, help="每目录每个集合取前 N 个种子的两座位")
    parser.add_argument("--collector", type=Path, required=True)
    parser.add_argument("--model", action="append", required=True, help="NAME=CHECKPOINT，首个模型作配对差值基准")
    args = parser.parse_args()
    if args.per_dir < 1:
        parser.error("Expected positive --per-dir")
    args.model.insert(0, f"collector={args.collector}")
    print(json.dumps(run(args, partial(DistillProbe, mask_hand_age=args.mask_hand_age)), allow_nan=False, indent=2))
