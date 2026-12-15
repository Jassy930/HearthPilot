"""在同一采集器的留出局面上，按原合法动作次序比较不同词表学生的搜索改判。"""

import argparse
from collections import defaultdict
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from decision_probe import run
from decision_probe_causality import check_cursors
from deck_pool import read_holdout, read_plans, similar_groups
from distill_probe import groups, scores, value_metrics
from eval_opponent import paired_gain
import train_autostone as auto


def unseen_decks(directories, held):
    """只按本次排表的训练部分标记构筑组，无法推断历史预训练覆盖情况。"""
    decks = {}
    pairs = read_plans((path / "plan.json" for path in directories), decks)
    group = similar_groups(decks)
    seen = {group[name] for s, pair in pairs.items() if s % 10 and s not in held for name in pair}
    if not seen:
        raise ValueError("Missing training partition")
    return {name for name in decks if group[name] not in seen}


def aligned_inputs(game, spec, args, reference):
    net, vocab, decks = spec
    config = replace(net.config, mask_hand_age=True)
    inputs, labels = auto.trajectory_batch([game], vocab, "cpu", SimpleNamespace(**vars(args), decks=decks),
                                          config=config)
    state = inputs[0]
    if reference is not None:
        for key in ("act_info", "act_flags", "act_mask"):
            if not torch.equal(state[key], reference[key]):
                raise ValueError(f"Misaligned legal actions in {key}")
    # 没有指针的抉择可能只有卡号不同。不能把另一个词表的整数直接拿来比较或推理。
    cards = [[vocab.get(a.get(k), 0) for k in ("SourceCardId", "TargetCardId")]
             for step in game["Steps"] for a in step["Actions"]]
    if state["act_ids"][state["act_mask"]].tolist() != cards:
        raise ValueError("Misaligned action card IDs")
    return state, labels


class TransferProbe:
    def __init__(self, models, unseen):
        self.models = models
        self.unseen = unseen
        self.seeds = set()
        self.games = 0
        self.rows = defaultdict(list)
        self.values = defaultdict(list)
        self.args = SimpleNamespace(in_turn_vf_weight=.25, turn0_weight=1.5, gumbel_cvisit=10.,
                                    gumbel_cscale=.5, q_norm="none", q_norm_eps=.01)
        for net, _, _ in models.values():
            c = net.config
            if c.arch_version != 3 or c.history_mode != "none" or auto.eot_mask_settings(c) != (True, 3):
                raise ValueError("Expected V3 inputs with EOT v3 and no sequence history")
            if c.use_deck_context and c.public_history != "public_counts":
                raise ValueError("Expected public_counts for every deck model")

    @torch.inference_mode()
    def add(self, game):
        check_cursors(game)
        self.games += 1
        self.seeds.add(game["Seed"])
        batch, labels = aligned_inputs(game, self.models["collector"], self.args, None)
        select = labels["has_search_q"]
        rows = labels["policy_rows"][select]
        self.values["kind"].append(labels["kind"])
        self.values["outcome"].append(labels["outcome"])
        teacher = self.models["collector"][0](batch)
        if len(rows):
            target = auto.search_policy_target(teacher, batch, labels, select, self.args).double()
            target /= target.sum(-1, keepdim=True)
            prior = teacher["policy_logits"][rows].double().softmax(-1)
            actions = {k: batch[k][rows] for k in ("act_mask", "act_info", "act_ids")}
            levels = groups(actions)
            self.rows["changed"].append(prior.argmax(1) != target.argmax(1))
            self.rows["seed"].append(torch.full_like(rows, game["Seed"]))
            actors = [game["Primary" if game["Steps"][i]["Seat"] == game["Seat"] else "Opponent"] for i in rows]
            self.rows["unseen"].append(torch.tensor([name in self.unseen for name in actors]))
        for name, spec in self.models.items():
            if name == "collector":
                output = teacher
            else:
                state, _ = aligned_inputs(game, spec, self.args, batch)
                output = spec[0](state)
            self.values[name, "logit"].append(output["value_logit"])
            if len(rows):
                logits = output["policy_logits"][rows]
                result = scores(actions, levels, target, prior, logits)
                for key in ("kl", "prior_to_model", "top1", "type", "source", "target", "branch"):
                    self.rows[name, key].append(result[key])
                self.rows[name, "keep"].append(logits.argmax(1) == prior.argmax(1))

    def report(self):
        if not self.rows:
            raise ValueError("No visited multi-action policy targets")
        data = {k: torch.cat(v).numpy() for k, v in self.rows.items()}
        values = {k: torch.cat(v).numpy() for k, v in self.values.items()}
        changed, new = data["changed"], data["unseen"]
        subsets = dict(all=np.ones_like(changed), changed=changed, unchanged=~changed, seen=~new, unseen=new)
        first = next(name for name in self.models if name != "collector")
        results = {}
        for name, (net, vocab, _) in self.models.items():
            phase = {}
            for i, key in ((1, "eot"), (2, "opening")):
                take = values["kind"] == i
                phase[key] = value_metrics(values["outcome"][take], values[name, "logit"][take])
            segments = {}
            for key, take in subsets.items():
                seeds, cluster = np.unique(data["seed"][take], return_inverse=True)
                if not len(seeds):
                    segments[key] = dict(rows=0)
                    continue
                part = {k[1]: float(v[take].mean()) for k, v in data.items() if isinstance(k, tuple) and k[0] == name}
                part["search_alignment"] = float(data["collector", "kl"][take].mean()) + part["prior_to_model"] - part["kl"]
                part.update(rows=int(take.sum()), seeds=len(seeds))
                for ref in ("collector", first):
                    if ref != name:
                        diff = data[name, "kl"][take] - data[ref, "kl"][take]
                        part["delta_kl_vs_" + ref] = paired_gain(diff, cluster)
                segments[key] = part
            results[name] = dict(vocab=len(vocab), variants=net.config.variants(), values=phase, segments=segments)
        return dict(games=self.games, seeds=len(self.seeds), mask_hand_age=True, models=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline-dirs", type=Path, nargs="+", required=True)
    parser.add_argument("--holdout-seeds", type=Path)
    parser.add_argument("--per-dir", type=int, help="每目录每个切分取前 N 个种子的两座位，默认全量")
    parser.add_argument("--collector", type=Path, required=True, help="实际采集这批对局的模型")
    parser.add_argument("--model", action="append", required=True, help="NAME=CHECKPOINT，第一个学生为配对参照")
    args = parser.parse_args()
    if args.per_dir is not None and args.per_dir < 1:
        parser.error("Expected positive --per-dir")
    args.model.insert(0, f"collector={args.collector}")
    unseen = unseen_decks(args.offline_dirs, read_holdout(args.holdout_seeds))
    print(json.dumps(run(args, lambda models, _: TransferProbe(models, unseen)), allow_nan=False, indent=2))
