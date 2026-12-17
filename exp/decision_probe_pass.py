"""在普通验证局中，比较有随从可攻击敌方英雄时的结束回合策略。"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import decision_probe as probe
from decision_probe_causality import check_cursors
from eval_opponent import paired_gain


def end_and_face(step):
    actions = step["Actions"]
    if step["Turn"] < 1 or len(actions) < 2:
        return None
    ends = [i for i, a in enumerate(actions) if a["ActionType"] == 5]
    if not ends:
        return None
    if len(ends) != 1:
        raise ValueError("Expected one end-turn action")
    face = set()
    for i, action in enumerate(actions):
        if action["ActionType"] != 1 or not action["TargetIsEnemyHero"]:
            continue
        # DescribeAutoAction 使用从 1 开始的指针，前两个位置为己方和敌方英雄。
        tokens = step["State"]["Tokens"]
        src = action["SourceTokenIdx"]
        if (not 1 <= src <= len(tokens) or tokens[src - 1]["Zone"] != 4 or not action["HasTarget"]
                or action["TargetTokenIdx"] != 2 or tokens[1]["Zone"] != 2):
            raise ValueError("Inconsistent minion attack pointers")
        face.add(i)
    return (ends[0], face) if face else None


def summarize(rows, reference):
    if not rows:
        return dict(rows=0, seeds=0)
    seeds, clusters = np.unique([r[0] for r in rows], return_inverse=True)
    ended = np.array([r[2] for r in rows])
    attacked = np.array([r[3] for r in rows])
    result = dict(rows=len(rows), seeds=len(seeds), search_ended=int(ended.sum()),
                  search_end_rate=float(ended.mean()), search_attacked_face=int(attacked.sum()), models={})
    values = {name: np.array([r[4][name] for r in rows], dtype=float) for name in rows[0][4]}
    for name, scores in values.items():
        top, mass = scores.T
        stats = result["models"][name] = dict(
            top_end=int(top.sum()), top_end_rate=float(top.mean()), mean_end_prob=float(mass.mean()),
            top_end_search_continued=int(top[~ended].sum()), top_end_search_attacked_face=int(top[attacked].sum()),
            top_end_rate_minus_search=paired_gain(top - ended, clusters))
        if name == "collector":
            continue
        for key, other in (("minus_collector", "collector"), ("minus_reference", reference)):
            if name != other:
                diff = scores - values[other]
                stats[key] = dict(top_end_rate=paired_gain(diff[:, 0], clusters),
                                  mean_end_prob=paired_gain(diff[:, 1], clusters))
    return result


class PassProbe:
    def __init__(self, models, device="cpu"):
        self.reference = next(name for name in models if name != "collector")
        self.models = models
        self.device = device
        self.seeds = set()
        self.games = self.multi = 0
        self.rows = []
        probe.prepare_public_models(models, device)

    @torch.inference_mode()
    def add(self, game):
        check_cursors(game)
        self.games += 1
        self.seeds.add(game["Seed"])
        samples, targets = [], []
        for step in game["Steps"]:
            if len(step["Actions"]) < 2:
                continue
            chosen = step["ChosenIdx"]
            if type(chosen) is not int or chosen not in (probe.search_scores(step) or {}):
                raise ValueError(f"Expected a visited search choice in seed {game['Seed']}")
            self.multi += 1
            target = end_and_face(step)
            if target:
                samples.append(step)
                targets.append(target)
        if not samples:
            return
        outputs = {}
        for name, (net, vocab, decks) in self.models.items():
            batch = probe.public_batch(game, samples, net.config, vocab, decks)
            logits = probe.predict(net, probe.model_inputs(batch, self.device))["policy_logits"]
            mask = batch["act_mask"]
            if not torch.isfinite(logits[mask]).all() or not torch.isneginf(logits[~mask]).all():
                raise ValueError(f"Invalid legal logits or padding for {name}")
            outputs[name] = logits.double().softmax(-1).numpy()
        # 全部模型仅见行动前公开输入。教师实际搜索选择只在前向后用作对照。
        for i, (step, (end, face)) in enumerate(zip(samples, targets, strict=True)):
            predictions = {name: (int(p[i].argmax()) == end, p[i, end]) for name, p in outputs.items()}
            chosen = step["ChosenIdx"]
            self.rows.append((game["Seed"], step["Turn"], chosen == end, chosen in face, predictions))

    def report(self):
        return dict(games=self.games, seeds=len(self.seeds), multi=self.multi, reference=self.reference,
                    mask_hand_age=True, all=summarize(self.rows, self.reference),
                    turns_1_4=summarize([r for r in self.rows if r[1] <= 4], self.reference),
                    note="逐决策计数，前四回合按全局 Turn。合法随从攻击不保证伤害，也不代表漏斩。"
                         "collector 为采集器直接策略，search 为轨迹实选。学生未重跑搜索。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline-dirs", type=Path, nargs="+", required=True)
    parser.add_argument("--data-index", type=Path, required=True, help="与普通切分匹配、无额外留出的索引")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--collector", type=Path, required=True, help="采集这批搜索轨迹的模型")
    parser.add_argument("--model", action="append", required=True, help="NAME=CHECKPOINT，首个学生为差值参照")
    parser.set_defaults(holdout_seeds=None, per_dir=None)
    args = parser.parse_args()
    args.model.insert(0, f"collector={args.collector}")
    report = probe.run(args, lambda models, _: PassProbe(models, args.device))
    print(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2))
