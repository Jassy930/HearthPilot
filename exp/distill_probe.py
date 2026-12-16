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

from decision_probe import add_holdout_options, model_inputs, predict, public_batch, run, search_scores
from eval_opponent import paired_gain
from multideck import add_history
from probe_columns import MetricColumn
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
    # 并列概率按合法动作原顺序判定。短动作表不把填充位当作命中。
    order = prediction.argsort(dim=-1, descending=True, stable=True)
    best = target.argmax(-1, keepdim=True)
    # 目标概率并列时，首选序号可能不同，但选择另一项没有概率损失。
    gap = target.gather(1, best) - target.gather(1, order[:, :1])
    result = dict(kl=total, prior_to_model=divergence(prior, prediction).sum(-1),
                  top1=(order[:, 0] == best[:, 0]).double(), top3=(order[:, :3] == best).any(-1).double(),
                  top1_gap=gap.squeeze(1),
                  entropy=-torch.xlogy(prediction, prediction).sum(-1),
                  **parts)
    for t in (.7, .85, 1.15, 1.3):
        result[f"kl_T{t}"] = divergence(target, (logits.double() / t).softmax(-1)).sum(-1)
    return result


def value_metrics(outcomes, logits):
    if not len(logits):
        return dict(rows=0)
    decisive = outcomes != .5
    y = outcomes[decisive]
    p = torch.from_numpy(logits).double().sigmoid().numpy()
    bins = np.minimum((10 * p).astype(int), 9)
    return dict(rows=len(p), decisive=int(decisive.sum()),
                auc=auto.binary_auc(y, logits[decisive]) if len(np.unique(y)) == 2 else None,
                brier=float(np.square(p - outcomes).mean()),
                log_loss=float((np.logaddexp(0, logits.astype(float)) - outcomes * logits).mean()),
                ece=float(np.abs(np.bincount(bins, weights=p - outcomes)).sum() / len(p)))


def actor_strata(actors, pool):
    # 只在实际出现的牌组上拆分名称，避免为每行保存和排序最长流派名宽度的字符串。
    decks = {name: i for i, name in enumerate(dict.fromkeys(actors))}
    ids = np.fromiter(map(decks.__getitem__, actors), dtype=np.intp, count=len(actors))
    for field, items in (("class", [pool[a].hero_class for a in decks]),
                         ("archetype", [a.rsplit(" #", 1)[0] for a in decks])):
        labels, codes = np.unique(items, return_inverse=True)
        rows = codes[ids]
        for i, label in enumerate(labels):
            if label != "unclassified":
                yield f"{field}_{label}", rows == i


@torch.enable_grad()
def parameter_counts(model, batch):
    # 只计连接到公开策略或价值的整张参数表，冻结的语义表属于 buffer。
    out = model(batch)
    params = [p for p in model.parameters() if p.requires_grad]
    loss = out["policy_logits"][batch["act_mask"]].sum() + out["value_logit"].sum()
    grads = torch.autograd.grad(loss, params, allow_unused=True)
    return dict(total=sum(p.numel() for p in model.parameters()),
                active=sum(p.numel() for p, g in zip(params, grads, strict=True) if g is not None))


class DistillProbe:
    def __init__(self, models, pool=None, *, mask_hand_age=False, device="cpu", references=(), single_win_pair=None):
        self.models = models
        self.references = {}
        for model, base in references:
            if model in self.references or model == "collector" or model == base or model not in models or base not in models:
                raise ValueError(f"Invalid paired KL reference: {model} vs {base}")
            self.references[model] = base
        self.device = device
        self.pool = pool
        self.actors = []
        self.values = defaultdict(MetricColumn)
        self.params = {}
        self.seeds = set()
        self.games = 0
        self.rows = defaultdict(MetricColumn)
        self.single_win = None
        if single_win_pair:
            from decision_probe_single_win import SingleWinPair
            self.single_win = SingleWinPair(models, single_win_pair)
        self.strict = mask_hand_age or any(net.config.mask_hand_age for net, _, _ in models.values())
        teacher, vocab, decks = models["collector"]
        self.config = replace(teacher.config, mask_hand_age=self.strict)
        for net, mapping, cards in models.values():
            if mapping != vocab or auto.eot_mask_settings(net.config) != auto.eot_mask_settings(teacher.config):
                raise ValueError("Different vocabularies or EOT preprocessing")
            if net.config.arch_version != 3 or net.config.history_mode != "none":
                raise ValueError("Expected a V3 feature layout without sequence history")
            net.to(device)
            if self.strict:
                net.config = replace(net.config, mask_hand_age=True)
            if not self.config.use_deck_context or net.config.public_history != "counts":
                self.config, decks = net.config, cards
        self.args = SimpleNamespace(in_turn_vf_weight=.25, turn0_weight=1.5, decks=decks, gumbel_cvisit=10.,
                                    gumbel_cscale=.5, q_norm="none", q_norm_eps=.01)

    @torch.no_grad()
    def add(self, game):
        self.seeds.add(game["Seed"])
        self.games += 1
        steps = [s for s in game["Steps"] if len(s["Actions"]) > 1 and search_scores(s)]
        teacher, vocab, _ = self.models["collector"]
        inputs, labels = auto.trajectory_batch([game], vocab, "cpu", self.args, config=self.config)
        batch = inputs[0]
        shared = model_inputs(batch, self.device)
        # E1 先过滤开局触发。旧 C 仍需按旧口径计数，不能复用 E1 的窗口或计数。
        legacy = None
        outputs = {}
        for name, (model, _, _) in self.models.items():
            if (self.config.public_history != "counts" and model.config.public_history == "counts"
                    and model.config.use_deck_context):
                if legacy is None:
                    legacy = {k: v for k, v in shared.items() if k not in ("ev_meta", "ev_lengths")}
                    add_history(legacy, inputs[1]["ev_meta"], inputs[2], inputs[3])
                    legacy["event_counts"] = legacy["event_counts"].to(self.device)
                outputs[name] = predict(model, legacy)
            else:
                outputs[name] = predict(model, shared)
        if self.pool is not None:
            self.values["kind"].append(labels["kind"])
            self.values["outcome"].append(labels["outcome"])
            for name, output in outputs.items():
                self.values[name, "logit"].append(output["value_logit"])
            self.actors.extend(game["Primary" if s["Seat"] == game["Seat"] else "Opponent"] for s in steps)
            if steps and not self.params:
                for name, (model, _, decks) in self.models.items():
                    sample = public_batch(game, steps[:1], model.config, vocab, decks)
                    self.params[name] = parameter_counts(model, model_inputs(sample, self.device))
        if not steps:
            return
        select = labels["has_search_q"]
        rows = labels["policy_rows"][select]
        if len(steps) != len(rows):
            raise ValueError("Inconsistent visited policy rows")
        output = outputs["collector"]
        target = auto.search_policy_target(output, batch, labels, select, self.args).double()
        target /= target.sum(-1, keepdim=True)
        prior = output["policy_logits"][rows].double().softmax(-1)
        self.rows["remaining"].append(batch["deck_counts"][rows].sum(-1))
        batch = {k: batch[k][rows] for k in ("act_mask", "act_ids", "act_info")}
        if self.single_win:
            self.single_win.add(game, steps, rows, batch["act_mask"], outputs)
        levels = groups(batch)
        self.rows["seed"].append(torch.full((len(steps),), game["Seed"]))
        self.rows["actions"].append(batch["act_mask"].sum(-1))
        self.rows["kind"].append(batch["act_info"][torch.arange(len(steps)), target.argmax(-1), 0])
        self.rows["entropy"].append(-torch.xlogy(target, target).sum(-1))
        for name, output in outputs.items():
            logits = output["policy_logits"][rows]
            for metric, values in scores(batch, levels, target, prior, logits).items():
                self.rows[name, metric].append(values)

    def report(self):
        if not self.rows:
            raise ValueError("No visited multi-action policy targets")
        data = {k: v.numpy() for k, v in self.rows.items()}
        n, kind = data["actions"], data["kind"]
        _, cluster = np.unique(data["seed"], return_inverse=True)
        strata = {f"kind_{k}": kind == k for k in np.unique(kind)}
        strata.update(actions_2=n == 2, actions_3_7=(n >= 3) & (n <= 7), actions_8_plus=n >= 8)
        remaining = data["remaining"]
        strata.update(deck_0_5=remaining <= 5, deck_6_15=(remaining > 5) & (remaining <= 15),
                      deck_16_plus=remaining > 15)
        if self.pool is not None:
            values = {k: v.numpy() for k, v in self.values.items()}
            strata.update(actor_strata(self.actors, self.pool))
        results = {}
        for name in self.models:
            kl = data[name, "kl"]
            metrics = {k[1]: float(v.mean()) for k, v in data.items() if isinstance(k, tuple) and k[0] == name}
            metrics["segments"] = {key: dict(rows=int(mask.sum()), contribution=float(kl[mask].sum() / len(n)),
                                              **{m: float(data[name, m][mask].mean()) for m in
                                                 ("kl", "top1", "top3", "top1_gap", "type", "source", "target", "branch")})
                                   for key, mask in strata.items() if mask.any()}
            if self.pool is not None:
                metrics["parameters"] = self.params[name]
                metrics["values"] = {}
                for i, label in enumerate(("decision", "eot", "opening")):
                    take = values["kind"] == i
                    metrics["values"][label] = value_metrics(values["outcome"][take], values[name, "logit"][take])
            results[name] = metrics
        students = [name for name in self.models if name != "collector"]
        complex_rows = strata["actions_8_plus"]
        # 子集里的种子可能不连续，不能把没有复杂决策的局算入聚类数。
        complex_seeds, complex_cluster = np.unique(data["seed"][complex_rows], return_inverse=True)
        for name in students:
            reference = self.references.get(name, students[0])
            if name != reference:
                delta = data[name, "kl"] - data[reference, "kl"]
                diff = paired_gain(delta, cluster)
                for key in ("type", "source", "target", "branch", "top1", "top1_gap"):
                    diff[key] = paired_gain(data[name, key] - data[reference, key], cluster)
                if len(complex_seeds):
                    diff["actions_8_plus"] = paired_gain(delta[complex_rows], complex_cluster)
                results[name]["delta_kl_vs_" + reference] = diff
        report = dict(mask_hand_age=self.strict, games=self.games, seeds=len(self.seeds), rows=len(n),
                      actions_8_plus_seeds=len(complex_seeds), target_entropy=float(data["entropy"].mean()), models=results)
        if self.single_win:
            report["single_win"] = self.single_win.report(data)
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    auto.add_hand_age_option(parser)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="模型前向设备，目标恢复与统计使用 CPU")
    parser.add_argument("--offline-dirs", type=Path, nargs="+", required=True)
    parser.add_argument("--data-index", type=Path, help="复用同批训练索引，按偏移只解压所选对局")
    add_holdout_options(parser)
    count = parser.add_mutually_exclusive_group()
    count.add_argument("--per-dir", type=int, default=16, help="每目录每个集合取前 N 个种子的两座位")
    count.add_argument("--all", action="store_const", dest="per_dir", const=None, help="核对完整验证和留出集")
    parser.add_argument("--collector", type=Path, required=True)
    parser.add_argument("--single-win-pair", nargs=2, metavar=("BASE", "CANDIDATE"),
                        help="按总访问次数和该回合实胜分组，报告候选相对参照的改判和配对差")
    parser.add_argument("--model", action="append", required=True, help="NAME=CHECKPOINT，首个模型作配对差值基准")
    parser.add_argument("--reference", nargs=2, action="append", default=[], metavar=("MODEL", "BASE"),
                        help="指定该学生的配对 KL 参照，可用 collector。每个学生至多指定一次")
    args = parser.parse_args()
    if args.per_dir is not None and args.per_dir < 1:
        parser.error("Expected positive --per-dir")
    args.model.insert(0, f"collector={args.collector}")
    probe = partial(DistillProbe, mask_hand_age=args.mask_hand_age, device=args.device, references=args.reference,
                    single_win_pair=args.single_win_pair)
    print(json.dumps(run(args, probe), allow_nan=False, indent=2))
