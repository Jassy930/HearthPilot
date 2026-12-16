"""复用蒸馏验证的公开前向，分解两名学生在单访实胜行及其余行的改判。"""

from collections import defaultdict

import numpy as np
import torch

from eval_opponent import paired_gain
from probe_columns import MetricColumn


def outcome_flags(game, steps):
    """只读轨迹监督。同回合胜取整局结束回合，不取最后一次记录决策的回合。"""
    for step in steps:
        k = step["ChosenIdx"]
        if (type(k) is not int or not 0 <= k < len(step["Actions"])
                or not 0 <= step["Turn"] == step["State"]["Turn"] <= game["Turns"]):
            raise ValueError(f"Invalid chosen action or turn in seed {game['Seed']}")
        visits = step["SearchVisits"]
        cap = visits[k] > 0 and step["SearchQ"][k] == 12
        won = step["Seat"] == game["Winner"] and step["Turn"] == game["Turns"]
        yield k, sum(visits) == 1, cap, won, step is game["Steps"][-1]


class SingleWinPair:
    def __init__(self, models, pair):
        if len(set(pair)) != 2 or "collector" in pair or not set(pair) <= models.keys():
            raise ValueError("Expected two distinct student names in --single-win-pair")
        self.pair = pair
        self.rows = defaultdict(MetricColumn)

    def add(self, game, steps, rows, mask, outputs):
        # 所有模型已前向完成。胜负、剩余回合、搜索访问与实选索引只用于离线分组和评分。
        flags = torch.tensor(list(outcome_flags(game, steps)), dtype=torch.long)
        chosen, single, cap, won, last = flags.T
        self.rows["single"].append(single.bool())
        self.rows["cap"].append(cap.bool())
        self.rows["won"].append(won.bool())
        self.rows["last"].append(last.bool())
        pos = torch.arange(len(rows)), chosen
        if not mask[pos].all():
            raise ValueError("Recorded action outside legal mask")
        prior_best = outputs["collector"]["policy_logits"][rows].argmax(-1)
        for name in self.pair:
            logits = outputs[name]["policy_logits"][rows].double()
            if not torch.isfinite(logits[mask]).all() or not torch.isneginf(logits[~mask]).all():
                raise ValueError(f"{name}: invalid legal logits or padding")
            order = logits.argsort(dim=-1, descending=True, stable=True)
            self.rows[name, "best"].append(order[:, 0])
            self.rows[name, "collector_top1"].append(order[:, 0] == prior_best)
            self.rows[name, "recorded_top1"].append(order[:, 0] == chosen)
            self.rows[name, "recorded_top8"].append((order[:, :8] == chosen[:, None]).any(-1))
            self.rows[name, "recorded_top12"].append((order[:, :12] == chosen[:, None]).any(-1))
            self.rows[name, "recorded_nll"].append(-logits.log_softmax(-1)[pos])

    def report(self, common):
        data = {k: v.numpy() for k, v in self.rows.items()}
        base, candidate = self.pair
        single, cap, won = data["single"], data["cap"], data["won"]
        eligible = single & cap & won
        changed = data[base, "best"] != data[candidate, "best"]
        metrics = {}
        for name in self.pair:
            metrics[name] = {key: data[name, key] for key in
                             ("recorded_top1", "recorded_top8", "recorded_top12", "recorded_nll", "collector_top1")}
            metrics[name]["recorded_mass"] = np.exp(-metrics[name]["recorded_nll"])
            metrics[name].update(teacher_top1=common[name, "top1"], teacher_kl=common[name, "kl"])

        def segment(take):
            seeds, cluster = np.unique(common["seed"][take], return_inverse=True)
            if not len(seeds):
                return dict(rows=0, seeds=0)
            models = {name: {k: float(v[take].mean()) for k, v in values.items()}
                      for name, values in metrics.items()}
            delta = {"flip_rate": paired_gain(changed[take].astype(float), cluster)}
            for key, values in metrics[base].items():
                diff = metrics[candidate][key][take].astype(float) - values[take]
                delta[key] = paired_gain(diff, cluster)
                if key in ("recorded_top1", "teacher_top1"):
                    delta[key].update(gained=int((diff > 0).sum()), lost=int((diff < 0).sum()))
            return dict(rows=int(take.sum()), seeds=len(seeds), flips=int(changed[take].sum()),
                        chosen_visited_q12=int(cap[take].sum()), won_on_turn=int(won[take].sum()),
                        models=models, delta=delta)

        segments = dict(single_win=segment(eligible), other_single=segment(single & ~eligible),
                        regular=segment(~single))
        # 这两个切片分别包含在前两组中，不能再次计入总体。
        detail = dict(single_win_before_last=segment(eligible & ~data["last"]),
                      single_cap_no_turn_win=segment(single & cap & ~won))
        return dict(reference=base, candidate=candidate, proven_lethal_labels=0,
                    segments=segments, detail=detail)
