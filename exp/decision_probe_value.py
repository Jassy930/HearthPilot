"""同一对阵换座后，比较本人在固定回合末对胜负的区分和开局以来的变化。"""

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import decision_probe
from decision_probe_causality import check_cursors
from distill_probe import value_metrics
from eval_opponent import paired_gain
import train_autostone as auto


PHASES = {0: "opening", 3: "own_eot_3", 6: "own_eot_6", 9: "own_eot_9"}


def summarize(rows, opening, names):
    # (种子, 是否主方, 主方座位) 标识一条记录。镜像对阵中两个角色仍然独立。
    if not rows:
        return dict(rows=0, pairs=dict(missing=len(opening) // 2, draw=0, same_result=0, opposite=0))
    keys = sorted(rows)
    seeds, groups = np.unique([k[0] for k in keys], return_inverse=True)
    y = np.array([rows[k][0] for k in keys])
    logits = np.stack([rows[k][1] for k in keys])
    losses = np.logaddexp(0., logits) - y[:, None] * logits
    models = {}
    for i, name in enumerate(names):
        stats = value_metrics(y, logits[:, i])
        if i:
            stats["delta_log_loss"] = paired_gain(losses[:, i] - losses[:, 0], groups)
        models[name] = stats

    counts = Counter(missing=0, draw=0, same_result=0, opposite=0)
    margins, initial, paired = [], [], []
    for seed, role in sorted({k[:2] for k in opening}):
        a, b = (seed, role, 1), (seed, role, 2)
        if a not in rows or b not in rows:
            counts["missing"] += 1
            continue
        ya, va = rows[a]
        yb, vb = rows[b]
        if .5 in (ya, yb):
            counts["draw"] += 1
        elif ya == yb:
            counts["same_result"] += 1
        else:
            counts["opposite"] += 1
            paired.append(seed)
            margins.append((ya - yb) * (va - vb))
            initial.append((ya - yb) * (opening[a][1] - opening[b][1]))
    result = dict(rows=len(rows), seeds=len(seeds), pairs=dict(counts), models=models)
    if paired:
        ids, cluster = np.unique(paired, return_inverse=True)
        result["opposite_seeds"] = len(ids)
        margins = np.stack(margins)
        loss = np.logaddexp(0., -margins)
        start = np.logaddexp(0., -np.stack(initial))
        for i, name in enumerate(names):
            m = margins[:, i]
            stats = dict(rank=float((m > 0).mean() + .5 * (m == 0).mean()), loss=float(loss[:, i].mean()),
                         delta_from_opening=paired_gain(loss[:, i] - start[:, i], cluster))
            if i:
                stats["delta_loss"] = paired_gain(loss[:, i] - loss[:, 0], cluster)
            models[name]["opposite"] = stats
    return result


class ValueProbe:
    def __init__(self, models, device="cpu"):
        self.models = models
        self.device = device
        self.seeds = set()
        self.rows = defaultdict(dict)
        self.burn = defaultdict(list)
        self.eots = self.after_burn = 0
        for net, _, _ in models.values():
            c = net.config
            if c.arch_version != 3 or c.history_mode != "none" or auto.eot_mask_settings(c) != (True, 3):
                raise ValueError("Expected V3 inputs with EOT v3 and no sequence history")
            if c.use_deck_context and c.public_history != "public_counts":
                raise ValueError("Expected public_counts for every deck model")
            net.config = replace(c, mask_hand_age=True)
            net.to(device).eval()

    @torch.inference_mode()
    def add(self, game):
        check_cursors(game)
        seed = game["Seed"]
        self.seeds.add(seed)
        opening = game["Turn0Samples"]
        if sorted(s["Seat"] for s in opening) != [1, 2]:
            raise ValueError(f"Expected both openings in seed {seed}")
        eots = game["EotSamples"]
        self.eots += len(eots)
        burned, phases, seen = [], [], Counter()
        for i, sample in enumerate(eots):
            seat = sample["Seat"]
            seen[seat] += 1
            phases.append(seen[seat])
            history, end = game[f"EventsSeat{seat}"], sample["EventCursor"]
            if history[end - 1]["EventType"] == 13:
                # check_cursors 已核定本次结束回合后只能追加爆牌。
                if all(e["EventType"] == 13 for e in history[max(0, end - 256):end]):
                    raise ValueError(f"Public wire lost EOT in seed {seed}")
                burned.append(i)

        self.after_burn += len(burned)
        scores = []
        for name, (net, vocab, decks) in self.models.items():
            # 旧 op=2 只看最后一条。把相同状态额外走一次非 EOT 预处理，和正常行同批比较。
            extra = [] if net.config.use_deck_context else [eots[i] for i in burned]
            sample = dict(game, Steps=[], Turn0Samples=opening + extra)
            args = SimpleNamespace(in_turn_vf_weight=.25, turn0_weight=1.5, decks=decks)
            inputs, _ = auto.trajectory_batch([sample], vocab, self.device, args, config=net.config)
            values = net(inputs[0])["value_logit"].cpu().double()
            if extra:
                p = values.sigmoid()
                self.burn[name].extend((p[burned] - p[-len(extra):]).abs().tolist())
            scores.append(values[:len(eots) + 2].numpy())
        for s, phase, logits in zip(eots + opening, phases + [0, 0], np.stack(scores, axis=1), strict=True):
            if phase in PHASES:
                key = seed, s["Seat"] == game["Seat"], game["Seat"]
                self.rows[phase][key] = auto.outcome(game, s["Seat"]), logits

    def report(self):
        if len(self.rows[0]) != 4 * len(self.seeds):
            raise ValueError("Expected two games and both perspectives per seed")
        phases = {name: summarize(self.rows[n], self.rows[0], self.models) for n, name in PHASES.items()}
        wire = {name: dict(rows=len(d), mean_abs_dp=float(np.mean(sorted(d))), max_abs_dp=max(d))
                for name, d in self.burn.items()}
        return dict(seeds=len(self.seeds), eots=self.eots, mask_hand_age=True, reference=next(iter(self.models)),
                    phases=phases, after_burn=self.after_burn, legacy_op2_after_burn=wire)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline-dirs", type=Path, nargs="+", required=True)
    parser.add_argument("--holdout-seeds", type=Path)
    parser.add_argument("--per-dir", type=int, help="每目录每切分取前 N 个种子的两座位")
    if hasattr(decision_probe, "validation_offsets"):
        parser.add_argument("--data-index", type=Path, help="使用同批索引加速读取")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--model", action="append", required=True, help="NAME=CHECKPOINT，首个模型为差值参照")
    args = parser.parse_args()
    if args.per_dir is not None and args.per_dir < 1:
        parser.error("Expected positive --per-dir")
    results = decision_probe.run(args, lambda models, _: ValueProbe(models, args.device))
    print(json.dumps(results, allow_nan=False, indent=2))
