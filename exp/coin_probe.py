"""固定自博弈 T2 普通后手的同根候选，比较打币即停相对留币或继续用费的回合末估值。

需双座对局、sibling_log=all、q_agg=max、eot_eval=neural、无重排和额外奖励。
legal 是有币可打的根，按实选分为 played 和 not_played。after_play 是实际增费后下一根。
stop 是打币即停，keep 是直接结束，spend 是打币后净耗费再结束。每个模型在相同候选中
各取每类最高分。每根最多 12 个去重终点，缺线不补分，估值差不能解释为实战胜率变化。
"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
import torch

import decision_probe
from decision_probe_causality import check_cursors
from deck_pool import read_plan
from eval_opponent import paired_gain
import train_autostone as auto


def gained_coin(event):
    # 这里的法力差是 (动作前 - 动作后) / 10，不能区分临时水晶或其他施法收益。
    return (event["EventType"] == 1 and event["SourceCardId"] == "GAME_005"
            and event["Delta6"][0] < 0)


def route(candidate, after):
    events = candidate["DeltaEvents"]
    if any(e["Turn"] > candidate["EotState"]["Turn"] for e in events):
        raise ValueError("Future sibling event")
    moves = [e for e in events if e["EventType"] != 13]  # 爆牌没有对应的行动
    if not moves or moves[-1]["EventType"] != 6:
        return "other"
    if (any(e["Turn"] != 2 or not e["IsOwn"] for e in moves)
            or any(e["EventType"] == 6 for e in moves[:-1])):
        raise ValueError("Invalid T2 sibling path")
    actions = moves[:-1]
    if not after:
        if not actions:
            return "keep"
        if not gained_coin(actions[0]):
            return "other"
        actions = actions[1:]
    if not actions:
        return "stop"
    return "spend" if round(10 * sum(e["Delta6"][0] for e in actions)) > 0 else "other"


def errors(values):
    diff = np.abs(values)
    return dict(rows=len(diff), equal=int((diff == 0).sum()), mean_abs=float(diff.mean()),
                p95_abs=float(np.percentile(diff, 95)), max_abs=float(diff.max()))


def summarize(rows, names):
    seeds, clusters = np.unique([seed for seed, _ in rows], return_inverse=True)
    gaps = np.stack([gap for _, gap in rows], axis=1)
    report = dict(roots=len(rows), seeds=len(seeds))
    for name, gap in zip(names, gaps, strict=True):
        report[name] = dict(**paired_gain(gap, clusters), stop_higher=int((gap > 0).sum()),
                            tied=int((gap == 0).sum()))
    if len(gaps) == 3:
        recorded, collector, reference = gaps
        report["collector_minus_reference"] = paired_gain(collector - reference, clusters)
        for name, other in (("recorded", recorded), ("reference", reference)):
            report["collector_vs_" + name] = dict(
                to_stop=int(((collector > 0) & (other < 0)).sum()),
                from_stop=int(((collector < 0) & (other > 0)).sum()),
                tie_changed=int(((collector == 0) != (other == 0)).sum()))
    return report


class CoinProbe:
    def __init__(self, decks, models, device, bf16):
        self.aya = {name for name, deck in decks.items() if "JAIL_504" in deck.main}
        self.models, self.device, self.bf16 = models, device, bf16
        if any(not net.config.use_deck_context or not net.config.mask_hand_age for net, _, _ in models.values()):
            raise ValueError("Expected public deck context and masked hand age")
        decision_probe.prepare_public_models(models, device)
        self.games = Counter(ordinary=0, excluded_aya=0, forced_aya=0, both_aya=0)
        self.coverage = defaultdict(Counter)
        self.pairs = defaultdict(list)
        self.diffs = defaultdict(list)

    def add(self, game):
        self.games["total"] += 1
        aya = sum(game[role] in self.aya for role in ("Primary", "Opponent"))
        if aya:
            self.games["excluded_aya"] += 1
            self.games["forced_aya" if aya == 1 else "both_aya"] += 1
            return
        check_cursors(game)
        first = {s["Seat"]: s["State"]["Dense128"][33] for s in game["Turn0Samples"]}
        if set(first) != {1, 2} or set(first.values()) != {0, 1}:
            raise ValueError("Invalid opening initiative")
        seat = next(s for s in first if first[s] == 0)
        self.games["ordinary"] += 1
        self.games["no_sibling_log"] += not game.get("SiblingGroups")
        siblings = {}
        for group in game.get("SiblingGroups") or ():
            if group["Seat"] == seat and group["Turn"] == 2:
                cursor = group["RootEventCursor"]
                if cursor in siblings:
                    raise ValueError("Duplicate sibling cursor")
                siblings[cursor] = group
        after = False
        for step in game["Steps"]:
            if step["Seat"] != seat or step["Turn"] != 2:
                after = False
                continue
            cursor = step["EventCursor"]
            group = siblings.pop(cursor, None)
            if group and group["RootState"] != step["State"]:
                raise ValueError(f"Different sibling root at seed {game['Seed']}, cursor {cursor}")
            coin = {i for i, a in enumerate(step["Actions"])
                    if a["ActionType"] == 0 and a.get("SourceCardId") == "GAME_005"}
            played = step["ChosenIdx"] in coin
            if coin or after:
                self.root(game, step, group, coin, played, after)
            after = played and gained_coin(game[f"EventsSeat{seat}"][cursor])
        if siblings:
            raise ValueError("Unmatched T2 sibling cursor")

    @torch.inference_mode()
    def root(self, game, step, group, coin, played, after):
        candidates = group["Candidates"] if group else []
        kept = [c for c in candidates if not c["IsTerminal"]]
        phases = {}
        if coin:
            phases["legal"] = ["legal", "played" if played else "not_played"]
        if after:
            phases["after_play"] = ["after_play"]
        routes = {key: np.array([route(c, key == "after_play") for c in kept], dtype=str) for key in phases}
        logits = [np.array([c["VLogit"] for c in kept])]
        if kept:
            q = np.array([c["SearchQ"] for c in kept])
            self.diffs["q_minus_v"].extend(q - logits[0])
            # 根的 SearchQ 是整条线最优值，可能来自不同续招。只比较保留下来的全根最大值。
            scores = decision_probe.search_scores(step)
            if scores and len(kept) == len(candidates):
                self.diffs["root_max_q"].append(max(step["SearchQ"][i] for i in scores) - q.max().clip(-12, 12))
            for net, vocab, decks in self.models.values():
                seat = step["Seat"]
                branch = auto.DeltaGroup(group["RootState"], game[f"EventsSeat{seat}"], step["EventCursor"],
                                         [(c["EotState"], c["DeltaEvents"], c["SearchQ"]) for c in kept],
                                         start_cards=auto.starting_cards(game, seat, decks))
                batch, *_ = auto.pack_delta_groups([branch], vocab, self.device, net.config)
                with torch.autocast(self.device, dtype=torch.bfloat16, enabled=self.bf16):
                    logits.append(net(batch)["value_logit"][1:].cpu().double().numpy())
        logits = np.stack(logits)
        if not np.isfinite(logits).all():
            raise ValueError("Nonfinite EOT score")
        prob = np.exp(-np.logaddexp(0., -logits))
        if self.models and kept:
            self.diffs["collector_minus_recorded_logit"].extend(logits[1] - logits[0])
            self.diffs["collector_minus_recorded_prob"].extend(prob[1] - prob[0])
        for key, names in phases.items():
            kinds = routes[key]
            best = {k: prob[:, kinds == k].max(axis=1) for k in ("stop", "keep", "spend") if k in kinds}
            for name in names:
                counts = self.coverage[name]
                counts.update(roots=1, forced=int(len(step["Actions"]) == 1), missing=int(not group),
                              chose_end=int(step["Actions"][step["ChosenIdx"]]["ActionType"] == 5),
                              at_cap=int(len(candidates) == 12), candidates=len(candidates),
                              terminal=len(candidates) - len(kept), other=int((kinds == "other").sum()),
                              all_three=int(len(best) == 3))
                for kind in ("stop", "keep", "spend"):
                    counts[kind] += kind in best
                for alt in ("keep", "spend"):
                    if "stop" in best and alt in best:
                        self.pairs[name, alt].append((game["Seed"], best["stop"] - best[alt]))

    def report(self):
        result = {}
        for name, counts in self.coverage.items():
            result[name] = dict(coverage=counts.copy())
            for alt in (("spend",) if name == "after_play" else ("keep", "spend")):
                rows = self.pairs[name, alt]
                result[name]["coverage"][f"missing_stop_vs_{alt}_rate"] = (counts["roots"] - len(rows)) / counts["roots"]
                if rows:
                    result[name]["stop_minus_" + alt] = summarize(rows, ("recorded", *self.models))
        return dict(games=self.games, consistency={key: errors(d) for key, d in self.diffs.items()}, roots=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline-dirs", nargs="+", type=Path, required=True)
    parser.add_argument("--validation-only", action="store_true", help="仅取排表中种子能被 10 整除的双座记录")
    parser.add_argument("--collector", type=Path, help="生成旁支的检查点，不填两份权重时只统计原记录")
    parser.add_argument("--reference", type=Path, help="只给相同候选重新估值的参照检查点")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--bf16", action="store_true")
    args = parser.parse_args()
    if bool(args.collector) != bool(args.reference):
        parser.error("Supply both --collector and --reference or neither")
    decks, plans, seeds = {}, {}, set()
    for path in args.offline_dirs:
        if args.collector:
            auto.check_collector(path, args.collector)
        plan = read_plan(path / "plan.json", decks)
        if seeds.intersection(plan):
            raise ValueError("Repeated seeds")
        seeds.update(plan)
        plans[path] = plan
    specs = [f"collector={args.collector}", f"reference={args.reference}"] if args.collector else []
    probe = CoinProbe(decks, decision_probe.load_models(specs, decks), args.device, args.bf16)
    for path, plan in plans.items():
        selected = {s for s in plan if not args.validation_only or s % 10 == 0}
        for game in decision_probe.read_selected(path, plan, selected):
            probe.add(game)
    if not probe.games["total"]:
        raise ValueError("No matching games")
    print(json.dumps(probe.report(), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
