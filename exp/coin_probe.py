"""固定自博弈 T2 普通后手的同根候选，比较打币即停相对留币或继续用费的回合末估值。

需双座对局、sibling_log=all、q_agg=max、eot_eval=neural、无重排和额外奖励。
legal 是有币可打的根，按实选分为 played 和 not_played。after_play 是实际增费后下一根。
stop 是打币即停，keep 是直接结束，spend 是打币后净耗费再结束。每个模型在相同候选中
各取每类最高分。每根最多 12 个去重终点，缺线不补分，估值差不能解释为实战胜率变化。
--audit 逐根核对实选下标。策略来自当前采集权重的公开前缀重算，原始 logits 未落盘。
分布保留全部合法项，首选只在已访问动作中比较。并列下标全部列出。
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


def route(candidate, after, *, nonspend="other"):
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
    return "spend" if round(10 * sum(e["Delta6"][0] for e in actions)) > 0 else nonspend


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


@torch.inference_mode()
def audit_decision(game, before, step, collector, device, bf16):
    coin, group = before
    prior_lines = {}
    for candidate in group["Candidates"] if group else ():
        if not candidate["IsTerminal"]:
            kind = route(candidate, False, nonspend="no_net_spend")
            prior_lines[kind] = max(prior_lines.get(kind, -np.inf), candidate["VLogit"])
    actions = step["Actions"]
    visited = decision_probe.search_scores(step) or {}
    if not 0 <= step["ChosenIdx"] < len(actions):
        raise ValueError("Invalid selected action after coin")

    def top(values):
        best = max((values[i] for i in visited), default=None)
        return [i for i in visited if values[i] == best]

    q_top = top(step.get("SearchQ"))
    row = dict(seed=game["Seed"], primary_seat=game["Seat"], seat=step["Seat"], cursor=step["EventCursor"],
               mana=[round(10 * x["State"]["Dense128"][76]) for x in (coin, step)],
               before_logits=prior_lines, actions=actions, chosen=step["ChosenIdx"], visits=step.get("SearchVisits"),
               q_logits=[step["SearchQ"][i] if i in visited else None for i in range(len(actions))],
               q_top=q_top, max_q_logit=step["SearchQ"][q_top[0]] if q_top else None)
    if not collector or len(actions) == 1 or not visited:
        return row
    net, vocab, decks = collector
    batch = decision_probe.public_batch(game, [step], net.config, vocab, decks)
    with torch.autocast(device, dtype=torch.bfloat16, enabled=bf16):
        out = decision_probe.predict(net, decision_probe.model_inputs(batch, device))
    z = out["policy_logits"]
    # 与屏蔽手牌年龄的自更新训练一致，用同一次前向的根价值补全未访动作。
    target = auto.completed_q_target(z, batch["act_mask"], torch.tensor([step["SearchQ"]]),
                                     torch.tensor([step["SearchVisits"]]), out["value_logit"])
    return dict(row, recomputed_prior=z[0].softmax(0).tolist(), prior_top=top(z[0].tolist()),
                completed_q_target=target[0].tolist(), target_top=top(target[0].tolist()))


def audit_report(rows):
    groups = defaultdict(Counter)
    transitions = {}
    changes = defaultdict(list)
    for row in rows:
        def is_end(i):
            return row["actions"][i]["ActionType"] == 5

        chosen = row["chosen"]
        forced = len(row["actions"]) == 1
        counts = groups["forced" if forced else "chose_end" if is_end(chosen) else "chose_continue"]
        counts.update(roots=1, ended=int(is_end(chosen)))
        for kind in ("keep", "stop", "spend"):
            counts["before_" + kind] += kind in row["before_logits"]
        counts["before_continue"] += bool({"spend", "no_net_spend"} & row["before_logits"].keys())
        if forced:
            continue
        q_top = row["q_top"]
        counts.update(no_visits=int(not q_top), partial=int(None in row["q_logits"] and bool(q_top)),
                      chosen_unvisited=int(row["q_logits"][chosen] is None), q_tied=int(len(q_top) > 1),
                      chosen_outside_q_top=int(bool(q_top) and chosen not in q_top))
        for label in ("prior", "target"):
            top = row.get(label + "_top")
            if top is None:
                continue
            transitions.setdefault(label, dict(to_end=0, from_end=0, same=0, other_action=0, roots=0, seeds=0))
            counts[label + "_tied"] += len(top) > 1
            if len(top) != 1 or len(q_top) != 1 or row["q_logits"][chosen] is None:
                continue
            pick, = top
            delta = int(is_end(pick)) - int(is_end(chosen))
            move = "to_end" if delta > 0 else "from_end" if delta < 0 else "same" if pick == chosen else "other_action"
            transitions[label][move] += 1
            changes[label].append((row["seed"], delta))
    for label, pairs in changes.items():
        seeds, clusters = np.unique([s for s, _ in pairs], return_inverse=True)
        transitions[label].update(roots=len(pairs), seeds=len(seeds))
        transitions[label]["end_rate_delta"] = paired_gain(np.array([d for _, d in pairs]), clusters)
    return dict(by_choice=groups, changes_from_chosen=transitions, rows=rows)


class CoinProbe:
    def __init__(self, decks, models, device, bf16, *, audit=False):
        self.aya = {name for name, deck in decks.items() if "JAIL_504" in deck.main}
        self.device, self.bf16 = device, bf16
        if any(not net.config.use_deck_context or not net.config.mask_hand_age for net, _, _ in models.values()):
            raise ValueError("Expected public deck context and masked hand age")
        decision_probe.prepare_public_models(models, device)
        self.audit = [] if audit else None
        self.collector = models.get("collector")
        # 单份权重只重算打币后的决策，不重复给回合末打分。
        self.models = {} if audit and "reference" not in models else models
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
        before = None
        for step in game["Steps"]:
            if step["Seat"] != seat or step["Turn"] != 2:
                before = None
                continue
            cursor = step["EventCursor"]
            group = siblings.pop(cursor, None)
            if group and group["RootState"] != step["State"]:
                raise ValueError(f"Different sibling root at seed {game['Seed']}, cursor {cursor}")
            coin = {i for i, a in enumerate(step["Actions"])
                    if a["ActionType"] == 0 and a.get("SourceCardId") == "GAME_005"}
            played = step["ChosenIdx"] in coin
            if coin or before:
                self.root(game, step, group, coin, played, before is not None)
            if before and self.audit is not None:
                self.audit.append(audit_decision(game, before, step, self.collector, self.device, self.bf16))
            before = (step, group) if played and gained_coin(game[f"EventsSeat{seat}"][cursor]) else None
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
        report = dict(games=self.games, consistency={key: errors(d) for key, d in self.diffs.items()}, roots=result)
        if self.audit is not None:
            report["audit"] = audit_report(self.audit)
            if self.collector:
                report["audit"]["policy"] = dict(source="采集权重按公开前缀重算，轨迹未保存原始策略分数", bf16=self.bf16)
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline-dirs", nargs="+", type=Path, required=True)
    parser.add_argument("--validation-only", action="store_true", help="仅取排表中种子能被 10 整除的双座记录")
    parser.add_argument("--audit", action="store_true", help="逐根核对打币后的选择，可单给 --collector 重算策略")
    parser.add_argument("--collector", type=Path, help="生成旁支的采集权重，不填时只统计原记录")
    parser.add_argument("--reference", type=Path, help="只给相同候选重新估值的参照检查点")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--bf16", action="store_true")
    args = parser.parse_args()
    if (args.reference and not args.collector) or (args.collector and not (args.reference or args.audit)):
        parser.error("Use --collector with --reference or --audit")
    decks, plans, seeds = {}, {}, set()
    for path in args.offline_dirs:
        if args.collector:
            auto.check_collector(path, args.collector)
        plan = read_plan(path / "plan.json", decks)
        if seeds.intersection(plan):
            raise ValueError("Repeated seeds")
        seeds.update(plan)
        plans[path] = plan
    specs = [f"{name}={file}" for name, file in (("collector", args.collector), ("reference", args.reference)) if file]
    probe = CoinProbe(decks, decision_probe.load_models(specs, decks), args.device, args.bf16, audit=args.audit)
    for path, plan in plans.items():
        selected = {s for s in plan if not args.validation_only or s % 10 == 0}
        for game in decision_probe.read_selected(path, plan, selected):
            probe.add(game)
    if not probe.games["total"]:
        raise ValueError("No matching games")
    print(json.dumps(probe.report(), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
