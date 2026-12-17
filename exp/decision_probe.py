"""在已校验的双边自博弈分片上诊断公开决策。搜索分数仅作离线分层。"""

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
from functools import cache
import json
import math
from pathlib import Path

import numpy as np
import torch

from check_matchups import offline_rollout_shards, read_shard
from deck_pool import read_holdout, read_plan
from distill_data import data_files
from eval_opponent import paired_gain
from multideck import add_context, deck_tokens, public_kind, require_public_rewind
import train_autostone as auto


SEGMENTS = ("face_attack", "observed_finish", "search_cap", "pass_with_mana", "coin", "search_gap",
            "observed_clear", "observed_win_chain", "observed_combo_setup", "observed_three_cards",
            "played_next_turn", "observed_hold")


@cache
def combo_cards():
    from card_semantics import CATALOG

    data = json.loads(CATALOG.read_text(encoding="utf-8"))
    return {c["id"] for c in data["cards"] + data["overlay"]["cards"]
            if not c.get("snapshot") and dict(c["tags"]).get(220)}  # GameTag.COMBO


def sequence_sets(game):
    """事后定位决策，绝不向 public_batch 加入后续状态。标签只描述轨迹，不推断唯一正解。"""
    steps = game["Steps"]
    turns = defaultdict(list)
    for i, s in enumerate(steps):
        if type(s["ChosenIdx"]) is not int or not 0 <= s["ChosenIdx"] < len(s["Actions"]):
            raise ValueError("Invalid chosen action")
        turns[s["Seat"], s["Turn"]].append(i)

    labels, following = defaultdict(dict), {}
    for (seat, turn), indices in reversed(turns.items()):
        played = []
        empty = False
        for i in reversed(indices):
            s = steps[i]
            chosen = s["ChosenIdx"]
            action = s["Actions"][chosen]
            if action["ActionType"] == 0 and action.get("SourceCardId"):
                played.append((i, action["SourceCardId"]))
            enemy = sum(t["Zone"] == 5 and not t["Attrs"][6] for t in s["State"]["Tokens"])
            if enemy >= 3 and empty and len(s["Actions"]) >= 8:
                labels[i]["observed_clear"] = {chosen}
            empty |= enemy == 0
            if seat == game["Winner"] and turn == game["Turns"] and i != indices[-1]:
                labels[i]["observed_win_chain"] = {chosen}
        cards = {card for _, card in played}
        if len(cards) >= 3:
            i = played[-1][0]
            labels[i]["observed_three_cards"] = {steps[i]["ChosenIdx"]}
        if len(played) >= 2 and any(card in combo_cards() for _, card in played[:-1]):
            i = played[-1][0]
            labels[i]["observed_combo_setup"] = {steps[i]["ChosenIdx"]}

        # 只比较牌名。同名副本、抽到或重新生成的牌可能无法区分。
        i = indices[-1]
        actions = steps[i]["Actions"]
        if actions[steps[i]["ChosenIdx"]]["ActionType"] == 5:
            later = following.get(seat, set()) - cards
            labels[i]["played_next_turn"] = {j for j, a in enumerate(actions)
                                            if a["ActionType"] == 0 and a.get("SourceCardId") in later}
            # 同一个状态也记录实选结束回合的概率，区别于立即打出那张牌或改做其他行动。
            if labels[i]["played_next_turn"]:
                labels[i]["observed_hold"] = {steps[i]["ChosenIdx"]}
        following[seat] = cards
    return labels


def public_sets(step):
    state = step["State"]
    tokens = state["Tokens"]
    heroes = {t["Zone"]: t["Attrs"] for t in tokens if t["Zone"] in (1, 2)}
    mana = round(10 * heroes[1][11])
    hp = round(10 * state["Dense128"][3])
    exposed = hp > 0 and not heroes[2][5] and not heroes[2][17]  # 排除免疫和奥秘
    face, end, coin = set(), set(), set()
    affordable = False
    for i, action in enumerate(step["Actions"]):
        kind, pointer = action["ActionType"], action["SourceTokenIdx"]
        if kind == 5:
            end.add(i)
        if kind == 0 and action.get("SourceCardId") == "GAME_005":
            coin.add(i)
        if not 1 <= pointer <= len(tokens):
            continue
        # 动作指针从 1 开始，0 和 -1 都不能当作列表下标。
        source = tokens[pointer - 1]
        if kind == 0 and source["Zone"] == 3:
            affordable |= 0 < round(10 * source["Attrs"][0]) <= mana
        if exposed and action["TargetIsEnemyHero"] and (kind, source["Zone"]) in ((1, 4), (2, 1)):
            if round(10 * source["Attrs"][0 if kind == 1 else 3]) >= hp:
                face.add(i)
    return dict(face_attack=face, pass_with_mana=end if mana >= 2 and affordable else set(), coin=coin)


def search_scores(step):
    q, visits = step.get("SearchQ"), step.get("SearchVisits")
    if q is None and visits is None:
        return None
    if (q is None or visits is None or len(q) != len(step["Actions"]) or len(visits) != len(q)
            or any(type(n) is not int or n < 0 for n in visits) or not all(-12 <= v <= 12 for v in q)):
        raise ValueError("Invalid search scores or visits")
    return {i: 1 / (1 + math.exp(-v)) for i, v in enumerate(q) if visits[i]}


def select(game, coverage, *, sequences=False):
    seen = set()
    labels = sequence_sets(game) if sequences else {}
    for i, step in enumerate(game["Steps"]):
        actions, chosen = step["Actions"], step["ChosenIdx"]
        if type(chosen) is not int or not 0 <= chosen < len(actions):
            raise ValueError("Invalid chosen action")
        if len(actions) == 1:
            coverage["forced"] += 1
            continue
        coverage["multi"] += 1
        sets = public_sets(step)
        sets.update(labels.get(i, {}))
        scores = search_scores(step)
        if scores is None:
            coverage["no_search"] += 1
        elif not scores:
            coverage["zero_visits"] += 1
        else:
            coverage["one_visited" if len(scores) == 1 else "two_or_more_visited"] += 1
            sets["search_cap"] = {j for j in scores if step["SearchQ"][j] == 12}
            top = sorted(scores, key=scores.get, reverse=True)
            if len(top) >= 2 and scores[top[0]] - scores[top[1]] >= .20:
                sets["search_gap"] = {top[0]}
        if (i == len(game["Steps"]) - 1 and step["Seat"] == game["Winner"] and step["Turn"] == game["Turns"]
                and actions[chosen]["ActionType"] in (1, 2) and actions[chosen]["TargetIsEnemyHero"]):
            sets["observed_finish"] = {chosen}
        # 每个专项每人每回合只取第一次，防止同一条长行动链重复计权。
        picked = {}
        for name, indices in sets.items():
            key = step["Seat"], step["Turn"], name
            if indices and len(indices) < len(actions) and key not in seen:
                picked[name] = indices
                seen.add(key)
        if picked:
            yield i, step, picked, scores


def public_batch(game, samples, config, vocab, decks):
    """只打包开局或行动前状态。与标准训练器的 V3 输入逐项对照。"""
    if config.history_mode != "none" or config.arch_version != 3:
        raise ValueError("Expected a V3 checkpoint with history_mode=none")
    strip, _ = auto.eot_mask_tag_ids(vocab, config)
    rows, histories = [], []
    verified = None
    for sample in samples:
        row = auto.encode_state(sample, vocab, actions="Actions" in sample, privileged=False, config=config)
        row = auto.strip_global_dead_tags_row(row, strip, version=config.eot_mask_version)
        if config.use_deck_context:
            seat = sample["Seat"]
            row["start_cards"] = decks[game["Primary" if seat == game["Seat"] else "Opponent"]]
            cursor = sample.get("EventCursor", 0)
            events = game[f"EventsSeat{seat}"]
            if type(cursor) is not int or not 0 <= cursor <= len(events):
                raise ValueError("Invalid event cursor")
            prefix = events[:cursor]
            if config.public_history != "counts" and any(
                    public_kind(e["EventType"]) and e["Turn"] > sample["State"]["Turn"] for e in prefix):
                if verified is None:
                    verified = require_public_rewind(game, config.public_history)
                if id(sample) not in verified:
                    raise ValueError("Future public event before cursor of unverified sample")
            meta = [(e["EventType"], int(e["IsOwn"]), 0, 0, max(0, min(63, e["Turn"]))) for e in prefix]
            histories.append(torch.tensor(meta, dtype=torch.long).reshape(-1, 5))
        rows.append(row)
    batch = auto.pack_states(rows, "cpu", config=config)
    if histories:
        history = dict(ev_meta=torch.nn.utils.rnn.pad_sequence(histories, batch_first=True))
        add_context((batch, history, torch.arange(len(rows)), torch.tensor(list(map(len, histories)))), rows,
                    public_history=config.public_history)
    return batch


def model_inputs(batch, device):
    return {k: v.to(device) for k, v in batch.items()} if device != "cpu" else batch


def prepare_public_models(models, device):
    for net, _, _ in models.values():
        c = net.config
        if c.arch_version != 3 or c.history_mode != "none" or auto.eot_mask_settings(c) != (True, 3):
            raise ValueError("Expected V3 inputs with EOT v3 and no sequence history")
        if c.use_deck_context and c.public_history not in ("public_counts", "recent", "turns", "decay"):
            raise ValueError("Expected deck_v2 history: public_counts, recent, turns or decay")
        net.config = replace(c, mask_hand_age=True)
        net.to(device).eval()


def predict(model, inputs):
    out = model(inputs)
    return {k: out[k].cpu() for k in ("policy_logits", "value_logit")}


class Probe:
    def __init__(self, models, device="cpu", *, reference=None):
        self.models = models
        self.device = device
        self.reference = reference
        if reference is not None:
            if reference not in models or len(models) < 2:
                raise ValueError("Expected a named reference and at least one other model")
            prepare_public_models(models, device)
        else:
            for model, _, _ in models.values():
                model.to(device)
        self.seeds = set()
        self.coverage = Counter(games=0, forced=0, multi=0, no_search=0, zero_visits=0, one_visited=0,
                                two_or_more_visited=0, post_mulligan=0, opening_draw=0, missing_openings=0)
        self.openings = []
        self.results = defaultdict(list)
        self.examples = {}

    @torch.inference_mode()
    def add(self, game):
        self.seeds.add(game["Seed"])
        self.coverage["games"] += 1
        picks = list(select(game, self.coverage, sequences=True))
        openings = game.get("Turn0Samples") or []
        if len({s["Seat"] for s in openings} & {1, 2}) != len(openings):
            raise ValueError("Invalid opening seats")
        self.coverage["missing_openings"] += 2 - len(openings)
        samples = [step for _, step, _, _ in picks] + openings
        if not samples:
            return
        outputs = {}
        for name, (model, vocab, decks) in self.models.items():
            inputs = public_batch(game, samples, model.config, vocab, decks)
            outputs[name] = predict(model, model_inputs(inputs, self.device))
        for i, opening in enumerate(openings, len(picks)):
            self.coverage["post_mulligan"] += 1
            if game["Winner"] == 0:
                self.coverage["opening_draw"] += 1
                continue
            values = {name: float(out["value_logit"][i].sigmoid()) for name, out in outputs.items()}
            cheap = any(t["Zone"] == 3 and t["CardId"] != "GAME_005" and round(t["Attrs"][0] * 10) <= 2
                        for t in opening["State"]["Tokens"])
            self.openings.append((int(opening["Seat"] == game["Winner"]), values, cheap))
        for i, (step_index, step, sets, scores) in enumerate(picks):
            probs = {name: out["policy_logits"][i, :len(step["Actions"])].softmax(0).numpy()
                     for name, out in outputs.items()}
            ended = game["Winner"] == step["Seat"] and game["Turns"] == step["Turn"]
            for group, target in sets.items():
                predictions = {}
                for name, p in probs.items():
                    top = int(p.argmax())
                    gap = max(scores.values()) - scores[top] if scores and top in scores else None
                    predictions[name] = (top in target, float(p[list(target)].sum()), gap)
                self.results[group].append((game["Seed"], step["ChosenIdx"] in target, ended, predictions))
                self.examples.setdefault(group, dict(seed=game["Seed"], primary_seat=game["Seat"], step=step_index,
                                                      seat=step["Seat"], turn=step["Turn"], indices=sorted(target)))

    def report(self):
        opening = dict(mulligan_choice_labels=0)
        for bucket, flag in (("all", None), ("cost_at_most_two", True), ("no_low_cost", False)):
            samples = [(y, pred) for y, pred, cheap in self.openings if flag is None or flag == cheap]
            labels = np.array([y for y, _ in samples])
            summary = dict(decisive=len(labels), wins=int(labels.sum()), models={})
            for name in self.models:
                p = np.array([row[name] for _, row in samples])
                summary["models"][name] = dict(auc=auto.binary_auc(labels, p) if len(set(labels)) == 2 else None,
                                               brier=float(np.mean((p - labels)**2)) if len(labels) else None)
            opening[bucket] = summary
        segments = {}
        for group in SEGMENTS:
            rows = self.results[group]
            if not rows:
                segments[group] = dict(rows=0)
                continue
            result = dict(rows=len(rows), seeds=len({r[0] for r in rows}), recorded_in_set=sum(r[1] for r in rows),
                          won_on_turn=sum(r[2] for r in rows), example=self.examples[group], models={})
            for name in self.models:
                hits, mass, gaps = zip(*(r[3][name] for r in rows))
                visited = [g for g in gaps if g is not None]
                result["models"][name] = dict(top_in_set=sum(hits), mean_mass=float(np.mean(mass)),
                                              top_visited=len(visited),
                                              visited_gap=float(np.mean(visited)) if visited else None)
            if self.reference is not None:
                _, cluster = np.unique([r[0] for r in rows], return_inverse=True)
                result["paired"] = {}
                for name in self.models:
                    if name == self.reference:
                        continue
                    diff = np.array([[float(pred[name][i]) - pred[self.reference][i] for i in (0, 1)]
                                     for _, _, _, pred in rows])
                    result["paired"][name] = dict(top_rate=paired_gain(diff[:, 0], cluster),
                                                  mass=paired_gain(diff[:, 1], cluster))
            segments[group] = result
        report = dict(seeds=len(self.seeds), coverage=dict(self.coverage), opening=opening, segments=segments)
        if self.reference is not None:
            report.update(reference=self.reference, mask_hand_age=True)
        return report


def load_models(specs, decks):
    models = {}
    for spec in specs:
        name, _, file = spec.partition("=")
        if not name or not file or name in models:
            raise ValueError("Expected unique NAME=CHECKPOINT")
        model, vocab = auto.load_checkpoint(file, "cpu")
        tokens = {key: deck_tokens(d, vocab) for key, d in decks.items()} if model.config.use_deck_context else {}
        models[name] = model.eval(), vocab, tokens
    return models


def validation_offsets(path, directories, held):
    # 只取物理偏移。切分由排表重算，模型输入不复用索引内的训练统计。
    data = torch.load(path, map_location="cpu", weights_only=True)
    shards, files = data_files(directories)
    if data["source"]["files"] != files or data["source"]["held"] != sorted(held):
        raise ValueError("Shards, plans or holdout changed; use a fresh data index")
    offsets = defaultdict(list)
    for split in data["splits"][1:]:
        for i, offset, seed in split:
            offsets[shards[i]].append((offset, seed))
    return offsets


def read_selected(directory, plan, selected, *, partial=False, offsets=None):
    """只读已校验分片。抽样可在目标对局全部读完后跳过余下分片。"""
    def games(path):
        if offsets is None:
            yield from map(json.loads, read_shard(path))
            return
        for offset, seed in sorted(offsets[path.resolve()]):
            if seed in selected:
                game, = auto.load_indexed_games([auto.OfflineGame(path, offset, seed, None)])
                if game["Seed"] != seed:
                    raise ValueError(f"Unexpected indexed seed at {path}:{offset}")
                yield game

    seen = set()
    for path in offline_rollout_shards(directory):
        if not path.name.startswith("rollout-"):
            continue
        for game in games(path):
            s, seat = game["Seed"], game["Seat"]
            if s not in selected:
                continue
            if (seat not in (1, 2) or (s, seat) in seen or game["GroupId"] != 0 or game.get("Error")
                    or game["Winner"] not in (0, 1, 2) or (game["Primary"], game["Opponent"]) != plan[s]
                    or {step["Seat"] for step in game["Steps"]} != {1, 2}):
                raise ValueError(f"Invalid two-sided rollout {s}/{seat}")
            seen.add((s, seat))
            yield game
        if partial and len(seen) == 2 * len(selected):
            break
    if len(seen) != 2 * len(selected):
        raise ValueError(f"Missing games in {directory}")


def add_holdout_options(parser):
    parser.add_argument("--holdout-seeds", type=Path, help="额外报告留出种子，并将它们排除出常规验证")
    parser.add_argument("--defer-holdout", action="store_true", help="选模时排除留出种子，只计算普通验证")


def run(args, probe_type=None):
    held = read_holdout(args.holdout_seeds)
    defer = getattr(args, "defer_holdout", False)
    if defer and not held:
        raise ValueError("--defer-holdout requires --holdout-seeds")
    decks, plans, seeds = {}, {}, set()
    for path in args.offline_dirs:
        if getattr(args, "collector", None) is not None:
            auto.check_collector(path, args.collector)
        plan = read_plan(path / "plan.json", decks)
        if seeds.intersection(plan):
            raise ValueError("Overlapping seed ranges")
        seeds.update(plan)
        plans[path] = plan
    if held - seeds:
        raise ValueError("Missing held-out seeds")
    offsets = validation_offsets(args.data_index, args.offline_dirs, held) if getattr(args, "data_index", None) else None
    models = load_models(args.model, decks)
    def create():
        if probe_type is not None:
            return probe_type(models, decks)
        return Probe(models, getattr(args, "device", "cpu"), reference=getattr(args, "reference", None))

    probes = dict(validation=create())
    if held and not defer:
        probes["holdout"] = create()
    for directory, plan in plans.items():
        selected = {}
        for name in probes:
            split = (held.intersection(plan) if name == "holdout" else {s for s in plan if s not in held and not s % 10})
            selected.update(dict.fromkeys(sorted(split)[:args.per_dir], name))
        for game in read_selected(directory, plan, selected, partial=args.per_dir is not None, offsets=offsets):
            probes[selected[game["Seed"]]].add(game)
    if any(not probe.seeds for probe in probes.values()):
        raise ValueError("Empty split")
    return {name: probe.report() for name, probe in probes.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="模型前向设备，分组统计使用 CPU")
    parser.add_argument("--offline-dirs", type=Path, nargs="+", required=True)
    parser.add_argument("--data-index", type=Path, help="复用同批训练索引，按偏移只解压所选对局")
    add_holdout_options(parser)
    parser.add_argument("--per-dir", type=int, help="已校验分片，每目录每个集合取前 N 个种子的两座位")
    parser.add_argument("--model", action="append", default=[], help="NAME=CHECKPOINT，可重复。省略时只统计轨迹")
    parser.add_argument("--reference", help="以指定模型为参照，统一屏蔽手牌年龄，按种子配对比较专项首选和概率")
    args = parser.parse_args()
    if args.per_dir is not None and args.per_dir < 1:
        parser.error("Expected positive --per-dir")
    print(json.dumps(run(args), ensure_ascii=False, allow_nan=False, indent=2))
