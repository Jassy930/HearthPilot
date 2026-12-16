"""按种子、持牌方向及训练集重叠程度复核全量四局配对评测。"""
import argparse
from collections import Counter, defaultdict
import csv
from itertools import chain
import json
import math
from pathlib import Path
from statistics import NormalDist
from typing import NamedTuple

from deck_pool import read_holdout, read_plan, read_plans, similar_groups


def training_pairs(paths, decks, eval_pairs, held=frozenset(), *, directory=None):
    external = {d for d in decks if d.rsplit(" #", 1)[0] == "unclassified"}
    pairs = read_plans(paths, decks, eval_pairs)
    if held - pairs.keys():
        raise ValueError("Held-out seeds missing from training plans")
    train = {s: pair for s, pair in pairs.items() if s % 10 and s not in held}
    if not train:
        raise ValueError("No training pairs")
    if directory and external:
        groups = similar_groups(decks)
        unseen = {groups[d] for d in external}
        expected = full_population(paths)
        if len(unseen) != len(external) or unseen & {groups[d] for d in expected}:
            raise ValueError("Expected independent evaluation groups outside the training pool")
        if population(directory) != expected:
            raise ValueError("Independent duels must use the full training population")
    return train


def exposure(train, keys):
    # 自博弈包含两个视角，两套牌交换顺序仍属同一对。
    individual = {keys[d] for d in chain.from_iterable(train.values())}
    pairs = {frozenset((keys[a], keys[b])) for a, b in train.values()}

    def classify(a, b):
        if keys[a] not in individual or keys[b] not in individual:
            return "unseen_deck"
        return "seen_pair" if frozenset((keys[a], keys[b])) in pairs else "new_pair"

    return classify, individual, len(pairs)


class Cell:
    def __init__(self):
        self.seeds = defaultdict(int)
        self.games_by_seed = Counter()
        self.games = self.draws = 0

    def add(self, seed, winner, candidate):
        self.seeds[seed] += int(winner == candidate)
        self.games_by_seed[seed] += 1
        self.draws += winner == 0
        self.games += 1

    def report(self):
        n, wins = len(self.seeds), sum(self.seeds.values())
        rate = wins / self.games
        ci = None
        if n > 1:
            # 同职业或同流派对局贡献四局，其余贡献两局。按实际局数算每个种子的残差。
            per_seed = self.games / n
            ss = sum(((w - self.games_by_seed[s] * rate) / per_seed) ** 2 for s, w in self.seeds.items())
            half = NormalDist().inv_cdf(0.975) * math.sqrt(ss / (n - 1) / n)
            ci = [max(0., rate - half), min(1., rate + half)]
        return dict(seeds=n, games=self.games, wins=wins, draws=self.draws, losses=self.games - wins - self.draws,
                    winrate=rate, ci95=ci)


def rewind_transition(times, i):
    # 重来可以撤销一次换回合。旧记录没有动作名，只接受同座 T → T+1 选重来 → T。
    if i < 2:
        return False
    before, answer, after = times[i - 2:i + 1]
    return (before["Turn"] == after["Turn"] == answer["Turn"] - 1 and after["Turn"] > 0
            and before.get("Seat") == answer.get("Seat") == after.get("Seat") in (1, 2)
            and answer.get("LegalCount") == 2 and answer.get("LegalIndex") == 0)


def timed_result(record, candidate, budget, turns, decisions, rewinds=None):
    # 同回合内的多次选择共用时限。换牌记作第 0 回合，双方各有自己的钟。
    times = record.get("DecisionTimes")
    if not times:
        raise ValueError("Missing both players' decision times")
    replay = "LegalIndex" in times[0]
    fallbacks = record.get("GumbelFallbacks", [])
    if (not isinstance(fallbacks, list)
            or any(type(i) is not int or not 0 <= i < len(times) or not times[i]["Turn"]
                   or times[i].get("LegalCount") == 1 for i in fallbacks)
            or fallbacks != sorted(set(fallbacks))):
        raise ValueError("Invalid Gumbel fallback indices")
    elapsed, pending_stops = Counter(), Counter()
    timeout = previous = 0
    steps = [0, 0, 0]
    last_turn, period = [0, 0, 0], [0, 0, 0]
    for i, sample in enumerate(times):
        if ("LegalIndex" in sample) != replay or ("LegalCount" in sample) != replay:
            raise ValueError("Incomplete duel action trace")
        if replay and (type(sample["LegalIndex"]) is not int or type(sample["LegalCount"]) is not int
                       or not 0 <= sample["LegalIndex"] < sample["LegalCount"]):
            raise ValueError("Invalid duel action index")
        seat, turn, ms = sample["Seat"], sample["Turn"], sample["Ms"]
        if (type(seat) is not int or seat not in (1, 2) or type(turn) is not int
                or not 0 <= turn <= record["Turns"] + 1 or type(ms) not in (float, int)
                or not math.isfinite(ms) or ms < 0):
            raise ValueError("Invalid decision time")
        if turn < previous:
            if not rewind_transition(times, i):
                raise ValueError("Invalid decision time")
            if rewinds is not None:
                rewinds.append(dict(seed=record["Seed"], seat=record["Seat"], candidate=candidate,
                                    decision_index=i - 1, restored_turn=turn))
        previous = turn
        stopped = sample.get("StoppedForTime", False)
        if type(stopped) is not bool or (stopped and (not turn or not record.get("ScheduledTurnMs"))):
            raise ValueError("Invalid search time stop")
        if turn == 0 and (seat, 0) in elapsed:
            raise ValueError("Incomplete or repeated mulligan timing")
        cost = decisions["candidate" if seat == candidate else "baseline"]
        if turn > 0:
            steps[seat] += 1
            cost["count"] += 1
            cost["stopped"] += stopped
            if i in fallbacks:
                cost["gumbel_fallbacks"] += 1
                cost["gumbel_fallbacks_with_stop"] += stopped
            cost["ms"] += ms
        # 与 AutoStoneWorker 的 timedTurn 一致，回到同号回合时本座的计时重新开始。
        if turn != last_turn[seat]:
            last_turn[seat] = turn
            period[seat] += 1
        clock = seat, period[seat]
        before = elapsed[clock]
        after = before + ms
        elapsed[clock] = after
        if stopped:
            # 只知道整次决策的区间，跨线时无法定位内部停搜检查发生在时限哪侧。
            if before > budget:
                cost[seat, "started_over_budget"] += 1
            elif after > budget:
                cost[seat, "crossed_budget"] += 1
            else:
                cost[seat, "ended_within_budget"] += 1
            if timeout:
                key = "after_own_first_timeout" if timeout == seat else "after_opponent_first_timeout"
                cost[seat, key] += 1
            elif after > budget:
                cost[seat, "at_first_timeout"] += 1
            else:
                pending_stops[clock] += 1
        if not timeout and after > budget:
            timeout = seat
            cost[seat, "first_timeouts"] += 1
            if clock in pending_stops:
                cost[seat, "first_timeouts_with_prior_stop"] += 1
    # 逐次倒退已核对重来证据。若恢复后当回合结算，临时的选择回合会比终局大一。
    if previous > record["Turns"]:
        raise ValueError("Invalid decision time")
    primary = record["Seat"]
    if steps[primary] != record["Steps"] or (1, 0) not in elapsed or (2, 0) not in elapsed:
        raise ValueError("Incomplete decision times")
    if "OpponentSteps" in record:
        if type(record["OpponentSteps"]) is not int or steps[3 - primary] != record["OpponentSteps"]:
            raise ValueError("Incomplete opponent decision times")
    for (seat, _), ms in elapsed.items():
        turns["candidate" if seat == candidate else "baseline"].append(ms)
    for (seat, _), count in pending_stops.items():
        role = "candidate" if seat == candidate else "baseline"
        decisions[role][seat, "before_first_timeout" if timeout else "no_timeout"] += count
    return timeout


def search_stop_timing(cost):
    fields = ("ended_within_budget", "crossed_budget", "started_over_budget",
              "no_timeout", "before_first_timeout", "at_first_timeout",
              "after_own_first_timeout", "after_opponent_first_timeout",
              "first_timeouts", "first_timeouts_with_prior_stop")
    seats = {str(s): {key: cost[s, key] for key in fields} for s in (1, 2)}
    return {key: cost[1, key] + cost[2, key] for key in fields} | {"by_seat": seats}


def paired_rates(current, reference):
    """两次完整四局配对在同一批种子上的胜率差，和局均不记胜。"""
    if not current or current.keys() != reference.keys():
        raise ValueError("Different evaluation seeds")
    diff = [(wins - reference[seed]) / 4 for seed, wins in current.items()]
    n = len(diff)
    mean = sum(diff) / n
    ci = None
    if n > 1:
        ss = sum((d - mean) ** 2 for d in diff)
        half = NormalDist().inv_cdf(.975) * math.sqrt(ss / (n - 1) / n)
        ci = [max(-1., mean - half), min(1., mean + half)]
    return dict(seeds=n, reference_winrate=sum(reference.values()) / (4 * n), delta=mean, ci95=ci)


class Opening(NamedTuple):
    cards: tuple[str, ...]
    kept: tuple[bool, ...]
    actions: dict[int, tuple[int, int, int]]
    outcome: str


def mulligan_actions(record):
    # timed_result 已核对前两项恰好是两座的 T0。只保存这两项，不保留整局时序。
    actions = {}
    for order, t in enumerate(record.get("DecisionTimes", ())[:2]):
        if "LegalIndex" not in t and "LegalCount" not in t:
            continue
        n, i = t.get("LegalCount"), t.get("LegalIndex")
        if type(n) is not int or type(i) is not int or not 0 <= i < n:
            raise ValueError("Invalid mulligan action index")
        actions[t["Seat"]] = (order, n, i)
    if len(actions) == 1:
        raise ValueError("Incomplete mulligan action trace")
    return actions


def compare_openings(reference, current):
    if reference.keys() != current.keys():
        raise ValueError("Cannot compare full and mulligan-only duels")
    if not reference:
        return {}
    changed = 0
    roles = {role: Counter(same=0, index=0, context=0) for role in ("candidate", "baseline")}
    outcomes = defaultdict(Counter)
    for key, before in reference.items():
        after = current[key]
        if before.cards != after.cards:
            raise ValueError(f"Different mulligan offers at {key}")
        kept_changed = before.kept != after.kept
        changed += kept_changed
        if bool(before.actions) != bool(after.actions):
            raise ValueError(f"Different mulligan trace coverage at {key}")
        if not before.actions:
            continue
        _, seat, swap = key
        holder = 3 - seat if swap else seat
        changes = {}
        for role, actor in (("candidate", holder), ("baseline", 3 - holder)):
            a, b = before.actions[actor], after.actions[actor]
            kind = "context" if a[:2] != b[:2] else "index" if a[2] != b[2] else "same"
            roles[role][kind] += 1
            changes[role] = kind
        # LegalIndex 按实体号集合排序，Kept 按原手牌槽位。只在同一上下文核对两者是否同时变化。
        if changes["candidate"] != "context" and (changes["candidate"] == "index") != kept_changed:
            raise ValueError(f"Inconsistent candidate mulligan index and kept slots at {key}")
        if "context" in changes.values():
            group = "context"
        elif kept_changed and changes["baseline"] == "index":
            group = "both_candidate_first" if before.actions[holder][0] == 0 else "both_baseline_first"
        elif kept_changed:
            group = "candidate_only"
        else:
            group = "baseline_only" if changes["baseline"] == "index" else "same"
        outcomes[group]["games"] += 1
        outcomes[group][f"{before.outcome}->{after.outcome}"] += 1
    result = dict(changed_hands=changed)
    if outcomes:
        result["mulligan_t0"] = dict(**roles, outcomes=outcomes)
    return result


def exposure_levels(decks):
    definitions = dict(exact={label: d.key() for label, d in decks.items()}, similar=similar_groups(decks))
    archetypes = {label: label.rsplit(" #", 1)[0] for label in decks}
    # 没有可核对的同义流派名时，不用译名差异判定未见流派。
    if "unclassified" not in archetypes.values():
        definitions["archetype"] = archetypes
    return definitions


def analyze(plan, train, decks, primary, opponent, turn_budget_ms=None, *, by_seed=None, openings=None):
    if turn_budget_ms is not None and (turn_budget_ms <= 0 or not math.isfinite(turn_budget_ms)):
        raise ValueError("Expected a positive turn budget")
    definitions = exposure_levels(decks)
    matrices = dict(class_matrix={label: d.hero_class for label, d in decks.items()})
    if "archetype" in definitions:
        matrices["archetype_matrix"] = definitions["archetype"]
    counts, novelty, known = {}, {}, {}
    for name, keys in definitions.items():
        novelty[name], known[name], pairs = exposure(train, keys)
        counts[name] = dict(training_decks=len(known[name]), training_pairs=pairs, pool=len(set(keys.values())))

    total, cells, costs = Cell(), defaultdict(Cell), {}
    hands, first_seats = {}, {}
    has_first = None
    scheduled = timing_fields = None
    timed, timeouts, turns, decisions = Cell(), Counter(), defaultdict(list), defaultdict(Counter)
    timed_cells = defaultdict(Cell)
    rewinds = []
    for swapped, (role, rows) in enumerate((("candidate", primary), ("baseline", opponent))):
        seen = set()
        ms = steps = 0
        for record in rows:
            limit = record.get("ScheduledTurnMs", 0)
            if (type(limit) is not int or limit < 0 or (scheduled is not None and scheduled != limit)
                    or (limit and turn_budget_ms is not None and limit != turn_budget_ms)):
                raise ValueError("Mixed or mismatched scheduled turn budgets")
            scheduled = limit
            if limit:
                turn_budget_ms = limit
            seed, seat, winner = record["Seed"], record["Seat"], record["Winner"]
            if (any(type(i) is not int for i in (seed, seat, winner))
                    or seed not in plan or seat not in (1, 2) or (seed, seat) in seen
                    or winner not in (0, 1, 2) or record.get("Error") is not None or record["Turns"] <= 0
                    or (record["Primary"], record["Opponent"]) != plan[seed]):
                raise ValueError(f"Invalid or duplicate duel {role} {seed}/{seat}")
            seen.add((seed, seat))
            if has_first is None:
                has_first = "FirstSeat" in record
            if has_first != ("FirstSeat" in record):
                raise ValueError("Incomplete first-player records")
            if has_first:
                first = record["FirstSeat"]
                if type(first) is not int or first not in (1, 2) or first_seats.setdefault((seed, seat), first) != first:
                    raise ValueError("Inconsistent first player after swapping models")
            times = record.get("DecisionTimes")
            fields = ("DecisionTimes" in record, "OpponentSteps" in record, bool(times and "LegalIndex" in times[0]),
                      "GumbelFallbacks" in record)
            if timing_fields is not None and fields != timing_fields:
                raise ValueError("Mixed decision timing formats")
            timing_fields = fields
            # 仅旧的单侧摘要用首副牌持有者的内部计时。
            # 若另一方在首回合结束对局，未行动方的平均耗时为 null，原生写出会省略该字段。
            n, avg = record["Steps"], record.get("AvgDecisionMs")
            if type(n) is not int or n < 0 or (n and (avg is None or avg < 0 or not math.isfinite(avg))):
                raise ValueError(f"Invalid timing {role} {seed}/{seat}")
            if n:
                ms += avg * n
                steps += n
            a, b = plan[seed]
            candidate = seat
            if swapped:
                a, b, candidate = b, a, 3 - seat
            if turn_budget_ms is not None or any(timing_fields):
                late = timed_result(record, candidate, turn_budget_ms or math.inf, turns, decisions, rewinds)
            if "MulliganTrial" in record:
                trial = record["MulliganTrial"]
                cards, kept = trial["Cards"], trial["Kept"]
                if (limit or type(trial["Seat"]) is not int or trial["Seat"] != candidate
                        or not isinstance(cards, list) or not cards or not isinstance(kept, list)
                        or not all(isinstance(c, str) and c and c != "GAME_005" for c in cards)
                        or len(kept) != len(cards) or not all(type(k) is bool for k in kept)):
                    raise ValueError("Invalid mulligan trial")
                hands[seed, seat, swapped] = Opening(tuple(cards), tuple(kept), mulligan_actions(record),
                                                     "D" if not winner else "W" if winner == candidate else "L")
            result = seed, winner, candidate
            total.add(*result)
            if turn_budget_ms is not None:
                if late:
                    timeouts["candidate" if late == candidate else "baseline"] += 1
                scored = seed, 3 - late if late else winner, candidate
                timed.add(*scored)
            buckets = [("seat", str(candidate)), ("round", role)]
            if has_first:
                buckets.append(("initiative", "first" if first == candidate else "second"))
                # 只有一方携带艾雅时，该牌组按规则固定后手，交换座位也不改变。
                forced = ("JAIL_504" in decks[a].main) != ("JAIL_504" in decks[b].main)
                if forced and (first == candidate) == ("JAIL_504" in decks[a].main):
                    raise ValueError("Unexpected starting player with Aya")
                if not forced and first_seats.get((seed, 3 - seat), first) != first:
                    raise ValueError(f"Ordinary decks must alternate initiative after swapping seats at seed {seed}")
                buckets.append(("order_rule", "aya" if forced else "ordinary"))
            for name, classify in novelty.items():
                kind = classify(a, b)
                buckets.append((name, kind))
                if kind == "unseen_deck":
                    keys = definitions[name]
                    if keys[a] in known[name]:
                        side = "opponent"
                    elif keys[b] in known[name]:
                        side = "candidate"
                    else:
                        side = "both"
                    buckets.append((name + "_unseen_side", side))
            for name, keys in matrices.items():
                buckets.append((name, keys[a], keys[b]))
                buckets.append(("candidate_" + name.removesuffix("_matrix"), keys[a]))
            for key in buckets:
                cells[key].add(*result)
                if turn_budget_ms is not None:
                    timed_cells[key].add(*scored)
        if len(seen) != 2 * len(plan):
            raise ValueError(f"Missing duels for {role}: {len(seen)} of {2 * len(plan)}")
        costs[role] = dict(decisions=steps, avg_decision_ms=ms / steps if steps else None)

    tables = {}
    if rewinds:
        tables["turn_rewinds"] = rewinds
    if hands:
        if len(hands) != total.games:
            raise ValueError("Mixed full and mulligan-only duels")
        if len({bool(h.actions) for h in hands.values()}) != 1:
            raise ValueError("Mixed mulligan action traces")
        tables["mulligan_only"] = dict(games=len(hands), offered=sum(len(h.cards) for h in hands.values()),
                                       kept=sum(sum(h.kept) for h in hands.values()))
        if openings is not None:
            openings.update(hands)

    def breakdown(data):
        output = {}
        for (name, key, *other), cell in sorted(data.items()):
            table = output.setdefault(name, {})
            if other:
                table.setdefault(key, {})[other[0]] = cell.report()
            else:
                table[key] = cell.report()
        return output

    tables.update(breakdown(cells))
    if decisions:
        for role, cost in decisions.items():
            n = cost["count"]
            costs[role] = dict(decisions=n, avg_decision_ms=cost["ms"] / n if n else None)
            if timing_fields[3]:
                costs[role].update(gumbel_fallbacks=cost["gumbel_fallbacks"],
                                   gumbel_fallbacks_with_stop=cost["gumbel_fallbacks_with_stop"])
    if turn_budget_ms is not None:
        tables["turn_budget"] = dict(ms=turn_budget_ms, mode="scheduled" if scheduled else "posthoc",
                                     total=timed.report(), **breakdown(timed_cells))
        for role, times in turns.items():
            times.sort()
            n = decisions[role]["count"]
            tables["turn_budget"][role] = dict(
                first_timeouts=timeouts[role], turns=len(times), search_stops=decisions[role]["stopped"],
                decisions=n, avg_decision_ms=decisions[role]["ms"] / n if n else None,
                **{f"p{p}_ms": times[math.ceil(len(times) * p / 100) - 1] for p in (50, 95, 99)})
            if scheduled:
                tables["turn_budget"][role]["search_stop_timing"] = search_stop_timing(decisions[role])
    if by_seed is not None:
        by_seed["total"] = total.seeds
        if has_first:
            by_seed["initiative"] = {s: (first_seats[s, 1], first_seats[s, 2]) for s in plan}
        if turn_budget_ms is not None:
            by_seed["turn_budget"] = timed.seeds
    return dict(total=total.report(), errors=0, error_rate=0., training_seeds=len(train),
                exposure=counts, timing=costs, **tables)


def records(paths):
    for path in paths:
        with path.open(encoding="utf-8-sig") as f:
            for line in f:
                yield json.loads(line)


def population(directory):
    path = directory / "population.json"
    if not path.exists():
        return None
    pool = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(pool, dict) or not pool:
        raise ValueError("Invalid public population")
    return pool


def full_population(training):
    # 原生采集未传 population 时安装整个排表的 Decks，含未被本片抽中的构筑。
    expected = None
    for path in training:
        inventory = {d["Label"]: d["Code"] for d in json.loads(path.read_text(encoding="utf-8"))["Decks"]}
        if expected is None:
            expected = inventory
        pool = population(path.parent)
        if inventory != expected or (pool is not None and pool != expected):
            raise ValueError(f"Different full training population in {path.parent}")
    return expected


def checked_population(directory, training, held, decks):
    from deck_holdout import public_population

    expected = public_population(training, held)
    if len({decks[label].key() for label in expected}) != len(expected):
        raise ValueError("Duplicate training lists would reweight the public prior")
    for folder in [directory, *(p.parent for p in training)]:
        if population(folder) != expected:
            raise ValueError(f"Missing or mismatched training population in {folder}")
    return expected


def duel_conditions(folder, plan=None):
    path = folder / "duel-run.tsv"
    if not path.exists():
        return None
    if plan is None:
        plan = json.loads((folder / "plan.json").read_text())
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f, dialect="excel-tab", strict=True))
    fields = dict(rows)
    roles = {"primary.model": "candidate", "primary.opp_model": "baseline",
             "opponent.model": "baseline", "opponent.opp_model": "candidate",
             "first": str(plan["First"]), "seeds": str(len(plan["Pairs"]))}
    required = ("engine policy_server candidate baseline candidate_port baseline_port shards workers "
                "mulligan_only search_mode rollout_k lethal_k lethal_ms mull_draws plan_reuse "
                "AUTOSTONE_BENCH_CLIENT_CACHE HEARTHPILOT_DECK_PREP HEARTHPILOT_DECK_GRAPHS "
                "candidate_preparation baseline_preparation").split()
    if (len(fields) != len(rows) or not roles.items() <= fields.items()
            or not all(fields.get(k) for k in required) or fields["candidate_port"] == fields["baseline_port"]):
        raise ValueError(f"Invalid duel conditions in {path}")
    # 允许候选采用各自支持的牌表预处理。端口由两个服务在启动时分配。
    for key in ("candidate", "candidate_preparation", "candidate_port", "baseline_port"):
        del fields[key]
    return fields


def check_paired_inputs(plan_path, directory, files=(), *, frozen_plan=None):
    # 未抽到的牌表也可能进入搜索先验。旧实验两轮分目录，另核对分片旁的排表和公开候选。
    expected = json.loads(plan_path.read_text(encoding="utf-8"))
    if (frozen_plan is not None and frozen_plan != plan_path
            and json.loads(frozen_plan.read_text(encoding="utf-8")) != expected):
        raise ValueError("Different preregistered evaluation plan")
    pool = population(plan_path.parent)
    conditions = duel_conditions(plan_path.parent, expected)
    reference = directory.resolve() if directory else None
    folders = {p.resolve().parent for p in files}
    if reference:
        folders.add(reference)
    for folder in folders:
        other = folder / "plan.json"
        if frozen_plan is not None and folder != plan_path.resolve().parent and not other.is_file():
            raise ValueError(f"Missing evaluation plan in {folder}")
        if (folder == reference or other.exists()) and json.loads(other.read_text(encoding="utf-8")) != expected:
            raise ValueError("Different evaluation plan")
        if population(folder) != pool:
            raise ValueError("Different public population")
        if folder != plan_path.resolve().parent and duel_conditions(folder, expected) != conditions:
            raise ValueError("Different duel conditions")
    return expected


def check_native_result(directory, report):
    launch = duel_conditions(directory)
    if launch:
        clock = report.get("turn_budget", {})
        scheduled = clock["ms"] if clock.get("mode") == "scheduled" else 0
        shards = int(launch["shards"])
        if (int(launch.get("duel_turn_ms", 0)) != scheduled
                or launch["mulligan_only"] != ("1" if "mulligan_only" in report else "0")
                or not 0 < shards <= report["total"]["seeds"]
                or any(set(directory.glob(f"{role}-*.jsonl")) != {directory / f"{role}-{i}.jsonl" for i in range(shards)}
                       for role in ("primary", "opponent"))):
            raise ValueError(f"Different duel conditions in {directory}")
    native = directory / "duel.json"
    if not native.is_file():
        return
    # 原生摘要始终按终局计分。first_wins 按座位 1 计，不能用作实际先手胜场。
    counts = json.loads(native.read_text(encoding="utf-8"))
    if (counts["paired_seeds"] != report["total"]["seeds"]
            or counts.get("mulligan_only", False) != ("mulligan_only" in report)):
        raise ValueError("Different native duel conditions")
    for key, result in (("combined", report["total"]), ("primary", report["round"]["candidate"]),
                        ("opponent", report["round"]["baseline"])):
        if any(counts[key][k] != result[k] for k in ("games", "wins", "losses", "draws")):
            raise ValueError(f"Different native duel result for {key}")


def compare_run(directory, plan, train, decks, current, budget, *, mode=None, openings=None):
    if read_plan(directory / "plan.json", decks.copy()) != plan:
        raise ValueError("Different evaluation pairs")
    reference, hands = {}, {}
    report = analyze(plan, train, decks, records(directory.glob("primary-*.jsonl")),
                     records(directory.glob("opponent-*.jsonl")), budget, by_seed=reference, openings=hands)
    check_native_result(directory, report)
    if mode is None and budget is not None:
        mode = "posthoc"
    if mode != report.get("turn_budget", {}).get("mode"):
        raise ValueError("Different search time controls")
    if current.get("initiative") != reference.get("initiative"):
        raise ValueError("Different or missing initiative across paired games")
    paired = {key: paired_rates(wins, reference[key]) for key, wins in current.items() if key != "initiative"}
    paired.update(compare_openings(hands, openings or {}))
    return paired


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--frozen-plan", type=Path, help="核对预注册的完整原生排表及同目录可选的 population.json")
    parser.add_argument("--training", type=Path, nargs="+", required=True, help="完整采样排表，排除 Seed %% 10 == 0")
    parser.add_argument("--holdout-seeds", type=Path, help="须与训练时的留出种子文件相同")
    parser.add_argument("--turn-budget-ms", type=float, help="另报双方每回合相同毫秒预算下先超时者判负的结果")
    parser.add_argument("--compare-run", type=Path, help="相同对手、搜索参数及排表的另一候选对战目录，另报配对胜率差")
    parser.add_argument("--primary", type=Path, nargs="+", required=True)
    parser.add_argument("--opponent", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    files = args.primary + args.opponent
    if len({p.resolve() for p in files}) != len(files):
        parser.error("Repeated duel file")
    # 冻结验收即使没有 duel.json，也要按原生分片名区分两轮。旧的手工对局允许分目录。
    folder = args.plan.resolve().parent
    if args.frozen_plan or any((d / "duel.json").is_file() for d in {folder, *(p.resolve().parent for p in files)}):
        for prefix, paths in (("primary", args.primary), ("opponent", args.opponent)):
            if {p.resolve() for p in paths} != {p.resolve() for p in folder.glob(f"{prefix}-*.jsonl")}:
                raise ValueError(f"Expected the complete {prefix} round from {folder}")
    held = read_holdout(args.holdout_seeds)
    if args.frozen_plan or args.compare_run or held or (folder / "duel-run.tsv").is_file():
        check_paired_inputs(args.plan, args.compare_run, files, frozen_plan=args.frozen_plan)
    if args.frozen_plan:
        if (args.frozen_plan.samefile(args.plan)
                or args.compare_run and args.frozen_plan.samefile(args.compare_run / "plan.json")):
            raise ValueError("Expected a separate preregistered evaluation plan")
        prior = population(args.frozen_plan.parent)
        if prior is not None and prior != population(folder):
            raise ValueError("Different preregistered public population")
    decks = {}
    plan = read_plan(args.plan, decks)
    train = training_pairs(args.training, decks, plan, held, directory=args.plan.parent)
    if held:
        checked_population(args.plan.parent, args.training, held, decks)
    current, openings = {}, {}
    report = analyze(plan, train, decks, records(args.primary), records(args.opponent), args.turn_budget_ms,
                     by_seed=current, openings=openings)
    check_native_result(folder, report)
    if args.compare_run:
        report["paired_vs"] = args.compare_run.name
        clock = report.get("turn_budget", {})
        report["paired"] = compare_run(args.compare_run, plan, train, decks, current, clock.get("ms"),
                                       mode=clock.get("mode"), openings=openings)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
