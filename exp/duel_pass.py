"""核对两批完整固定搜索实战，比较结束回合前可追加一步伤害的标记。"""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

from deck_pool import read_plan
from duel_generalization import read_run
from duel_report import check_paired_inputs, paired_rates, records, training_pairs


def check_servers(folder):
    with (folder / "duel-run.tsv").open(newline="") as f:
        launch = dict(csv.reader(f, dialect="excel-tab", strict=True))
    for role, log in (("candidate", "server.log"), ("baseline", "baseline.log")):
        with (folder / log).open() as f:
            ready = [line.strip() for line in f if line.startswith("READY ")]
        if ready != ["READY " + launch[role + "_port"]]:
            raise ValueError(f"Different {role} service port in {folder.name}")


def shard_rows(folder, prefix, plan):
    first = min(plan)
    n = len(list(folder.glob(f"{prefix}-*.jsonl")))
    for i in range(n):
        start = first + i * len(plan) // n
        end = first + (i + 1) * len(plan) // n
        for row in records([folder / f"{prefix}-{i}.jsonl"]):
            if not start <= row["Seed"] < end:
                raise ValueError(f"Wrong shard for {prefix} {row['Seed']}/{row['Seat']}")
            yield row


def inspect(folder, plan, train, decks, initiative):
    native = json.loads((folder / "duel.json").read_text())
    # 复用正式校验。再流式读一遍对战摘要，不保留逐步时钟。
    wins, draws = read_run(folder, plan, train, decks, initiative)
    sides = dict(holder=Counter(), other=Counter())
    games, flagged = {}, Counter()
    seat_wins = Counter()
    for swap, prefix in enumerate(("primary", "opponent")):
        for row in shard_rows(folder, prefix, plan):
            seed, seat, winner = row["Seed"], row["Seat"], row["Winner"]
            # ImportedDeck.CreateGame 固定由物理座 1 先手。单艾雅的例外已由 read_run 校验。
            a, b = plan[seed]
            if row["FirstSeat"] != 1 and ("JAIL_504" in decks[a].main) == ("JAIL_504" in decks[b].main):
                raise ValueError(f"Wrong native starting seat for {prefix} {seed}/{seat}")
            holder = 3 - seat if swap else seat
            seat_wins[swap, holder] += winner == holder
            for role, actor in (("holder", holder), ("other", 3 - holder)):
                steps = row["Steps"] if actor == seat else row.get("OpponentSteps")
                ends, missed = row.get(f"TurnsSeat{actor}"), row.get(f"MissedFreeDamageSeat{actor}")
                if any(type(x) is not int for x in (steps, ends, missed)) or not 0 <= missed <= ends <= steps:
                    raise ValueError(f"Invalid end-turn counters for {prefix} {seed}/{actor}")
                sides[role].update(ends=ends, flagged_ends=missed, flagged_games=int(missed > 0),
                                   games_without_end=int(ends == 0), decisions=steps)
            for sample in row["DecisionTimes"]:
                side = sides["holder" if sample["Seat"] == holder else "other"]
                side["decision_ms" if sample["Turn"] else "mulligan_ms"] += sample["Ms"]
            hit = row[f"MissedFreeDamageSeat{holder}"] > 0
            flagged[seed] += hit
            outcome = "D" if winner == 0 else "W" if winner == holder else "L"
            games[seed, swap, seat] = (hit if row[f"TurnsSeat{holder}"] else None, outcome)

    # 原生 first_wins 指候选在座位 1 获胜，与实际先手 FirstSeat 无关。
    for name, swaps in (("primary", (0,)), ("opponent", (1,)), ("combined", (0, 1))):
        hist = Counter(sum(wins[s, r] for r in swaps) for s in plan)
        counts = native[name]
        if (counts.get("seed_win_histogram") != [hist[k] for k in range(2 * len(swaps) + 1)]
                or counts.get("first_wins") != sum(seat_wins[r, 1] for r in swaps)
                or counts.get("second_wins") != sum(seat_wins[r, 2] for r in swaps)):
            raise ValueError(f"Different native seat wins or seed histogram for {name}")
    for side in sides.values():
        side["avg_mulligan_ms"] = side.pop("mulligan_ms") / len(games)
        ms = side.pop("decision_ms", 0)
        side["avg_decision_ms"] = ms / side["decisions"] if side["decisions"] else None
        side["flag_rate_per_end"] = side["flagged_ends"] / side["ends"] if side["ends"] else None
    w, d = sum(wins.values()), sum(draws.values())
    return dict(wins=w, draws=d, losses=len(games) - w - d, **sides), games, flagged


def run(reference, candidate, training):
    if reference.resolve() == candidate.resolve():
        raise ValueError("Expected distinct duel directories")
    for folder in (reference, candidate):
        if not all((folder / name).is_file() for name in ("duel-run.tsv", "duel.json", "server.log", "baseline.log")):
            raise ValueError("Expected completed native duels with launch records")
    path = reference / "plan.json"
    check_paired_inputs(path, candidate)
    check_servers(reference)
    check_servers(candidate)
    decks, initiative = {}, {}
    plan = read_plan(path, decks)
    train = training_pairs(training, decks, plan, directory=reference)
    ref, before, old = inspect(reference, plan, train, decks, initiative)
    cur, after, new = inspect(candidate, plan, train, decks, initiative)
    transitions = defaultdict(Counter)
    groups = {(False, False): "neither", (False, True): "candidate_only",
              (True, False): "reference_only", (True, True): "both"}
    for key, (was, outcome) in before.items():
        now, result = after[key]
        group = groups.get((was, now), "missing_end")
        transitions[group][f"{outcome}->{result}"] += 1
    delta = paired_rates(new, old)
    return dict(seeds=len(plan), games=len(before), reference=ref, candidate=cur,
                flagged_game_delta=dict(delta=delta["delta"], ci95=delta["ci95"]), outcomes_by_holder_flag=transitions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--training", type=Path, nargs="+", required=True, help="采集排表，用于核对种子不重叠")
    print(json.dumps(run(**vars(parser.parse_args())), allow_nan=False, indent=2))
