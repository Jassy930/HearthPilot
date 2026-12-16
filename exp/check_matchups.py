"""离线核对完整排表和自博弈轨迹，避免部分对局失败后仍按计划数计速。"""
import argparse
from collections import Counter
from itertools import chain
import json
import math
from pathlib import Path

from decision_probe_causality import check_cursors


WATFIN_ANSWER = "JAIL_EVENT_100t"


def _check_bindings(tokens):
    for token in tokens:
        zone, card, attrs = token["Zone"], token["CardId"], token["Attrs"]
        if card == WATFIN_ANSWER or WATFIN_ANSWER in token.get("CompIds", ()):
            raise ValueError("Watfin answer in model input")
        if zone == 7 and card in ("JAIL_504t", "JAIL_504t2", "JAIL_504t3") and attrs[4]:
            raise ValueError("Private Aya coin in model input")
        if zone in (5, 7) and 5 in token.get("CompRoles", ()):
            raise ValueError("Private stored spell on opponent")
        if card in ("MEND_046t", "TIME_704t", "BE_055t", "EDR_454t", "EDR_259e1"):
            # 装备区的武器用第 8 列表示攻击力，只有光环在这里保存脚本字段。
            if ((zone == 3 and (attrs[3] or attrs[4])) or (zone in (4, 5) and attrs[41])
                    or (zone in (6, 7) and card == "EDR_259e1" and attrs[8])):
                raise ValueError("Entity number in model input")
        if zone not in (6, 7) or card not in ("BE_EVENT_103e", "TLC_435e", "TLC_442e", "TLC_900e"):
            continue
        first, second = attrs[8:10]
        slots = [math.log1p(t["Slot"] + 1) for t in tokens if t["Zone"] == 3]
        pair = card == "BE_EVENT_103e"
        if (zone != 6 or ((first != 0 and second - first <= 2e-6) if pair else second != 0)
                or any(x and not any(math.isclose(x, s, abs_tol=1e-6) for s in slots) for x in (first, second))):
            raise ValueError("Invalid private hand binding")


def _training_history(game, stats):
    for seat in (1, 2):
        history = game[f"EventsSeat{seat}"]
        stats["events"] += len(history)
        previous = 0
        for i, event in enumerate(history):
            if WATFIN_ANSWER in (event["SourceCardId"], event["TargetCardId"]):
                raise ValueError("Watfin answer in model input")
            turn, kind = event["Turn"], event["EventType"]
            where = (game["Seed"], game["Seat"], seat, i)
            if not previous <= turn <= game["Turns"] or not 1 <= kind <= 13:
                raise ValueError(f"Invalid history order or type at {where}")
            previous = turn
            if not event["IsOwn"]:
                if kind in (5, 8, 10) and (event["SourceCardId"] or event["TargetCardId"] or event["TargetSide"]):
                    raise ValueError(f"Private opponent action at {where}")
                if event["TargetSide"] == 5 and event["TargetCardId"]:
                    raise ValueError(f"Private hand target at {where}")

    initiative = {}
    for field in ("Turn0Samples", "EotSamples", "Steps"):
        for sample in game[field]:
            seat = sample["Seat"]
            dense = sample["State"]["Dense128"]
            if type(seat) is not int or seat not in (1, 2):
                raise ValueError("Invalid sample seat")
            if len(dense) != 128 or type(dense[33]) not in (int, float):
                raise ValueError(f"Invalid initiative in {field} for seed {game['Seed']}")
            if dense[84:89] != [0] * 5:
                raise ValueError(f"Unmasked hand age in {field} for seed {game['Seed']}")
            if dense[98]:
                raise ValueError("Private Aya coin in model input")
            _check_bindings(sample["State"]["Tokens"])
            if any(c["Id"] == WATFIN_ANSWER for c in chain(sample["State"]["OwnDeck"], sample["State"]["OppPlayed"])):
                raise ValueError("Watfin answer in model input")
            if field == "Turn0Samples":
                initiative[seat] = dense[33]
                continue
            if dense[33] != initiative[seat]:
                raise ValueError(f"Inconsistent seat initiative in {field} for seed {game['Seed']}")
            history = game[f"EventsSeat{seat}"]
            i = sample["EventCursor"]
            if not 0 <= i <= len(history) or (i and history[i-1]["Turn"] > sample["Turn"]):
                raise ValueError(f"Invalid or future history prefix for seed {game['Seed']}")
            if field == "Steps":
                if any(WATFIN_ANSWER in (a["SourceCardId"], a["TargetCardId"]) for a in sample["Actions"]):
                    raise ValueError("Watfin answer in model input")
                if not isinstance(sample.get("OppHandIds"), list) or not isinstance(sample.get("OppDeckCounts"), list):
                    raise ValueError(f"Missing training labels for seed {game['Seed']}")
                stats["privileged_both"] += 1
        if field == "Turn0Samples" and (len(game[field]) != 2 or set(initiative.values()) != {0, 1}):
            raise ValueError(f"Invalid opening initiative for seed {game['Seed']}")
    check_cursors(game)


def check(plan, lines, groups, *, audit=None, inspect=None, unvisited=None, unusual_visits=None):
    labels = [d["Label"] for d in plan["Decks"]]
    first = plan["First"]
    pairs = plan["Pairs"]
    if (type(first) is not int or first < 0 or not pairs or first + len(pairs) > 2**31
            or len(labels) < 2 or len(set(labels)) != len(labels)
            or any(len(pair) != 2 or any(type(i) is not int or not 0 <= i < len(labels)
                                         for i in pair) for pair in pairs)):
        raise ValueError("Invalid match plan")
    if not 1 <= groups <= 8:
        raise ValueError("Expected a nonempty schedule and group_k in 1..8")
    seen, primary, opponent, stats = set(), set(), set(), Counter()
    for line in lines:
        game = json.loads(line)
        key = seed, seat, group = game["Seed"], game["Seat"], game["GroupId"]
        if (game.get("Error") is not None or any(type(i) is not int for i in (*key, game["Winner"]))
                or key in seen or not 0 <= seed - first < len(pairs) or seat not in (1, 2)
                or not 0 <= group < groups or game["Winner"] not in (0, 1, 2)):
            raise ValueError(f"Invalid or duplicate game {key}")
        seen.add(key)
        a, b = pairs[seed - first]
        if (game["Primary"], game["Opponent"]) != (labels[a], labels[b]):
            raise ValueError(f"Wrong decks in {key}")
        primary.add(labels[a])
        opponent.add(labels[b])
        stats["mirrors"] += a == b
        searched = set()
        for index, step in enumerate(game["Steps"]):
            n = len(step["Actions"])
            if (type(step["Seat"]) is not int or step["Seat"] not in (1, 2)
                    or type(step["ChosenIdx"]) is not int or not 0 <= step["ChosenIdx"] < n):
                raise ValueError(f"Invalid action in {key}")
            stats["steps"] += 1
            if n == 1:
                continue
            q, visits = step["SearchQ"], step["SearchVisits"]
            if (len(q) != n or len(visits) != n or not all(map(math.isfinite, q))
                    or not math.isfinite(step["RootValueLogit"])
                    or any(type(v) is not int or not 0 <= v < 2**31 for v in visits)):
                raise ValueError(f"Invalid search in {key}")
            count = sum(visits)
            stats["search_visits"] += count
            if audit is not None:
                audit["at16"] += count == 16
                audit["over16"] += count > 16
                audit["at64"] += count == 64
                if count not in (0, 16, 64):
                    # 提前获胜的分数会截断到 12。未访问动作也可能填入同样的根估值。
                    if count < 64 and any(v and score == 12 for v, score in zip(visits, q)):
                        audit["other_q12"] += 1
                    elif unusual_visits is not None:
                        unusual_visits.append(dict(seed=seed, primary=seat, group=group, index=index,
                                                   seat=step["Seat"], turn=step["Turn"], actions=n, visits=count))
                if n == 2 and {a["TargetCardId"] for a in step["Actions"]} == {"TIME_000ta", "TIME_000tb"}:
                    chosen = step["ChosenIdx"]
                    audit["rewind_offers"] += 1
                    audit["rewind_taken"] += step["Actions"][chosen]["TargetCardId"] == "TIME_000tb"
                    audit["rewind_both_visited"] += min(visits) > 0
                    # 早停胜局与其他高分都可能截断到 12，仅按可观测的访问数和分数统计。
                    audit["rewind_single_q12"] += count == visits[chosen] == 1 and q[chosen] == 12
            if count:
                searched.add(step["Seat"])
                stats["search_steps"] += 1
            else:
                stats["zero_visit_steps"] += 1
                if unvisited is not None:
                    sources = {action["SourceCardId"] for action in step["Actions"]}
                    unvisited.append(dict(seed=seed, primary=seat, group=group, index=index,
                                          seat=step["Seat"], turn=step["Turn"], actions=n,
                                          source=sources.pop() if len(sources) == 1 else None))
        if searched != {1, 2}:
            raise ValueError(f"Missing two-sided search in {key}")
        if audit is not None:
            _training_history(game, audit)
            audit["draws"] += game["Winner"] == 0
            audit["raw_utf8"] += len(line.encode())
        if inspect is not None:
            inspect(game)
    expected = 2 * groups * len(pairs)
    if len(seen) != expected:
        raise ValueError(f"Expected {expected} games, got {len(seen)}")
    decks = primary | opponent
    return dict(stats, games=expected, primary=len(primary), opponent=len(opponent), decks=len(decks),
                archetypes=len({label.rsplit(" #", 1)[0] for label in decks}))


def offline_rollout_shards(directory):
    files = sorted(path for prefix in ("rollout", "sibling") for suffix in (".jsonl", ".jsonl.zst")
                   for path in directory.glob(f"{prefix}-*{suffix}") if path.is_file())
    for path in files:
        if path.suffix == ".zst" and path.with_suffix("").is_file():
            raise ValueError(f"Both raw and compressed copies of {path.stem}")
    return files


def _frames(stream):
    try:
        from compression import zstd
    except ImportError:
        from backports import zstd

    data = stream.read(65536)
    if not data:
        raise ValueError("Empty zstd shard")
    while data:
        offset = stream.tell() - len(data)
        decoder = zstd.ZstdDecompressor()
        line = bytearray()
        while True:
            chunk = decoder.decompress(data)
            if chunk and (line.endswith(b"\n") or chunk.find(b"\n", 0, -1) >= 0):
                raise ValueError(f"Expected one JSONL record per zstd frame at {offset}")
            line.extend(chunk)
            if decoder.eof:
                break
            data = stream.read(65536)
            if not data:
                raise ValueError(f"Truncated zstd frame at {offset}")
        data = decoder.unused_data or stream.read(65536)
        if not line or (data and not line.endswith(b"\n")):
            raise ValueError(f"Expected one JSONL record per zstd frame at {offset}")
        yield offset, line


def indexed_lines(path, offset=0):
    """物理偏移可直接用于 ExIt 打乱局序后的随机读取。"""
    with path.open("rb") as stream:
        if offset:
            stream.seek(offset)
        if path.suffix == ".zst":
            for pos, line in _frames(stream):
                yield pos, line.decode("utf-8-sig" if pos == 0 else "utf-8")
        else:
            while raw := stream.readline():
                yield offset, raw.decode("utf-8-sig" if offset == 0 else "utf-8")
                offset += len(raw)


def read_shard(path):
    for _, line in indexed_lines(path):
        yield line


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("rollout", type=Path, nargs="+")
    parser.add_argument("--group-k", type=int, default=1)
    parser.add_argument("--verify-training", type=Path, metavar="CHECKED_JSON",
                        help="额外检查完整训练轨迹的公开前缀与标签，并比对原生校验结果")
    args = parser.parse_args()
    lines = chain.from_iterable(map(read_shard, args.rollout))
    audit = Counter() if args.verify_training else None
    summary = check(json.loads(args.plan.read_text(encoding="utf-8")), lines, args.group_k, audit=audit)
    if args.verify_training:
        if summary != json.loads(args.verify_training.read_text(encoding="utf-8")):
            raise ValueError("Training summary differs from native validation")
        if all(path.suffix == ".zst" for path in args.rollout):
            audit["zstd"] = sum(path.stat().st_size for path in args.rollout)
        summary = dict(summary=summary, other=audit)
    print(json.dumps(summary))
