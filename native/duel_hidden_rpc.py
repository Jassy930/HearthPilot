"""在固定搜索双服务对战中更换同职业对手。只对照本人换牌和对手尚未行动的首回合。"""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from itertools import zip_longest
import json
import os
from pathlib import Path
import struct
import subprocess
import sys

import trace_duel_rpc as trace
from bench_recent_duel import deck_preparation, model_info, require

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp"))
from deck_pool import decode_deck


SEEDS = (9000002, 9000005, 9000033, 9000039, 9000061, 9000064, 9000073, 9000074)
ARMS = ("a1", "a2", "b3", "a4")
VISIBLE = ("StartMana", "StartBaseMana", "StartOwnEffHp", "StartOppEffHp", "StartOwnHandCardIds",
           "StartOppHandCount", "StartOwnBoard", "StartOppBoard")


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    with path.open("x") as f:
        print(json.dumps(data, ensure_ascii=False, indent=2), file=f)


def validate(registry, pool):
    require(len(pool) == len(set(pool.values())) == 100 and
            registry["decks"] == [dict(Label=name, Code=code) for name, code in pool.items()],
            "需要原始 Top100 公开先验及相同的排表顺序")
    require(tuple(registry["pairs"]) == tuple(map(str, SEEDS)) and tuple(registry["arms"]) == ARMS
            and registry["search"] == trace.SEARCH and registry["workers"] == 1, "顺序、种子、搜索或并发与登记不符")
    parsed = [decode_deck(code) for code in pool.values()]
    for seed, (p, a, b) in registry["pairs"].items():
        require(all(type(i) is int and 0 <= i < 100 for i in (p, a, b))
                and parsed[a].hero_class == parsed[b].hero_class and parsed[a].key() != parsed[b].key()
                and all(d.main.total() == 30 and not d.sideboards and "JAIL_504" not in d.main
                        for d in (parsed[p], parsed[a], parsed[b])), f"{seed} 未按登记替换同职业牌表")


def register(check, population):
    seeds = tuple(map(int, (check / "seeds").read_text().splitlines()))
    require(seeds == SEEDS, "种子顺序、数量或身份与登记不符")
    pool = read(population)
    decks = [dict(Label=name, Code=code) for name, code in pool.items()]
    pairs = {}
    for seed in seeds:
        plans = [read(check / f"{arm}-{seed}.json") for arm in "ab"]
        for plan in plans:
            require(plan["First"] == seed and plan["Decks"] == decks and len(plan["Pairs"]) == 1
                    and len(plan["Pairs"][0]) == 2,
                    f"{seed} 排表、先验内容或顺序不符")
        (primary, a), (same, b) = (p["Pairs"][0] for p in plans)
        require(primary == same, f"{seed} 第一副牌改变")
        for arm in ARMS:
            path = check / f"{seed}-{arm}"
            require(read(path / "plan.json") == plans[arm == "b3"]
                    and list(read(path / "population.json").items()) == list(pool.items()),
                    f"{seed}-{arm} 与原采集排表或先验不符")
        pairs[str(seed)] = [primary, a, b]
    registry = dict(decks=decks, pairs=pairs, arms=ARMS, search=trace.SEARCH, workers=1)
    validate(registry, pool)
    return registry


def record(check, population, duel, out):
    registry = register(check, population)
    m = trace.fields(duel)
    expected = trace.SEARCH | {"primary.model": "candidate", "primary.opp_model": "baseline",
        "mulligan_only": "0", "AUTOSTONE_BENCH_CLIENT_CACHE": "1", "HEARTHPILOT_DECK_PREP": "1",
        "HEARTHPILOT_DECK_GRAPHS": "0", "candidate_preparation": "flat_v1 recent", "baseline_preparation": "unsupported"}
    require(expected.items() <= m.items() and "duel_turn_ms" not in m and (duel / "duel.json").is_file()
            and read(duel / "plan.json")["Decks"] == registry["decks"], "需要同池 lexquery 对 R12a 的固定搜索对战")
    identity = {k: m[k] for k in ("candidate", "baseline", "engine", "policy_server")}
    engine = Path(m["engine"])
    out.mkdir(mode=0o700)
    pool = out / "population.json"
    pool.write_bytes(population.read_bytes())
    env = os.environ | dict(HEARTHPILOT_DECK_PREP="1", HEARTHPILOT_DECK_GRAPHS="0", OMP_NUM_THREADS="1")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from bench_policy_service import server
    from multideck import deck_tokens

    with ExitStack() as stack:
        servers = {k: stack.enter_context(server(Path(m["policy_server"]), Path(m[k]), env)) for k in trace.ROLES}
        for role, (_, port, _) in servers.items():
            vocab, mode = model_info(m[role])
            require(vocab == trace.control(port, "vocab") and vocab["static_weights"] and vocab["mask_hand_age"]
                    and mode == (b"deck_v2" if role == "candidate" else b"none_v2"), f"{role} 导出包与服务配置不符")
            if role == "candidate":
                require(deck_preparation(vocab, False) == m["candidate_preparation"], "候选动作头或历史模式不符")
                registry["starting"] = {
                    seed: deck_tokens(decode_deck(registry["decks"][p]["Code"]), vocab["vocab"])
                    for seed, (p, _, _) in registry["pairs"].items()
                }
        save(out / "registry.json", registry | dict(identity=identity))
        for seed in SEEDS:
            for arm in ARMS:
                folder = out / f"{seed}-{arm}"
                folder.mkdir()
                plan = folder / "plan.json"
                plan.write_bytes((check / f"{arm[0]}-{seed}.json").read_bytes())
                data = trace.capture(folder, plan, seed, True, servers, engine=engine, population=pool)
                save(folder / "trace.json", data | dict(identity=identity, cache=True, arm=arm, seed=seed))
                print(f"捕获 {folder.name}，{data['frames']} 帧", file=sys.stderr, flush=True)
    # 通过实选离线重建可见开局。录制时不启用额外的回合追踪或事后求解。
    for folder in (out / f"{seed}-{arm}" for seed in SEEDS for arm in ARMS):
        with (folder / "replay.log").open("xb") as log:
            subprocess.run([engine, "autostone-replay-verify", "workers=1", f"matchups={folder / 'plan.json'}",
                            f"population={pool}", f"in={folder / 'primary-0.jsonl'}", f"turn_log={folder / 'turns.jsonl'}"],
                           stdout=log, stderr=subprocess.STDOUT, check=True)


def opening(folder, pair):
    turns = {}
    with (folder / "turns.jsonl").open(encoding="utf-8-sig") as lines:
        for turn in map(json.loads, lines):
            seat = turn["Seat"]
            if seat in turns:
                continue
            game = pair[seat]
            require((turn["Seed"], turn["Turn"], turn["ActorSeat"], turn["Deck"], turn["OppDeck"]) ==
                    (game["Seed"], 1, game["FirstSeat"], game["Primary" if seat == 1 else "Opponent"],
                     game["Opponent" if seat == 1 else "Primary"]) and not turn["TelemetryErrorCount"]
                    and turn["Winner"] == game["Winner"] and turn["GameTurns"] == game["Turns"],
                    "离线开局与对战不符")
            turns[seat] = turn
    require(turns.keys() == pair.keys(), "缺少双座开局")
    return turns


def load_arm(root, registry, seed, arm):
    path = root / f"{seed}-{arm}"
    meta, plan = read(path / "trace.json"), read(path / "plan.json")
    p, a, b = registry["pairs"][str(seed)]
    q = b if arm == "b3" else a
    require(plan == dict(First=seed, Decks=registry["decks"], Pairs=[[p, q]]) and meta["identity"] == registry["identity"]
            and meta["arm"] == arm and meta["seed"] == seed and meta["cache"] is True, "录制身份或排表错位")
    labels = tuple(plan["Decks"][i]["Label"] for i in (p, q))
    lines = (path / "primary-0.log").read_text().splitlines()
    require("PASS duels=2" in (path / "replay.log").read_text().splitlines(), "双座离线回放未通过")
    require("Public population installed: 100" in lines and "AutoStone opponent hand age: masked" in lines
            and not any(s.startswith("GUMBEL_REJECT ") for s in lines), "缺先验、屏蔽或存在模拟拒绝")
    games = trace.games(path)
    pair = {g["Seat"]: g for g in games}
    turns = opening(path, pair)
    moves, windows, openings = [], defaultdict(list), {}
    for seat, g in pair.items():
        ts = g["DecisionTimes"]
        require((g["Seed"], g["Primary"], g["Opponent"], g["FirstSeat"]) == (seed, *labels, 1)
                and g["Winner"] in (0, 1, 2) and g["GumbelFallbacks"] == [] and not g.get("ScheduledTurnMs")
                and sorted((t["Seat"], t["Turn"]) for t in ts[:2]) == [(1, 0), (2, 0)]
                and all(t["Turn"] > 0 for t in ts[2:])
                and all(0 <= t["LegalIndex"] < t["LegalCount"] and not t.get("StoppedForTime") for t in ts),
                f"{path.name}/{seat} 缺座、换牌或固定搜索异常")
        actions = turns[seat]["Actions"]
        require(actions and len(actions) == sum(t["Turn"] == 1 for t in ts[2:]), "首回合实选数不符")
        if seat == 1:
            for i, action in enumerate(actions, 2):
                if ts[i]["Seat"] != 1:
                    break
                moves.append((ts[i], action))
    rows = registry["starting"][str(seed)]
    prefix = struct.pack("<i", len(rows)) + b"".join(struct.pack("<4i", *row) for row in rows)
    sent = 0
    for (seat, i), call in trace.anchored(path, games):
        if call.role == "baseline" and call.op == 3:
            sent += len(call.scores)
        require(not (seat == 1 and call.op == 1 and call.turn == 1 and i is None), "首回合存在未定位的根")
        if i is None or not (i < 2 or seat == 1 and i < 2 + len(moves)):
            continue
        if i < 2:
            require(call.op == 2 and call.turn == 0 and len(call.scores) % 4 == 0 and (seat, call.role) not in openings,
                    "换牌 RPC 错位")
            openings[seat, call.role] = pair[seat]["DecisionTimes"][i], call
        else:
            windows[i].append(call)
        for offset in call.dense_offsets:
            if call.role == "candidate":
                end = offset - 32 * 4  # 起始牌表和 dense 之间是公开事件计数。
                require(call.widths[0] == len(rows) and call.request[end-len(prefix):end] == prefix,
                        f"候选起始牌表错位 RPC {call.number}")
            dense = struct.unpack_from("<128f", call.request, offset)
            if i < 2 or call.op == 1:
                require(dense[33] == int(pair[seat]["DecisionTimes"][i]["Seat"] == 1), "换牌或根先手字段异常")
            require(not any(dense[84:89]) and not dense[98], "隐私字段异常")
    require(len(openings) == 4 and sent == meta["client"]["server_rows"]
            and trace.client_counts(path, "primary", 1)[0] == meta["client"], "双端换牌或发送行数不符")
    require(all(calls[0].op == 1 and calls[0].turn == 1 for calls in windows.values()), "首回合根未对齐")
    require(moves, "首手缺失")
    return openings, {k: turns[1][k] for k in VISIBLE}, moves, windows


def frame_diff(left, right):
    # 前面一局的长度可能改变另一局的帧序号，序号仅用于定位。
    for i, (a, b) in enumerate(zip_longest(left, right)):
        where = dict(frame=i, rpc=[c and c.number for c in (a, b)])
        if a is None or b is None:
            return dict(kind="frames", **where)
        if a.role != b.role or a.request != b.request:
            return dict(kind="request", **where)
        if a.reply != b.reply:
            return dict(kind="reply", **where, **trace.difference(a.scores, b.scores))
    return None


def compare(left, right, control):
    a, start, moves, windows = left
    b, other, next_moves, next_windows = right
    changed = [k for k in VISIBLE if start[k] != other[k]]
    mismatches = []
    baseline_changed = []
    for (seat, role), (choice, call) in sorted(a.items()):
        alt, response = b[seat, role]
        if role == "baseline" and not control:
            if call.request != response.request:
                baseline_changed.append(seat)
            continue
        masks = [trace.best_mask(c.scores) for c in (call, response)]
        diff = frame_diff([call], [response])
        if diff or choice != alt or masks[0] != masks[1]:
            mismatches.append(dict(seat=seat, role=role, masks=masks, **(diff or dict(kind="action"))))
    result = dict(mulligan_diff=mismatches, changed=changed,
                  opp_hand_count=[start["StartOppHandCount"], other["StartOppHandCount"]])
    if not control:
        result["baseline_changed"] = baseline_changed
    if mismatches:
        return result | dict(status="mulligan_diff")
    if not control and baseline_changed != [1, 2]:
        return result | dict(status="ineffective")
    if changed:
        return result | dict(status="public_change")
    # 一旦动作或输入改变，后面的回包不再能归因于同一个决策。
    no_rpc = []
    result.update(roots=0, frames=0, steps=0, multiple_legal_no_rpc=no_rpc)
    for i, (u, v) in enumerate(zip_longest(moves, next_moves), 2):
        x, y = windows.get(i, []), next_windows.get(i, [])
        diff = dict(kind="prefix_length") if u is None or v is None else frame_diff(x, y)
        if diff or u != v:
            return result | dict(status="prefix_diff", first=dict(index=i, **(diff or dict(kind="action"))))
        result["steps"] += 1
        result["frames"] += len(x)
        if x and x[0].widths[-1] > 1:
            result["roots"] += 1
        elif not x and u[0]["LegalCount"] > 1:
            no_rpc.append(i)
    if result["roots"]:
        return result | dict(status="matched")
    return result | dict(status="unobserved" if no_rpc else "no_root")


def report(root):
    registry = read(root / "registry.json")
    validate(registry, read(root / "population.json"))
    results = {}
    counts = Counter()
    valid_arms = 0
    for seed in SEEDS:
        arms, errors = {}, {}
        for arm in ARMS:
            try:
                arms[arm] = load_arm(root, registry, seed, arm)
                valid_arms += 1
            except (OSError, ValueError, KeyError, TypeError, IndexError, EOFError, struct.error) as exc:
                errors[arm] = str(exc)
        if errors:
            row = dict(status="invalid", errors=errors)
        else:
            controls = {k: compare(arms["a1"], arms[k], True) for k in ("a2", "a4")}
            change = compare(arms["a1"], arms["b3"], False)
            stable = all(c["status"] in ("matched", "no_root", "unobserved") for c in controls.values())
            row = dict(status=change["status"] if stable else "unstable", controls=controls, change=change)
        results[seed] = row
        counts[row["status"]] += 1
    return dict(seeds=len(SEEDS), valid_arms=valid_arms, verified_games=valid_arms * 2,
                counts=counts, results=results)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    capture = sub.add_parser("record", help="用指定的固定搜索对战双服务录制到新目录，并离线重建开局")
    for name in ("check-dir", "duel", "population", "out"):
        capture.add_argument("--" + name, required=True, type=Path)
    sub.add_parser("report", help="只读核对所有组并输出摘要").add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    if args.command == "record":
        record(args.check_dir, args.population, args.duel, args.out)
        return 0
    summary = report(args.out)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return int(bool(set(summary["counts"]) - {"matched", "no_root", "public_change"}))


if __name__ == "__main__":
    sys.exit(main())
