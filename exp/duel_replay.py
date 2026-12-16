"""将 autostone-duel 的 out 和 turn_log 按种子、主座合并成可离线浏览的回放。"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

from duel_report import rewind_transition, timed_result


def read(path):
    with path.open(encoding="utf-8-sig") as lines:
        for line in lines:
            yield json.loads(line)


def position(row, prefix=""):
    # 回合外答复仍展示回合方，只取白名单字段，避免把另一座的私有选择嵌入页面。
    return dict(mana=row[prefix + "Mana"], hp=[row[prefix + "OwnEffHp"], row[prefix + "OppEffHp"]],
                board=[row[prefix + "OwnBoard"], row[prefix + "OppBoard"]],
                hand=row[prefix + "OwnHandCardIds"], count=row[prefix + "OppHandCount"])


def replay(games, turns, seed, candidate, baseline):
    by_seat = {}
    for game in games:
        if game["Seed"] != seed:
            continue
        seat = game["Seat"]
        if (seat in by_seat or game.get("Error") or game["Winner"] not in (0, 1, 2)
                or game["FirstSeat"] not in (1, 2)):
            raise ValueError(f"重复或异常对局，种子 {seed}，主座 {seat}")
        by_seat[seat] = game
    if set(by_seat) != {1, 2} or len({(g["Primary"], g["Opponent"]) for g in by_seat.values()}) != 1:
        raise ValueError("需要同一对牌组交换座位的两局")

    rows = defaultdict(list)
    consumed = defaultdict(int)
    decisions = {seat: [d for d in g.get("DecisionTimes", []) if d["Turn"]] for seat, g in by_seat.items()}
    for t in turns:
        if t["Seed"] != seed:
            continue
        seat = t["Seat"]
        if seat not in by_seat:
            raise ValueError(f"主座无效，{seat}")
        game = by_seat[seat]
        own = t["ActorSeat"] == seat
        seq = rows[seat]
        previous = seq[-1]["turn"] if seq else 0
        turn = t["Turn"]
        if (t["TelemetryErrorCount"] or t["ActorSeat"] not in (1, 2)
                or not 0 < turn <= game["Turns"] + 1 or turn == previous or t["Winner"] != game["Winner"]
                or t["GameTurns"] != game["Turns"] or (not t["Actions"] and not t["EndedByTerminal"])
                or t["Deck"] != game["Primary" if own else "Opponent"]
                or t["OppDeck"] != game["Opponent" if own else "Primary"]):
            raise ValueError(f"回合记录缺失或与结算不符，主座 {seat}，回合 {t['Turn']}")
        # 古神主谋尤格-萨隆等效果可让整回合没有模型决策。仅在双座原记录能核对时保留空位。
        if turn > previous + 1:
            if not seq or not decisions[seat]:
                raise ValueError(f"缺少回合或逐步记录，主座 {seat}")
            seq.extend([None] * (turn - previous - 1))
        # 只有重来且恢复后当回合结算，才可能短暂超过终局回合。末帧仍须匹配结算。
        if turn < previous:
            i = consumed[seat]
            if i >= len(decisions[seat]) or not rewind_transition(decisions[seat], i):
                raise ValueError(f"回合倒退缺少重来记录，主座 {seat}")
            seq[-1]["rewinder"] = int(decisions[seat][i - 1]["Seat"] != seat)
        start = position(t, "Start")
        seq.append(dict(turn=turn, actor=int(not own), **start, actions=t["Actions"], terminal=t["EndedByTerminal"]))
        if "DecisionViews" in t:
            views = t["DecisionViews"]
            i = consumed[seat]
            expected = decisions[seat][i:i + len(t["Actions"])]
            if (len(views) != len(t["Actions"]) or [v["ActorSeat"] for v in views] != [d["Seat"] for d in expected]
                    or views and position(views[0]) != start):
                raise ValueError(f"逐手局面与回合或决策记录不符，主座 {seat}，回合 {turn}")
            seq[-1]["views"] = [position(v) for v in views]
        consumed[seat] += len(t["Actions"])
        # 原生遥测在点结束回合前抓取，终局时会清空 End。
        if (not t["EndedByTerminal"] and t["Actions"][-1] == "End Turn"
                and "EndOwnEffHp" in t and "EndOppEffHp" in t):
            seq[-1]["end"] = [t["EndOwnEffHp"], t["EndOppEffHp"]]
    matches = []
    for seat, g in sorted(by_seat.items()):
        seq = rows[seat]
        steps = [t["turn"] for t in seq if t for _ in t["actions"]]
        if "DecisionTimes" in g and steps != [d["Turn"] for d in decisions[seat]]:
            raise ValueError(f"回合与原始决策顺序不符，主座 {seat}")
        if (not seq or seq[-1]["turn"] != g["Turns"] or seq[0]["actor"] != int(g["FirstSeat"] != seat)
                or not seq[-1]["terminal"] or any(t and t["terminal"] for t in seq[:-1])
                or len(steps) != g["Steps"] + g["OpponentSteps"]):
            raise ValueError(f"缺少完整回合或先手不符，主座 {seat}")
        match = dict(seat=seat, turns=seq, winner=None if not g["Winner"] else int(g["Winner"] != seat))
        if "GumbelFallbacks" in g:
            budget = g.get("ScheduledTurnMs", 0)
            if type(budget) is not int or budget < 0:
                raise ValueError("回合时限无效")
            late = timed_result(g, seat, budget or float("inf"), defaultdict(list), defaultdict(Counter))
            match.update(budget=budget, timeout=int(late != seat) if late else None)
            # 回退下标含换牌，画面只展示换牌后的动作。按原始顺序关联，不能用回合号合并重来前后。
            fallbacks = set(g["GumbelFallbacks"])
            clock = (dict(ms=d["Ms"], stopped=d.get("StoppedForTime", False), fallback=i in fallbacks)
                     for i, d in enumerate(g["DecisionTimes"]) if d["Turn"])
            for t in seq:
                if t:
                    t["clock"] = [next(clock) for _ in t["actions"]]
        matches.append(match)
    return dict(seed=seed, models=[candidate, baseline],
                decks=[by_seat[1]["Primary"], by_seat[1]["Opponent"]], matches=matches)


def compare_replays(data, other):
    if (data["seed"] != other["seed"] or data["decks"] != other["decks"]
            or data["models"][1] != other["models"][1] or data["models"][0] == other["models"][0]
            or any(a["turns"][0]["actor"] != b["turns"][0]["actor"]
                   for a, b in zip(data["matches"], other["matches"]))):
        raise ValueError("需要同种子、相同持牌方向、对手和先手的两份不同候选记录")
    return dict(data, comparison=other)


def render(data):
    root = Path(__file__).resolve().parents[1]
    names = json.loads((root / "client/card_names_zh.json").read_text(encoding="utf-8"))
    facts = json.loads((root / "fasterstone/facts/violet-hold-2026-09.json").read_text(encoding="utf-8"))
    labels = {}
    for c in facts["cards"] + facts["overlay"]["cards"]:
        if c["id"] in names and c.get("name"):
            labels[c["name"]] = names[c["id"]]
    ids = set()
    for game in data["matches"] + data.get("comparison", {}).get("matches", []):
        for t in game["turns"]:
            if t is None:
                continue
            for view in t.get("views") or [t]:
                ids.update(view["hand"])
                ids.update(x.split()[0] for army in view["board"] for x in army)
    # 只嵌入这两局用到的译名，避免复制整个卡牌库。
    raw = json.dumps(data, ensure_ascii=False)
    used = {k: v for k, v in labels.items() if k in raw and len(k) > 1}
    ids.update(re.findall(r"[A-Za-z0-9]+(?:_[A-Za-z0-9]+)+", raw))
    used.update({k: names[k] for k in sorted(ids) if k in names})
    payload = json.dumps(dict(data, names=used), ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    return Path(__file__).with_suffix(".html").read_text(encoding="utf-8").replace("/*REPLAY*/null", payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("games", type=Path)
    parser.add_argument("turns", type=Path)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--compare", nargs=3, metavar=("NAME", "GAMES", "TURNS"),
                        help="对照同排表、同一对手下另一候选的两局原始动作")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    data = replay(read(args.games), read(args.turns), args.seed, args.candidate, args.baseline)
    if args.compare:
        name, games, turns = args.compare
        other = replay(read(Path(games)), read(Path(turns)), args.seed, name, args.baseline)
        data = compare_replays(data, other)
    html = render(data)
    with args.out.open("x", encoding="utf-8") as f:
        f.write(html)


if __name__ == "__main__":
    main()
