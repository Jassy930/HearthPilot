"""只用公开的回合、控制者、位置和匿名实体，核对手牌时间线。单文件限一局。"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
from xml.etree import ElementTree

from decision_probe_hand_age import hand_features

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from client.power_log_parser import PowerLogTracker, RE_POWER


def snapshot(index, turn, kind, visible):
    if any(pid not in (1, 2) for pid, _, _ in visible):
        raise ValueError(f"Missing hand controller at {index}")
    hands = []
    for seat in (1, 2):
        slots = sorted((slot, eid) for pid, slot, eid in visible if pid == seat)
        if [pos for pos, _ in slots] != list(range(1, len(slots) + 1)):
            raise ValueError(f"Missing or ambiguous hand position at {index}")
        hands.append(tuple(eid for _, eid in slots))
    return index, turn, kind, tuple(hands)


def power_snapshots(lines):
    tracker = PowerLogTracker()
    for i, line in enumerate(lines, 1):
        record = RE_POWER.search(line)
        if not record:
            continue
        body = record[1].strip()
        if body == "CREATE_GAME" and tracker.entities:
            raise ValueError("Expected one game per file")
        tracker.feed_line(line)
        if body.endswith("tag=STEP value=MAIN_ACTION"):
            kind = "MAIN_ACTION"
        elif body.startswith("BLOCK_START BlockType=") and tracker.block_depth == 1:
            kind = body.split()[1].split("=")[1]
            if kind not in ("PLAY", "ATTACK", "TRADE", "DECK_ACTION"):
                continue
        else:
            continue
        visible = [(e.itag("CONTROLLER"), e.itag("ZONE_POSITION"), e.id)
                   for e in tracker.entities.values() if e.tag("ZONE") == "HAND"]
        yield snapshot(i, tracker.event_turn, kind, visible)


def replay_snapshots(path):
    # HSReplay XML 只投影公开区域标签。枚举见 SabberStoneCore/src/Enums/Native.cs。
    root = ElementTree.parse(path).getroot()
    game, = root.findall("Game")
    outer = set(game)
    tags = defaultdict(dict)
    turn = 0
    for i, e in enumerate(root.iter()):
        kind = None
        if e.tag in ("FullEntity", "ShowEntity", "ChangeEntity"):
            eid = int(e.get("entity") or e.get("id"))
            for tag in e.findall("Tag"):
                if tag.get("tag") in ("49", "50", "263"):
                    tags[eid][tag.get("tag")] = int(tag.get("value"))
        elif e.tag == "HideEntity":
            tags[int(e.get("entity"))]["49"] = int(e.get("zone"))
        elif e.tag == "TagChange":
            eid, key = int(e.get("entity")), e.get("tag")
            if key in ("49", "50", "263"):
                tags[eid][key] = int(e.get("value"))
            elif eid == 1 and key == "20":
                turn = int(e.get("value"))
            elif eid == 1 and key == "19" and e.get("value") == "10":
                kind = "MAIN_ACTION"
        elif e.tag == "Block" and e in outer:
            kind = {"1": "ATTACK", "7": "PLAY", "13": "DECK_ACTION"}.get(e.get("type"))
        if kind:
            visible = [(t.get("50"), t.get("263", 0), eid) for eid, t in tags.items() if t.get("49") == 3]
            yield snapshot(i, turn, kind, visible)


def read_snapshots(path):
    if path.suffix == ".xml":
        yield from replay_snapshots(path)
    else:
        with path.open(encoding="utf-8-sig") as lines:
            yield from power_snapshots(lines)


def summarize(frames):
    if not frames or frames[0][1:3] != (1, "MAIN_ACTION"):
        raise ValueError("Missing first action phase")
    counts, examples = Counter(), {}
    first, active = {}, {}
    previous = ((), ())
    for i, turn, kind, hands in frames:
        counts[kind] += 1
        current = {}
        entered = 0 if i == frames[0][0] else turn
        for seat, (hand, prev) in enumerate(zip(hands, previous), 1):
            for eid in hand:
                first.setdefault(eid, entered)
                current[eid] = active[eid] if eid in prev else entered
            original = hand_features(turn, [first[x] for x in hand])
            residence = hand_features(turn, [current[x] for x in hand])
            flags = dict(reentered=any(x not in prev and first[x] < current[x] for x in hand),
                         reordered=[x for x in hand if x in prev] != [x for x in prev if x in hand],
                         gain_two=i != frames[0][0] and len(hand) >= len(prev) + 2,
                         different_age=original != residence)
            for label, hit in flags.items():
                counts[label] += hit
                if hit:
                    examples.setdefault(label, dict(index=i, turn=turn, seat=seat, size=len(hand),
                                                    first=original, residence=residence))
        active, previous = current, hands
    return dict(snapshots=len(frames), opening_counts=list(map(len, frames[0][-1])), counts=counts, examples=examples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Power.log 或 HSReplay XML")
    parser.add_argument("--other-view", type=Path, help="同一局的另一视角，核对每次手牌与位置")
    args = parser.parse_args()
    frames = list(read_snapshots(args.source))
    report = summarize(frames)
    if args.other_view:
        if [r[1:] for r in frames] != [r[1:] for r in read_snapshots(args.other_view)]:
            raise ValueError("Different public hand timelines")
        report["matched_views"] = len(frames)
    print(json.dumps(report, indent=2))
