"""解析排表中的起始牌表。牌组合法性由创建对局的 ImportedDeck.Parse 检查。"""
import base64
from collections import Counter
from dataclasses import dataclass
from functools import cache
import json
from pathlib import Path


@dataclass
class Deck:
    format: int
    hero_class: str
    main: Counter[str]
    companions: Counter[tuple[str, str]]
    sideboards: Counter[tuple[str, str]]

    def key(self):
        # 牌表身份不包含英雄皮肤、导入顺序、流派命名或网站编号。
        return self.hero_class, frozenset(self.main.items()), frozenset(self.sideboards.items())


def similar_groups(decks):
    """同职业主牌至多换两张则连边，整个连通分量只归入一个切分。"""
    remaining = set(decks)
    groups = {}
    for root in sorted(decks):
        if root not in remaining:
            continue
        remaining.remove(root)
        pending = [root]
        while pending:
            label = pending.pop()
            groups[label] = root
            deck = decks[label]
            for name in list(remaining):
                other = decks[name]
                if deck.hero_class != other.hero_class:
                    continue
                overlap = (deck.main & other.main).total()
                if max(deck.main.total(), other.main.total()) - overlap <= 2:
                    remaining.remove(name)
                    pending.append(name)
    return groups


def read_plan(path, decks):
    """按种子保留双方顺序。多份排表可以共享同一套牌，标签冲突时停止。"""
    plan = json.loads(path.read_text(encoding="utf-8"))
    first, pairs = plan["First"], plan["Pairs"]
    labels = [row["Label"] for row in plan["Decks"]]
    if (type(first) is not int or first < 0 or not pairs or first + len(pairs) > 2**31
            or len(labels) < 2 or len(set(labels)) != len(labels)):
        raise ValueError(f"Invalid plan {path}")
    for entry in plan["Decks"]:
        deck = decode_deck(entry["Code"])
        if decks.setdefault(entry["Label"], deck) != deck:
            raise ValueError(f"Conflicting deck for {entry['Label']}")
    result = {}
    for seed, (a, b) in enumerate(pairs, first):
        if any(type(i) is not int or not 0 <= i < len(labels) for i in (a, b)):
            raise ValueError(f"Invalid deck index for seed {seed}")
        result[seed] = labels[a], labels[b]
    return result


def read_plans(paths, decks, reserved=()):
    pairs = {}
    seen = set(reserved)
    for path in paths:
        plan = read_plan(path, decks)
        overlap = seen.intersection(plan)
        if overlap:
            raise ValueError(f"Reused seed {min(overlap)} in {path}")
        pairs.update(plan)
        seen.update(plan)
    return pairs


def read_holdout(path):
    if path is None:
        return set()
    seeds = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(seeds, list) or not seeds or any(type(s) is not int or s < 0 for s in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError("Expected a nonempty JSON array of distinct held-out seeds")
    return set(seeds)


@cache
def _catalog():
    facts = Path(__file__).resolve().parents[1] / "fasterstone/facts/violet-hold-2026-09.json"
    data = json.loads(facts.read_text(encoding="utf-8"))
    classes = dict(enumerate("DEATHKNIGHT DRUID HUNTER MAGE PALADIN PRIEST ROGUE SHAMAN WARLOCK WARRIOR".split(), 1))
    classes[14] = "DEMONHUNTER"
    heroes = {64739: "WARRIOR"}  # ImportedDeck.Parse 支持的额外英雄外观
    cards, bundles = {}, {}
    for row in data["cards"] + data["overlay"]["cards"]:
        dbf, card, tags = row["dbf"], row["id"], dict(row["tags"])
        cards.setdefault(dbf, card)  # 与 Cards.FromAssetId 的首条记录规则一致
        if tags.get(202) == 3 and tags.get(199) in classes:
            heroes[dbf] = classes[tags[199]]
        if tags.get(4445):
            # 当前资料的同伴名均为主卡后跟 t 和可选编号，测试对照 FabledRules.Bundles。
            bundles[card] = card.rsplit("t", 1)[0]
    return heroes, cards, bundles


def decode_deck(code: str) -> Deck:
    """与 DeckCodeText 的 v1 编码对应，子卡计数的键为 (所属卡, 子卡)。"""
    if not 8 <= len(code) <= 1024:
        raise ValueError("Invalid deck code length")
    stream = iter(base64.b64decode(code, validate=True))

    def read(limit=2**31 - 1):
        value = 0
        for shift in range(0, 35, 7):
            byte = next(stream, None)
            if byte is None:
                raise ValueError("Truncated deck code")
            value |= (byte & 127) << shift
            if byte < 128:
                if value <= limit:
                    return value
                break
        raise ValueError("Invalid deck integer")

    if next(stream, None) != 0 or read() != 1:
        raise ValueError("Unsupported deck version")
    fmt = read()
    if fmt not in (1, 2) or read() != 1:
        raise ValueError("Expected a single Standard or Wild hero")
    heroes, cards, bundles = _catalog()
    hero = read()
    if hero not in heroes:
        raise ValueError(f"Unknown hero DBF {hero}")

    def card():
        dbf = read()
        if dbf not in cards or not dbf:
            raise ValueError(f"Unknown card DBF {dbf}")
        return cards[dbf]

    main, companions, sides = Counter(), Counter(), Counter()
    for copies in (1, 2, None):
        for _ in range(read(400)):
            name = card()
            count = copies or read(100)
            if not count:
                raise ValueError("Empty card entry")
            main[name] += count
    # 三张及以上时主牌写 (卡, 数量)，备牌写 (数量, 卡, 所属卡)。
    marker = next(stream, 0)
    if marker == 1:
        for copies in (1, 2, None):
            for _ in range(read(400)):
                count = copies or read(100)
                child, owner = card(), card()
                if not count or owner not in main:
                    raise ValueError(f"Invalid sideboard entry for {owner}")
                sides[owner, child] += count
    if marker not in (0, 1) or next(stream, None) is not None:
        raise ValueError("Unexpected deck extension")
    if not 1 <= sum(main.values()) <= 100 or sum(sides.values()) > 100:
        raise ValueError("Invalid deck counts")
    for child, owner in bundles.items():
        if owner in main:
            main.setdefault(child, 1)
        if main[child] != main[owner]:
            raise ValueError(f"Incomplete bundle {owner}")
        if child in main:
            companions[owner, child] = main[child]
    return Deck(fmt, heroes[hero], main, companions, sides)
