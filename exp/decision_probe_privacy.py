"""一次读完双边轨迹，核对公开先验、历史、私有选择及双方同一时点的数量。只作事后审计。"""

import argparse
from collections import Counter
from functools import cache
import json
import math
from pathlib import Path

from card_semantics import CATALOG
from decision_probe import read_selected
from decision_probe_bindings import inspect_game as bindings
from decision_probe_own_deck import amounts, paired_decks
from decision_probe_visibility import peak_prior
from decision_probe_watfin import ANSWER, inspect_game as watfin
from deck_pool import decode_deck, read_plan
from opponent_posterior import HEROES


COIN_TAGS = {"JAIL_504t", "JAIL_504t2", "JAIL_504t3", "TAG_32318"}
OWN_OFFERS = {"TLC_515", "TLC_451", "TIME_701", "CATA_591e", "JAIL_734", "ICC_415", "UNG_029", "TRL_339"}
ENEMY_OFFERS = {"EDR_528", "TLC_521", "CAP_403", "BOT_435", "CFM_605"}
HAND_OFFERS = {"JAIL_303", "JAIL_851"}
DECK_CONDITIONS = {"EDR_256", "TIME_443", "TIME_448", "TIME_449", "TLC_110", "JAIL_035"}


def offer_source(steps, index):
    row = steps[index]
    action = row["Actions"][row["ChosenIdx"]]
    if action["ActionType"] != 4:
        return None
    source = action["SourceCardId"].removeprefix("CORE_")
    if source not in ("EDR_102t", "TIME_432"):
        return source if source in OWN_OFFERS or source in ENEMY_OFFERS or source in HAND_OFFERS else None
    # 同一个赠礼代理也用于不从牌库取牌的效果，只归因紧邻且同座同回合的实选。
    if not index:
        return None
    previous = steps[index - 1]
    if (previous["Seat"], previous["Turn"]) != (row["Seat"], row["Turn"]):
        return None
    last = previous["Actions"][previous["ChosenIdx"]]
    card = last["SourceCardId"]
    if source == "EDR_102t":
        return card if last["ActionType"] == 0 and card in ("EDR_856", "EDR_528") else None
    if card == source and last["ActionType"] in (0, 4):
        return "TIME_432/after_play" if last["ActionType"] == 0 else "TIME_432/after_choice"
    return None


def inverted_offer(left, right):
    # 对照 FairChoiceOrder。输入中的身材和费用已经截断，碰到相同边界值不能再凭下一列判断。
    a, b = left["Attrs"], right["Attrs"]
    for i, low, high in ((10, 0, 3), (0, -10, 10), (11, 0, 3), (2, -10, 10), (3, -10, 10)):
        if a[i] != b[i]:
            return a[i] > b[i]
        if a[i] in (low, high):
            return False
        if i == 10 and left["CardId"] != right["CardId"]:
            return left["CardId"] > right["CardId"]
    return (a[4:7], a[12:19]) > (b[4:7], b[12:19])


@cache
def secrets():
    data = json.loads(CATALOG.read_text(encoding="utf-8"))
    return {c["id"] for c in data["cards"] + data["overlay"]["cards"] if dict(c["tags"]).get(219)}


def population(directory, decks, expected):
    saved = directory / "population.json"
    if not saved.exists() and expected is None:
        return "plan", list(decks.values())
    codes = json.loads((saved if saved.exists() else expected).read_text(encoding="utf-8"))
    if not isinstance(codes, dict) or not codes:
        raise ValueError("Expected a nonempty population")
    if expected and codes != json.loads(expected.read_text(encoding="utf-8")):
        raise ValueError(f"Unexpected public population in {directory}")
    return ("saved" if saved.exists() else "supplied"), [decode_deck(code) for code in codes.values()]


def inspect_game(game, decks, prior, report, *, frozen_plays=False):
    counts, errors, review = report["coverage"], report["violations"], report["review"]
    counts["games"] += 1

    def note(counter, name, field, index, **details):
        counter[name] += 1
        if name not in report["first"]:
            report["first"][name] = dict(seed=game["Seed"], primary=game["Seat"], field=field, index=index, **details)

    for i, j, known, truth, extra, alias in paired_decks(game):
        counts["paired_eot"] += 1
        if extra:
            name = "deck_alias" if alias >= extra.total() else "deck_excess"
            note(review, name, "EotSamples", i, step=j, cursor=game["Steps"][j]["EventCursor"], extra=dict(extra))
        if known.total() > truth.total():
            note(errors, "oversized_deck", "EotSamples", i)
    found, _ = watfin(game)
    counts["watfin_choices"] += found["choices"]
    if found["exposed"]:
        note(errors, "watfin_games", "game", None)
    bound = Counter()
    bindings(game, decks, bound)
    counts["own_bindings"] += bound["own_tokens"]
    if bound["invalid_slots"] or bound["opponent_tokens"]:
        note(errors, "binding_games", "game", None)
    seat_decks = {game["Seat"]: decks[game["Primary"]], 3 - game["Seat"]: decks[game["Opponent"]]}
    heroes = {}
    for j, row in enumerate(game["Turn0Samples"]):
        seat = row["Seat"]
        value = row["State"]["Dense128"][127]
        hero = HEROES[round(value * 14)]
        if hero != seat_decks[3 - seat].hero_class or abs(value - round(value * 14) / 14) > 1e-6:
            note(errors, "opening_class", "Turn0Samples", j)
        heroes[seat] = hero
    if len(game["Turn0Samples"]) != 2 or set(heroes) != {1, 2}:
        raise ValueError(f"Expected two opening classes for seed {game['Seed']}")

    for seat in (1, 2):
        events = game[f"EventsSeat{seat}"]
        other = game[f"EventsSeat{3-seat}"]
        powers = set()
        # JAIL_430 可在开局复制莱恩，按两边实际触发数判断互换，不从提交的牌表猜测。
        llane = Counter(e["IsOwn"] for e in events if e["EventType"] == 12 and e["SourceCardId"] == "TIME_875t")
        for i, event in enumerate(events):
            if event["IsOwn"]:
                continue
            field = f"EventsSeat{seat}"
            kind, source, target = event["EventType"], event["SourceCardId"], event["TargetCardId"]
            if kind in (5, 8, 10):
                counts[f"private_{kind}"] += 1
                if source or target or event["TargetSide"]:
                    note(errors, "private_action", field, i)
                if kind == 5:
                    card = other[i]["SourceCardId"]
                    counts["power_choices"] += int(card in powers)
                    if card in ("BE_004", "EDR_449p", "JAIL_504", "JAIL_303", "JAIL_851", "TIME_041", "TIME_701"):
                        counts[f"choices/{card}"] += 1
            if event["TargetSide"] == 5 and target:
                note(errors, "private_hand_target", field, i)
            if kind == 4:
                counts["power_uses"] += 1
                if other[i]["SourceCardId"]:
                    powers.add(other[i]["SourceCardId"])
            if kind == 1:
                counts["enemy_plays"] += 1
                if other[i]["SourceCardId"] in secrets():
                    counts["secret_plays"] += 1
                    if source != "UNKNOWN_SECRET" or target:
                        note(errors, "secret_play", field, i)
                elif source != other[i]["SourceCardId"]:
                    note(review, "different_play_names", field, i)

        rows = [(s.get("EventCursor", 0), key, j, s) for key in ("Turn0Samples", "EotSamples", "Steps")
                for j, s in enumerate(game[key]) if s["Seat"] == seat]
        rows.sort(key=lambda r: r[0])
        seen, retracted, last = set(), set(), Counter()
        public = Counter()
        cursor = 0
        for end, key, j, row in rows:
            counts[key] += 1
            state = row["State"]
            dense = state["Dense128"]
            if any(dense[84:89]):
                note(errors, "hand_age", key, j)
            if dense[98]:
                note(errors, "aya_dense", key, j)
            if key == "Steps" and (source := offer_source(game["Steps"], j)):
                indexed = [(i, t) for i, t in enumerate(state["Tokens"], 1) if t["Zone"] == 8]
                offers = [t for _, t in indexed]
                counts[f"offers/{source}"] += 1
                expected = [(i, t["CardId"]) for i, t in indexed]
                actual = [(a["TargetTokenIdx"], a["TargetCardId"]) for a in row["Actions"]]
                if expected != actual or any(t["Slot"] != min(slot, 7) for slot, t in enumerate(offers)):
                    note(errors, f"offer_pointer/{source}", key, j, expected=expected, actual=actual)
                if any(inverted_offer(a, b) for a, b in zip(offers, offers[1:])):
                    note(errors, f"offer_order/{source}", key, j, offers=expected)
                if source not in HAND_OFFERS and len(offers) in (2, 3) and len({t["CardId"] for t in offers}) == len(offers):
                    sizes = {t["Zone"]: round(t["Attrs"][13] * 30) for t in state["Tokens"] if t["Zone"] in (1, 2)}
                    counts[f"offers/{source}/{len(offers)}"] += 1
                    # 仅定位可复放样本。展示数量与牌库总量相等不能证明存在暗序泄漏。
                    side = 2 if source in ENEMY_OFFERS or source == "TIME_432/after_choice" else 1
                    if source == "TIME_432/after_play" and sizes.get(1) == 0:
                        side = 2
                    if len(offers) == sizes.get(side):
                        note(review, f"offer_size_match/{source}", key, j, seat=seat, sizes=sizes,
                             offers=[(t["Slot"], t["CardId"]) for t in offers])
            for token in state["Tokens"]:
                zone, card, a = token["Zone"], token["CardId"], token["Attrs"]
                if zone == 3 and (card in ("EDR_524", "CAP_401") or card in DECK_CONDITIONS):
                    counts[f"conditional_hand/{card}"] += 1
                    if a[35]:
                        note(errors if card in ("EDR_524", "CAP_401") else review, f"highlight/{card}", key, j)
                roles = token.get("CompRoles", ())
                if zone in (2, 5, 7) and 5 in roles:
                    note(errors, "opponent_stored_spell", key, j, card=card)
                # PROXY_CTHUN 是按整局创建顺序分配的实体号，即使显示在本人一侧也不公开。
                if zone in (6, 7) and card == "TAG_434":
                    note(errors, "entity_id_tag", key, j, card=card, zone=zone)
                if zone != 7:
                    continue
                if a[0]:
                    counts["enemy_power"] += 1
                    if card == "BE_004p":
                        counts["rajh_power"] += 1
                    if roles or token.get("CompIds"):
                        note(errors, "power_components", key, j, card=card)
                if a[4] and card in COIN_TAGS:
                    note(errors, "aya_token", key, j)
                if card in ("TAG_4029", "TAG_4572", "TAG_4573"):
                    note(errors, "private_power_tag", key, j, card=card)
                if a[6] and card != "UNKNOWN_SECRET":
                    note(errors, "named_secret", key, j, card=card)
                if card in ("BE_044e", "JAIL_851e"):
                    counts[f"effects/{card}"] += 1
                    if any(a[8:11]) or 2 in roles:
                        note(review, "private_effect_data", key, j, card=card)

            delta = [e["SourceCardId"] for e in events[cursor:end] if e["EventType"] == 1 and not e["IsOwn"]]
            cursor = end
            if frozen_plays:
                # 只读本座公开前缀。同一张牌回手再打也计两次，不回查当前区域或起始牌表。
                public.update(card for card in delta if card and card not in ("UNKNOWN_SECRET", ANSWER))
                counts["frozen_rows"] += 1
                observed = amounts(state["OppPlayed"])
                if dict(observed) != public:
                    note(errors, "frozen_plays", key, j, seat=seat, cursor=end,
                         missing=public - observed, extra=observed - public)
                plays = tuple(public.items())
            else:
                plays = tuple((c["Id"], c["Count"]) for c in state["OppPlayed"])
            opening = key == "Turn0Samples"
            expected = 0. if opening else prior(heroes[seat], plays)
            error = abs(expected - dense[95])
            if not math.isfinite(error) or error > 1e-6 or (opening and plays):
                note(errors, "prior", key, j, expected=expected, observed=dense[95])
            report["max_prior_error"] = max(report["max_prior_error"], error)
            if opening:
                if llane[True]:
                    counts["llane_openings"] += 1
                    if llane[False]:
                        counts["llane_exchanges"] += 1
                    if amounts(state["OwnDeck"])["TIME_875t"] > llane[False]:
                        note(review, "llane_retained", key, j)
                continue
            counts["prior_rows"] += 1
            if key == "Steps" and (row.get("OppDeckCounts") is None or row.get("OppHandIds") is None):
                counts["unlabeled_steps"] += 1
            elif key == "Steps":
                enemy = next(t["Attrs"] for t in state["Tokens"] if t["Zone"] == 2)
                if (not math.isclose(enemy[13], sum(t["Count"] for t in row["OppDeckCounts"]) / 30, abs_tol=1e-6)
                        or not math.isclose(enemy[14], len(row["OppHandIds"]) / 10, abs_tol=1e-6)):
                    note(errors, "opponent_size", key, j)
            if frozen_plays:
                continue
            if dict(plays) != last:
                new = Counter(dict(plays))
                for card in new - last - Counter(delta):
                    # 延迟生效的法术、奥秘揭示和引擎代打都可能没有紧邻的同名动作。
                    if card in retracted:
                        name = "reappeared_play"
                    elif card in seen:
                        name = "delayed_play"
                    else:
                        name = "after_yogg" if "BE_009" in seen or "BE_009" in delta else "no_named_play"
                    note(review, name, key, j, card=card, cursor=end)
                if last - new:
                    retracted.update(last - new)
                    note(review, "retracted_play", key, j, cards=dict(last - new), cursor=end)
                last = new
            seen.update(delta)


def audit(directories, seeds=None, expected=None, *, frozen_plays=False):
    report = dict(coverage=Counter(), violations=Counter(), review=Counter(), first={}, pools=[], max_prior_error=0.)
    used = set()
    for directory in directories:
        decks = {}
        plan = read_plan(directory / "plan.json", decks)
        if used.intersection(plan):
            raise ValueError("Overlapping seed ranges")
        used.update(plan)
        source, candidates = population(directory, decks, expected)
        report["pools"].append(dict(source=source, size=len(candidates)))
        prior = peak_prior(candidates)
        selected = set(sorted(plan)[:seeds])
        for game in read_selected(directory, plan, selected, partial=seeds is not None):
            inspect_game(game, decks, prior, report, frozen_plays=frozen_plays)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline-dirs", type=Path, nargs="+", required=True, help="先通过原生完整性校验的双边训练轨迹")
    parser.add_argument("--seeds", type=int, help="每目录前 N 个种子，默认全片")
    parser.add_argument("--population", type=Path, help="独立给定的公开候选牌码，若轨迹附带候选则须一致")
    parser.add_argument("--frozen-plays", action="store_true", help="按本座公开前缀逐次核对对手出牌并独立重算先验")
    args = parser.parse_args()
    if args.seeds is not None and args.seeds < 1:
        parser.error("Expected positive --seeds")
    result = audit(args.offline_dirs, args.seeds, args.population, frozen_plays=args.frozen_plays)
    print(json.dumps(result, allow_nan=False, ensure_ascii=False, indent=2))
    if result["violations"]:
        raise SystemExit("Public input check failed")
