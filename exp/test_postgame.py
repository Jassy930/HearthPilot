import base64
from collections import Counter
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from postgame import (MODELS, POOL, SEARCH, check_match_mode, check_requests, check_setup, closed_game, load_answers, main,
                      read_code, render, review, review_summary, save_latest, submitted_deck)
from postgame_infer import check_policy
from test_deck_pool import encode


def fixture():
    def power(*items):
        return ["GameState.DebugPrintPower() - " + body for body in items]

    lines = power("CREATE_GAME", "GameEntity EntityID=1", "tag=TURN value=5", "tag=STEP value=MAIN_ACTION",
                  "Player EntityID=2 PlayerID=1 GameAccountId=[hi=42 lo=55]",
                  "tag=HERO_ENTITY value=20", "tag=CURRENT_PLAYER value=1", "tag=RESOURCES value=3",
                  "tag=FIRST_PLAYER value=1", "Player EntityID=3 PlayerID=2 GameAccountId=[hi=3 lo=5]",
                  "tag=HERO_ENTITY value=21", "tag=RESOURCES value=1")
    lines += ["GameState.DebugPrintGame() - PlayerID=1, PlayerName=Fixture#1234"]
    for eid, cid, kind, seat in ((20, "HERO_01", "HERO", 1), (21, "HERO_08", "HERO", 2),
                                 (22, "CS2_102", "HERO_POWER", 1), (23, "CS2_034", "HERO_POWER", 2)):
        lines += power(f"FULL_ENTITY - Creating ID={eid} CardID={cid}", "tag=ZONE value=PLAY",
                       f"tag=CONTROLLER value={seat}", f"tag=CARDTYPE value={kind}",
                       "tag=HEALTH value=30" if kind == "HERO" else "tag=COST value=2")
    for eid in (31, 32):
        lines += power(f"FULL_ENTITY - Creating ID={eid} CardID=CORE_EX1_606", "tag=ZONE value=HAND",
                       "tag=CONTROLLER value=1", "tag=CARDTYPE value=SPELL",
                       f"tag=ZONE_POSITION value={eid - 30}", "tag=COST value=2")
    for eid in range(40, 68):
        lines += power(f"FULL_ENTITY - Creating ID={eid} CardID=", "tag=CONTROLLER value=1", "tag=ZONE value=DECK")
    lines += power("FULL_ENTITY - Creating ID=99 CardID=", "tag=ZONE value=HAND", "tag=CONTROLLER value=2",
                   "tag=ZONE_POSITION value=1")
    for option in ("id=16", "option 0 type=END_TURN mainEntity= error=INVALID errorParam=",
                   "option 1 type=POWER mainEntity=[id=22] error=NONE errorParam=",
                   "option 2 type=POWER mainEntity=[id=31] error=NONE errorParam=",
                   "option 3 type=POWER mainEntity=[id=32] error=NONE errorParam="):
        lines.append("GameState.DebugPrintOptions() - " + option)
    lines.append("GameState.SendOption() - selectedOption=3 selectedSubOption=-1 selectedTarget=0 selectedPosition=0")
    lines += power("SHOW_ENTITY - Updating Entity=99 CardID=FUTURE", "TAG_CHANGE Entity=2 tag=PLAYSTATE value=WON",
                   "TAG_CHANGE Entity=GameEntity tag=STATE value=COMPLETE")
    return "\n".join(lines) + "\n"


def code(*, hogger=False):
    submitted = json.loads(POOL.read_text(encoding="utf-8"))["防战"]
    if hogger:
        return submitted
    # 通用夹具没有开局副本，将防战的 JAIL_384 换成 CORE_REV_990。
    raw = base64.b64decode(submitted)
    return base64.b64encode(raw.replace(base64.b64decode(encode(126002)), base64.b64decode(encode(111459)))).decode()


def choices():
    text = fixture()
    pre = "GameState.DebugPrintPower() - "
    offer = "GameState.DebugPrintEntityChoices() - "
    start = text.index("GameState.DebugPrintOptions")
    end = text.index("GameState.DebugPrintPower() - SHOW_ENTITY")
    mull = [pre + "SHOW_ENTITY - Updating Entity=40 CardID=DINO_401", pre + "tag=ZONE value=HAND",
            pre + "tag=ZONE_POSITION value=3", pre + "tag=COST value=8",
            pre + "TAG_CHANGE Entity=GameEntity tag=STEP value=BEGIN_MULLIGAN",
            pre + "TAG_CHANGE Entity=2 tag=MULLIGAN_STATE value=INPUT",
            offer + "id=1 Player=Fixture#1234 ChoiceType=MULLIGAN CountMin=0 CountMax=3",
            offer + "Entities[0]=[id=31 cardId=CORE_EX1_606 player=1]",
            offer + "Entities[1]=[id=32 cardId=CORE_EX1_606 player=1]",
            offer + "Entities[2]=[id=40 cardId=DINO_401 player=1]",
            "GameState.SendChoices() - id=1",
            pre + "TAG_CHANGE Entity=2 tag=MULLIGAN_STATE value=DONE",
            pre + "TAG_CHANGE Entity=40 tag=ZONE value=DECK",
            pre + "TAG_CHANGE Entity=GameEntity tag=STEP value=MAIN_ACTION"]
    discover = [pre + "TAG_CHANGE Entity=32 tag=ZONE value=GRAVEYARD",
                pre + "TAG_CHANGE Entity=2 tag=RESOURCES_USED value=2",
                pre + "FULL_ENTITY - Creating ID=72 CardID=CORE_EX1_606", pre + "tag=ZONE value=SETASIDE", pre + "tag=COST value=2",
                pre + "FULL_ENTITY - Creating ID=73 CardID=CORE_EX1_391", pre + "tag=ZONE value=SETASIDE", pre + "tag=COST value=1",
                pre + "FULL_ENTITY - Creating ID=74 CardID=CATA_581", pre + "tag=ZONE value=SETASIDE", pre + "tag=COST value=5",
                offer + "id=43 Player=Fixture#1234 ChoiceType=GENERAL CountMin=1 CountMax=1",
                offer + "Source=[id=71 cardId=CORE_BAR_541 player=1]",
                offer + "Entities[0]=[id=72 cardId=CORE_EX1_606 player=1]",
                offer + "Entities[1]=[id=73 cardId=CORE_EX1_391 player=1]",
                offer + "Entities[2]=[id=74 cardId=CATA_581 player=1]",
                "GameState.SendChoices() - id=43"]
    return text[:start] + "\n".join(mull) + "\n" + text[start:end] + "\n".join(discover) + "\n" + text[end:]


def power(*lines):
    return "".join("GameState.DebugPrintPower() - " + line + "\n" for line in lines)


def hogger_game(draw=77, creator=61):
    text = (choices().replace("TURN value=5", "TURN value=1").replace("STEP value=MAIN_ACTION", "STEP value=BEGIN_DRAW", 1)
            .replace(power("tag=RESOURCES value=1"), "")
            .replace("tag=RESOURCES value=3", "tag=RESOURCES value=1")
            .replace("ID=31 CardID=CORE_EX1_606", "ID=31 CardID=TLC_602")
            .replace("id=31 cardId=CORE_EX1_606", "id=31 cardId=TLC_602")
            .replace(power("tag=ZONE_POSITION value=1", "tag=COST value=2"),
                     power("tag=ZONE_POSITION value=1", "tag=COST value=1"))
            .replace("selectedOption=3", "selectedOption=2"))
    text = text[:text.index(power("TAG_CHANGE Entity=32 tag=ZONE value=GRAVEYARD"))]
    text += power("TAG_CHANGE Entity=2 tag=PLAYSTATE value=WON", "TAG_CHANGE Entity=GameEntity tag=STATE value=COMPLETE")
    for eid in (22, 32):
        text = text.replace(f"mainEntity=[id={eid}] error=NONE", f"mainEntity=[id={eid}] error=REQ_NOT_ENOUGH_MANA")
    opening = power("TAG_CHANGE Entity=3 tag=MULLIGAN_STATE value=DONE")
    # 通用夹具已有 99 号手牌，后手此时共四张起手牌和一枚币。
    for eid in range(101, 105):
        opening += power(f"FULL_ENTITY - Creating ID={eid} CardID=", "tag=ZONE value=HAND",
                         "tag=CONTROLLER value=2", f"tag=ZONE_POSITION value={eid - 99}")
    for eid in (96, *range(110, 135)):
        opening += power(f"FULL_ENTITY - Creating ID={eid} CardID=", "tag=ZONE value=DECK", "tag=CONTROLLER value=2")
    for eid, card in ((60, "EDR_000"), (61, "JAIL_384")):
        opening += power(f"BLOCK_START BlockType=TRIGGER Entity={eid} EffectIndex=3",
                         f"SHOW_ENTITY - Updating Entity={eid} CardID={card}", "tag=ZONE value=DECK",
                         "tag=CONTROLLER value=1", "tag=ELITE value=1", "BLOCK_END",
                         f"BLOCK_START BlockType=TRIGGER Entity={eid} TriggerKeyword=START_OF_GAME_KEYWORD")
        if eid == 60:
            opening += power("TAG_CHANGE Entity=2 tag=MAXRESOURCES value=15", "TAG_CHANGE Entity=3 tag=MAXRESOURCES value=15")
        else:
            # 公开回放 f3_opponent_chainbreaker_hogger 同块另有四个暂存实体。
            for i in range(76, 87):
                opening += power(f"FULL_ENTITY - Creating ID={i} CardID=",
                                 "tag=ZONE value=" + ("DECK" if i < 83 else "SETASIDE"), "tag=CONTROLLER value=1")
        opening += power(f"HIDE_ENTITY - Entity={eid} tag=ZONE value=DECK", "BLOCK_END")
    opening += power("TAG_CHANGE Entity=GameEntity tag=STEP value=MAIN_READY",
                     f"SHOW_ENTITY - Updating Entity={draw} CardID=EDR_856", "tag=ZONE value=HAND",
                     "tag=CONTROLLER value=1", "tag=CARDTYPE value=MINION", "tag=ZONE_POSITION value=4",
                     "tag=COST value=4", f"tag=CREATOR value={creator}")
    return text.replace(power("TAG_CHANGE Entity=40 tag=ZONE value=DECK"), opening)


class PostgameTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.log = Path(tmp.name) / "Power.log"
        self.log.write_text(fixture(), encoding="utf-8")

    def test_preflight_reads_only_config_and_deck(self):
        cfg, deck = self.log.with_name("log.config"), self.log.with_name("own.txt")
        deck.write_text("# demo\n" + code(hogger=True))
        good = "[Power]\nFilePrinting=true\nVerbose=true\nLogLevel=1\n[Other]\nkeep=true\n"
        cfg.write_text(good, encoding="utf-8-sig")
        checked = check_setup(cfg, deck)
        self.assertEqual(checked.hero_class, "WARRIOR")
        self.assertEqual(checked.main["JAIL_384"], 1)
        for key in ("Power", "FilePrinting", "Verbose", "LogLevel"):
            bad = good.replace(key, "missing")
            cfg.write_text(bad)
            with self.assertRaisesRegex(ValueError, "Power"):
                check_setup(cfg, deck)
            self.assertEqual(cfg.read_text(), bad)

    def test_hogger_after_both_mulligans_accounts_for_the_whole_batch_once(self):
        submitted = code(hogger=True)
        copies = Counter("BE_009 BE_055 BE_557 DINO_401 EDR_000 EDR_856 TLC_602".split())
        expected = submitted_deck(submitted).main + copies - Counter("TLC_602 CORE_EX1_606 DINO_401 EDR_856".split())
        for context in (False, True):
            for draw, creator in ((41, 0), (77, 0), (77, 61), (82, 77)):
                text = hogger_game(draw, creator)
                self.log.write_text(text)
                requests, rows = review(self.log, 1, submitted, deck_context=context)
                with self.subTest(context=context, draw=draw, creator=creator):
                    self.assertEqual([row["kind"] for row in rows], ["mulligan", "advise"], rows)
                    mull, play = map(json.loads, requests)
                    self.assertEqual(mull["deckCode"], submitted)
                    self.assertNotIn("ownDeckRemaining", mull)
                    self.assertEqual(play["deckCode"], submitted)
                    self.assertEqual((play["ownHero"]["baseMana"], play["enemyHero"]["baseMana"]), (1, 0))
                    self.assertEqual((play["enemyHandCount"], play["enemyDeckCount"]), (5, 26))
                    self.assertEqual(Counter(play["ownDeckRemaining"]), expected)
                    self.assertEqual([e["sourceCardId"] for e in play["historyEvents"] if e["eventType"] == 12],
                                     ["EDR_000", "JAIL_384"])
                    self.log.write_text(text.replace("ID=99 CardID=", "ID=99 CardID=TIME_875t")
                                        .replace("ID=96 CardID=", "ID=96 CardID=JAIL_384")
                                        .replace("value=WON", "value=LOST"))
                    self.assertEqual(review(self.log, 1, submitted, deck_context=context)[0], requests)

    def test_hogger_copy_returns_and_leaves_without_recounting_the_batch(self):
        text = hogger_game()
        end = power("TAG_CHANGE Entity=2 tag=PLAYSTATE value=WON")
        options = text[text.index("GameState.DebugPrintOptions() - id=16"):text.index(end)]
        follow = (power("TAG_CHANGE Entity=77 tag=ZONE value=DECK") + options.replace("id=16", "id=17")
                  + power("TAG_CHANGE Entity=77 tag=ZONE value=HAND") + options.replace("id=16", "id=18"))
        self.log.write_text(text.replace(end, follow + end))
        requests, rows = review(self.log, 1, code(hogger=True), deck_context=True)
        self.assertEqual([r["kind"] for r in rows], ["mulligan", "advise", "advise", "advise"], rows)
        before, returned, after = (Counter(json.loads(q)["ownDeckRemaining"]) for q in requests[1:])
        self.assertEqual(before, after)
        self.assertEqual(before["EDR_856"], 1)
        self.assertEqual(returned, before + Counter(EDR_856=1))

    def test_hogger_incomplete_or_ambiguous_opening_preserves_only_the_mulligan(self):
        text = hogger_game()
        trigger = power("BLOCK_START BlockType=TRIGGER Entity=61 TriggerKeyword=START_OF_GAME_KEYWORD")
        ready = power("TAG_CHANGE Entity=GameEntity tag=STEP value=MAIN_READY")
        extra = power("FULL_ENTITY - Creating ID=97 CardID=", "tag=ZONE value=DECK", "tag=CONTROLLER value=1")
        last = power("FULL_ENTITY - Creating ID=82 CardID=", "tag=ZONE value=DECK", "tag=CONTROLLER value=1")
        for case, bad in {
            "no trigger": choices(),
            "missing keyword": text.replace(trigger, power("BLOCK_START BlockType=TRIGGER Entity=61")),
            "other seat": text.replace(trigger, trigger.replace("Entity=61", "Entity=99")),
            "too early": text.replace("Entity=3 tag=MULLIGAN_STATE value=DONE", "Entity=3 tag=MULLIGAN_STATE value=INPUT"),
            "late": text.replace(trigger, ready + trigger),
            "duplicate": text.replace(ready, trigger + power("BLOCK_END") + ready),
            "missing": text.replace(last, ""),
            "nested": text.replace(last, power("BLOCK_START BlockType=TRIGGER Entity=40") + last + power("BLOCK_END")),
            "mixed": text.replace(trigger, extra + trigger),
            "after": text.replace(ready, extra + ready),
            "moved from setaside": text.replace(last, last.replace("value=DECK", "value=SETASIDE") +
                                                power("TAG_CHANGE Entity=82 tag=ZONE value=DECK")),
            "changed original": text.replace(trigger, power("CHANGE_ENTITY - Updating Entity=60 CardID=BE_557") + trigger),
            "wrong undrawn copy": text.replace("ID=82 CardID=", "ID=82 CardID=CORE_EX1_391"),
            "same copy twice": text.replace("ID=82 CardID=", "ID=82 CardID=EDR_856"),
            "repeated slot": text.replace(last, last + last),
            "unrecognized copy": text.replace("CardID=EDR_856", "CardID=CORE_EX1_391"),
            "control changed": text.replace(ready, ready + power("TAG_CHANGE Entity=41 tag=CONTROLLER value=2") + extra),
            "control restored": text.replace(ready, ready + power("TAG_CHANGE Entity=77 tag=CONTROLLER value=2",
                                                                  "TAG_CHANGE Entity=77 tag=CONTROLLER value=1")),
            "same total": text.replace(last, "").replace(ready, extra + ready),
        }.items():
            self.log.write_text(bad)
            requests, rows = review(self.log, 1, code(hogger=True), deck_context=True)
            with self.subTest(case=case):
                self.assertEqual([json.loads(r)["type"] for r in requests], ["mulligan"], rows)
                self.assertIn("霍格", rows[1]["skip"])

    def test_beatrix_copies_are_drawable_before_mulligan_and_counted_once(self):
        with (POOL.parents[1] / "native/hsguru-37.2.2-20261214.tsv").open() as f:
            submitted = next(r["code"] for r in csv.DictReader(f, delimiter="\t") if r["id"] == "40753372")
        power = "GameState.DebugPrintPower() - "
        slots = "".join(f"{power}FULL_ENTITY - Creating ID={i} CardID=\n{power}tag=CONTROLLER value=1\n"
                        f"{power}tag=ZONE value=DECK\n" for i in range(80, 90))
        text = (choices().replace("HERO_01", "HERO_04").replace("CS2_102", "CS2_101")
                .replace("CORE_EX1_606", "CORE_ICC_038").replace("DINO_401", "JAIL_328")
                .replace(power + "SHOW_ENTITY - Updating Entity=40", slots + power + "SHOW_ENTITY - Updating Entity=40")
                .replace("ID=41 CardID=", "ID=41 CardID=JAIL_397"))
        for creator in (0, 41):
            for keep in (False, True):
                hand = text.replace("tag=COST value=8", f"tag=COST value=2\n{power}tag=CREATOR value={creator}")
                if keep:
                    hand = hand.replace(power + "TAG_CHANGE Entity=40 tag=ZONE value=DECK\n", "")
                    hand = hand.replace("tag=RESOURCES_USED value=2", "tag=RESOURCES_USED value=2\n"
                                        + power + "TAG_CHANGE Entity=40 tag=ZONE_POSITION value=2")
                with self.subTest(creator=creator, keep=keep):
                    self.log.write_text(hand)
                    requests, rows = review(self.log, 1, submitted, deck_context=True)
                    self.assertEqual([r["kind"] for r in rows], ["mulligan", "advise", "choose"], rows)
                    offer, play, pick = map(json.loads, requests)
                    self.assertEqual(offer["offered"][-1]["cardId"], "JAIL_328")
                    for req in (play, pick):
                        self.assertEqual(req["deckCode"], submitted)
                        self.assertEqual(len(req["ownDeckRemaining"]), 38 - keep)
                        self.assertEqual(req["ownDeckRemaining"].count("JAIL_328"), 10 - keep)
                    self.log.write_text(hand.replace("ID=99 CardID=", "ID=99 CardID=JAIL_328"))
                    self.assertEqual(review(self.log, 1, submitted, deck_context=True)[0], requests)
        self.log.write_text(hand.replace("tag=CREATOR value=41", "tag=CREATOR value=99"))
        self.assertEqual(len(review(self.log, 1, submitted)[0]), 1)
        self.log.write_text(hand.replace("tag=CREATOR value=41", "tag=CREATOR value=99")
                            .replace("ID=99 CardID=", "ID=99 CardID=JAIL_397"))
        self.assertEqual(len(review(self.log, 1, submitted)[0]), 1)

    def test_preflight_checks_complete_main_and_sideboard_before_the_game(self):
        deck = self.log.with_name("own.txt")
        with (POOL.parents[1] / "native/hsguru-37.2.2-20261214.tsv").open() as f:
            pool = {r["id"]: r["code"] for r in csv.DictReader(f, delimiter="\t")}
        for valid in [*pool.values(), *json.loads(POOL.read_text()).values()]:
            deck.write_text(valid)
            self.assertEqual(read_code(deck), valid)

        # 去掉唯一备牌，保留合法的牌码结构和 30 张主牌。
        raw = base64.b64decode(pool["40753372"])
        suffix = base64.b64decode(encode(1, 1, 126618, 126621, 0, 0))
        self.assertTrue(raw.endswith(suffix))
        no_side = base64.b64encode(raw[:-len(suffix)] + b"\0").decode()
        duplicate = base64.b64encode(raw[:-len(suffix)] + base64.b64decode(encode(1, 1, 126621, 126621, 0, 0))).decode()
        for text, reason in [(encode(0, 1, 2, 1, 7, 1, 9, 0, 0), "主牌"), (no_side, "备牌"),
                             (duplicate, "同时出现在主牌")]:
            deck.write_text(text)
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                read_code(deck)
            with self.subTest(review=reason), self.assertRaisesRegex(ValueError, reason):
                review(self.log, 1, text)

    def test_unknown_opening_copies_and_unrestored_sideboard(self):
        pool = json.loads(POOL.read_text(encoding="utf-8"))
        for name, hero, reason, keep in (("脏牧", "HERO_09", "裂魂者", 0), ("恩佐斯机械猎", "HERO_05", "下水道", 1)):
            deck = submitted_deck(pool[name])
            pair = next(c for c, n in deck.main.items() if n == 2)
            third = next(c for c in deck.main if c != pair)
            self.log.write_text(choices().replace("HERO_01", hero).replace("CORE_EX1_606", pair)
                                .replace("DINO_401", third))
            reqs, rows = review(self.log, 1, pool[name], deck_context=True)
            with self.subTest(name=name):
                self.assertEqual([json.loads(r)["type"] for r in reqs], ["mulligan"] * keep)
                self.assertTrue(all(reason in r.get("skip", "") for r in rows[keep:]))
                check_requests(reqs, ("lexquery100", "r12a"))
            for kind in ("mulligan", "advise", "choose")[keep:]:
                raw = json.dumps(dict(type=kind, deckCode=pool[name], hasCoin=False, weWentFirst=True))
                with self.subTest(name=name, kind=kind), self.assertRaisesRegex(ValueError, reason):
                    check_requests([raw], ("b100", "r12a"))

    def test_rejects_partial_and_does_not_stitch_across_game_boundaries(self):
        self.log.write_text(fixture().split("SHOW_ENTITY")[0] + "\n" + fixture(), encoding="utf-8")
        with self.assertRaises(ValueError):
            closed_game(self.log, 1)
        self.assertEqual(len(review(self.log, 2, code())[0]), 1)
        with self.assertRaises(ValueError):
            closed_game(self.log, 3)

    def test_standard_deck_does_not_prove_ranked_standard_game(self):
        mark = "GameState.DebugPrintGame() - "
        ranked = mark + "GameType=GT_RANKED\n" + mark + "FormatType=FT_STANDARD\n"
        sample = fixture().replace(mark, ranked + mark)
        self.assertFalse(check_match_mode(closed_game(self.log, 1)))
        for variant, other in (("casual", sample.replace("GT_RANKED", "GT_CASUAL")),
                               ("wild", sample.replace("FT_STANDARD", "FT_WILD")),
                               ("conflict", sample.replace(ranked, ranked + mark + "GameType=GT_CASUAL\n"))):
            self.log.write_text(other + sample)
            self.assertFalse(review(self.log, 1)[0])
            with self.subTest(mode=variant), self.assertRaisesRegex(ValueError, "标准天梯"):
                review(self.log, 1, code())
            self.assertTrue(check_match_mode(closed_game(self.log, 2)))
            self.assertEqual(len(review(self.log, 2, code())[0]), 1)

    def test_saves_only_the_last_complete_game_of_the_latest_session(self):
        old, new = (self.log.parent / f"Hearthstone_{n}" for n in (1, 2))
        folder = self.log.parent / "out"
        old.mkdir()
        new.mkdir()
        (old / "Power.log").write_text(fixture())
        with self.assertRaises(ValueError):
            save_latest(self.log.parent, folder)
        power = new / "Power.log"
        power.write_text(fixture() + fixture().split("SHOW_ENTITY")[0])
        with self.assertRaises(ValueError):
            save_latest(self.log.parent, folder)
        self.assertFalse(folder.exists())
        power.write_text(fixture().replace("Fixture#", "Earlier#") + fixture() + "extra\n")
        dest = save_latest(self.log.parent, folder)
        self.assertEqual((dest / "Power.log").read_text(), fixture())
        self.assertEqual(dest.stat().st_mode & 0o777, 0o700)
        note = folder / "deck.txt"
        note.write_text("### demo\n\n" + code() + "\n# end\n")
        self.assertEqual(read_code(note), code())
        note.write_text(code() + "\n" + code())
        with self.assertRaises(ValueError):
            read_code(note)
        note.write_text("a single unrelated line")
        with self.assertRaisesRegex(ValueError, "无法解析"):
            read_code(note)

    def test_other_installation_can_have_newer_session_without_power_log(self):
        a, b = (self.log.parent / d for d in ("a", "b"))
        old, new = a / "Hearthstone_1", b / "Hearthstone_2"
        old.mkdir(parents=True)
        new.mkdir(parents=True)
        (old / "Power.log").write_text(fixture().replace("Fixture#", "Older#"))
        out = self.log.parent / "archive"
        with patch("postgame.log_roots", return_value=[a, b]):
            with self.assertRaisesRegex(ValueError, "未生成"):
                save_latest(None, out)
            (new / "Power.log").write_text(fixture())
            dest = save_latest(None, out)
            self.assertEqual((dest / "Power.log").read_text(), fixture())
            (a / new.name).mkdir()
            with self.assertRaisesRegex(ValueError, "无法区分"):
                save_latest(None, out)

    def test_only_prefix_and_no_player_names_or_private_cards(self):
        original, rows = review(self.log, 1, code())
        self.assertEqual(len(original), 1)
        self.assertEqual(rows[0]["actual"]["source"], 32)
        for text in ("Fixture#", "FUTURE", "GameAccountId", "selectedOption", "PLAYSTATE", "enemyHandIds"):
            self.assertNotIn(text, original[0])
        self.assertEqual(json.loads(original[0])["enemyHandCount"], 1)
        changed = fixture().replace("FUTURE", "OTHER").replace("WON", "LOST").replace(
            "selectedOption=3", "selectedOption=2").replace("ID=99 CardID=", "ID=99 CardID=PRIVATE")
        self.log.write_text(changed, encoding="utf-8")
        requests, rows = review(self.log, 1, code())
        self.assertEqual(requests, original)
        self.assertEqual(rows[0]["actual"]["source"], 31)

    def test_no_default_deck_or_silent_placeholders(self):
        self.assertEqual(review(self.log, 1)[0], [])
        self.log.write_text(fixture().replace("ID=32 CardID=CORE_EX1_606", "ID=32 CardID=UNKNOWN"))
        self.assertEqual(review(self.log, 1, code())[0], [])

    def test_generated_card_is_not_the_clients_deck_placeholder(self):
        power = "GameState.DebugPrintPower() - "
        marker = "GameState.DebugPrintOptions() - id=16"
        for cid in ("", "UNKNOWN", "INVALID", "UNKNOWN_SECRET", "CS2_182"):
            generated = (f"{power}FULL_ENTITY - Creating ID=95 CardID={cid}\n"
                         f"{power}tag=ZONE value=DECK\n{power}tag=CONTROLLER value=1\n"
                         f"{power}tag=CREATOR value=31\n")
            self.log.write_text(choices().replace(marker, generated + marker))
            for context in (False, True):
                with self.subTest(card=cid, context=context):
                    requests, rows = review(self.log, 1, code(), deck_context=context)
                    if cid == "CS2_182":
                        self.assertEqual(len(requests), 3)
                        for req in map(json.loads, requests[1:]):
                            self.assertEqual(len(req["ownDeckRemaining"]), 29)
                            self.assertEqual(req["ownDeckRemaining"].count(cid), 1)
                    else:
                        self.assertEqual(len(requests), 1)
                        self.assertTrue(all("skip" in row for row in rows[1:]))

    def test_transformed_hand_card_keeps_its_original_deck_debit(self):
        submitted = json.loads(POOL.read_text(encoding="utf-8"))["艾雅贼"]
        text = (fixture().replace("HERO_01", "HERO_03").replace("CS2_102", "CS2_083b")
                .replace("ID=31 CardID=CORE_EX1_606", "ID=31 CardID=CORE_RLK_567")
                .replace("ID=32 CardID=CORE_EX1_606", "ID=32 CardID=CORE_EX1_145")
                .replace("GameState.DebugPrintOptions() - option 3 type=POWER mainEntity=[id=32] error=NONE errorParam=\n", "")
                .replace("selectedOption=3", "selectedOption=0"))
        actions = ["TAG_CHANGE Entity=31 tag=COST value=0", "TAG_CHANGE Entity=32 tag=COST value=0",
                   "BLOCK_START BlockType=PLAY Entity=[id=32 zone=HAND cardId=CORE_EX1_145 player=1]",
                   "TAG_CHANGE Entity=32 tag=ZONE value=GRAVEYARD",
                   "CHANGE_ENTITY - Updating Entity=31 CardID=CORE_EX1_145", "tag=COST value=0", "BLOCK_END"]
        marker = "GameState.DebugPrintOptions() - id=16"
        for zone in ("HAND", "DECK", "GRAVEYARD"):
            extra = [] if zone == "HAND" else [f"TAG_CHANGE Entity=31 tag=ZONE value={zone}"]
            events = "".join("GameState.DebugPrintPower() - " + row + "\n" for row in actions + extra)
            self.log.write_text(text.replace(marker, events + marker))
            for context in (False, True):
                with self.subTest(zone=zone, context=context):
                    requests, rows = review(self.log, 1, submitted, deck_context=context)
                    self.assertEqual(len(requests), 1, rows)
                    req = json.loads(requests[0])
                    self.assertEqual([x["cardId"] for x in req["ownHand"]], ["CORE_EX1_145"] if zone == "HAND" else [])
                    left = req["ownDeckRemaining"]
                    returned = int(zone == "DECK")
                    self.assertEqual((len(left), left.count("CORE_RLK_567"), left.count("CORE_EX1_145")),
                                     (28 + returned, 0, 1 + returned))

    def test_confirmed_deck_preserves_the_full_visible_prefix_only(self):
        power = "GameState.DebugPrintPower() - "
        attack = power + "BLOCK_START BlockType=ATTACK Entity=20 EffectCardId= EffectIndex=-1 Target=21 SubOption=-1\n"
        attack += power + "BLOCK_END\n"
        marker = "GameState.DebugPrintOptions() - id=16"
        log = choices().replace(marker, attack * 257 + marker)
        self.log.write_text(log)
        old = list(map(json.loads, review(self.log, 1, code())[0]))
        self.assertEqual(len(old[1]["historyEvents"]), 256)
        self.assertTrue(all("postgameDeckConfirmed" not in q and "postgameHistoryComplete" not in q for q in old))
        full, _ = review(self.log, 1, code(), deck_context=True)
        mull, ordinary, choice = map(json.loads, full)
        self.assertEqual(mull["historyEvents"], [])
        for req in (mull, ordinary, choice):
            self.assertTrue(req["postgameDeckConfirmed"] and req["postgameHistoryComplete"])
            self.assertEqual((req["matchId"], req["deckCode"]), (0, code()))
        for req in (ordinary, choice):
            self.assertEqual(len(req["historyEvents"]), 257)
            self.assertEqual(req["historyEvents"][1:], old[1]["historyEvents"])
        self.log.write_text(log.replace("FUTURE", "LATER").replace("ID=99 CardID=", "ID=99 CardID=HIDDEN")
                            .replace("selectedOption=3", "selectedOption=2").replace("WON", "LOST"))
        self.assertEqual(review(self.log, 1, code(), deck_context=True)[0], full)
        with self.assertRaises(ValueError):
            review(self.log, 1, deck_context=True)

    def test_private_hand_and_deck_cannot_change_enemy_progress(self):
        prefix = "GameState.DebugPrintPower() - "
        for zone in ("HAND", "DECK"):
            log = fixture().replace("ID=99 CardID=\n" + prefix + "tag=ZONE value=HAND",
                                    "ID=99 CardID=\n" + prefix + "tag=ZONE value=" + zone)
            self.log.write_text(log)
            before, _ = review(self.log, 1, code())
            self.assertEqual(len(before), 1)
            hidden = (f"\n{prefix}tag=CONTROLLER value=2\n{prefix}tag=ZONE value=PLAY\n"
                      f"{prefix}SHOW_ENTITY - Updating Entity=99 CardID=BE_013\n"
                      f"{prefix}HIDE_ENTITY - Entity=99 tag=ZONE value={zone}")
            for card in ("BE_013", "BE_013t2e1", hidden):
                options = "GameState.DebugPrintOptions() - id=16"
                text = log.replace("ID=99 CardID=", "ID=99 CardID=" + card).replace(
                    options, prefix + "TAG_CHANGE Entity=99 tag=COST value=3\n" + options)
                self.log.write_text(text)
                self.assertEqual(review(self.log, 1, code())[0], before)

    def test_wrong_deck_rejected_after_mulligan_even_if_bad_card_is_returned(self):
        self.log.write_text(choices())
        wrong = json.loads(POOL.read_text(encoding="utf-8"))["海盗战"]
        requests, rows = review(self.log, 1, wrong)
        self.assertEqual(requests, [])
        self.assertEqual([r["skip"] for r in rows], ["起手与牌表不符"] * 3)

    def test_mulligan_identity_conflict_invalidates_later_deck_accounting(self):
        offer = "Entities[2]=[id=40 cardId=DINO_401"
        send = "GameState.SendChoices() - id=1"
        reveal = power("SHOW_ENTITY - Updating Entity=40 CardID=CORE_EX1_391", "tag=COST value=1")
        for hogger, text in ((False, choices()), (True, hogger_game())):
            for order, bad in (
                ("reveal first", text.replace(offer, "Entities[2]=[id=40 cardId=CORE_EX1_391")),
                ("offer first", text.replace("Entity=40 CardID=DINO_401", "Entity=40 CardID=")
                                    .replace(send, reveal + send)),
            ):
                self.log.write_text(bad)
                for context in (False, True):
                    with self.subTest(hogger=hogger, order=order, context=context):
                        requests, rows = review(self.log, 1, code(hogger=hogger), deck_context=context)
                        self.assertEqual(len(requests), 0)
                        self.assertEqual([row.get("skip") for row in rows],
                                         ["换牌候选与手牌牌号冲突"] * (2 if hogger else 3))

    def test_mulligan_missing_id_and_changes_after_send(self):
        text = choices()
        self.log.write_text(text)
        baseline, _ = review(self.log, 1, code())
        for field in ("Entity=40 CardID=", "id=40 cardId="):
            self.log.write_text(text.replace(field + "DINO_401", field))
            self.assertEqual(review(self.log, 1, code())[0], baseline)
        returned = power("TAG_CHANGE Entity=40 tag=ZONE value=DECK")
        played = power("TAG_CHANGE Entity=32 tag=ZONE value=GRAVEYARD")
        for eid, events in (
            (41, returned + power("SHOW_ENTITY - Updating Entity=41 CardID=CORE_EX1_391",
                                  "tag=ZONE value=HAND", "tag=ZONE_POSITION value=3", "tag=COST value=1")),
            (40, power("CHANGE_ENTITY - Updating Entity=40 CardID=CORE_EX1_391", "tag=COST value=1")),
        ):
            self.log.write_text(text.replace(returned, events).replace(
                played, played + power(f"TAG_CHANGE Entity={eid} tag=ZONE_POSITION value=2")))
            requests, rows = review(self.log, 1, code())
            self.assertEqual(requests[0], baseline[0])
            self.assertEqual([r["kind"] for r in rows], ["mulligan", "advise", "choose"])
            play = json.loads(requests[1])
            card = play["ownHand"][-1]
            self.assertEqual((card["entityId"], card["cardId"], card["cost"]), (eid, "CORE_EX1_391", 1))
            self.assertEqual(play["ownDeckRemaining"].count("DINO_401"), int(eid == 41))

    def test_mulligan_uses_latest_known_cost_and_class_only_once(self):
        text = choices()
        hero = text[text.index("GameState.DebugPrintPower() - FULL_ENTITY - Creating ID=21"):
                    text.index("GameState.DebugPrintPower() - FULL_ENTITY - Creating ID=22")]
        cost = "GameState.DebugPrintPower() - tag=COST value=8\n"
        send = "GameState.SendChoices() - id=1\n"
        text = text.replace(hero, "").replace(cost, "").replace(
            send, hero + "GameState.DebugPrintPower() - TAG_CHANGE Entity=40 tag=COST value=8\n" + send * 2)
        self.log.write_text(text)
        requests, rows = review(self.log, 1, code())
        req = json.loads(requests[0])
        self.assertEqual((req["opponentClass"], req["offered"][-1]["cost"]), ("MAGE", 8))
        self.assertEqual(len(requests), 3)
        self.assertIn("skip", rows[1])

    def test_ambiguous_mulligan_and_terminal_player_state_are_skipped(self):
        text = choices()
        for bad in (text.replace("tag=ZONE_POSITION value=3", "tag=ZONE_POSITION value=2"),
                    text.replace("tag=FIRST_PLAYER value=1", "tag=FIRST_PLAYER value=0"),
                    text.replace("id=32 cardId=CORE_EX1_606 player=1", "id=32 cardId=CORE_EX1_606 player=2"),
                    text.replace("id=1 Player=Fixture#1234", "id=1 Player=Other").replace(
                        "GameState.DebugPrintGame()", "GameState.DebugPrintGame() - PlayerID=2, PlayerName=Other\n"
                        "GameState.DebugPrintGame()"),
                    text.replace("Entities[1]=[id=32", "Entities[1]=[id=31")):
            self.log.write_text(bad)
            self.assertIn("skip", review(self.log, 1, code())[1][0])
        for change in ("3 tag=CURRENT_PLAYER value=1", "2 tag=PLAYSTATE value=CONCEDED",
                       "2 tag=PLAYSTATE value=WON", "3 tag=PLAYSTATE value=LOST"):
            self.log.write_text(fixture().replace("GameState.DebugPrintOptions() - id=16",
                                "GameState.DebugPrintPower() - TAG_CHANGE Entity=" + change
                                + "\nGameState.DebugPrintOptions() - id=16"))
            self.assertEqual(review(self.log, 1, code())[0], [])

    def test_first_seat_must_be_known_and_consistent(self):
        text = fixture().replace("tag=FIRST_PLAYER value=1", "")
        self.log.write_text(text)
        self.assertEqual(review(self.log, 1, code())[0], [])
        other = "tag=HERO_ENTITY value=21"
        for marker in ("0", "1"):
            tag = other + "\nGameState.DebugPrintPower() - tag=FIRST_PLAYER value=" + marker
            self.log.write_text(text.replace(other, tag))
            self.assertEqual(json.loads(review(self.log, 1, code())[0][0])["weWentFirst"], marker == "0")
        self.log.write_text(fixture().replace(other, tag))
        self.assertEqual(review(self.log, 1, code())[0], [])

    def test_distinguishes_free_cards_from_absent_cost(self):
        self.log.write_text(fixture().replace("tag=COST value=2", "tag=COST value=0"))
        self.assertEqual(len(review(self.log, 1, code())[0]), 1)
        self.log.write_text(fixture().replace("tag=COST value=2", ""))
        self.assertEqual(review(self.log, 1, code())[1][0]["skip"], "卡牌费用未知")

    def test_opposing_crystals_before_and_after_their_first_turn(self):
        tag = "GameState.DebugPrintPower() - tag=RESOURCES value=1\n"
        late = choices().replace(tag, "")
        first = late.replace("TURN value=5", "TURN value=1")
        for context in (False, True):
            for source, expected in ((first, 0), (first.replace("HERO_ENTITY value=21\n",
                    "HERO_ENTITY value=21\n" + tag), 1), (late, None)):
                self.log.write_text(source)
                requests, rows = review(self.log, 1, code(), deck_context=context)
                with self.subTest(context=context, expected=expected):
                    self.assertEqual(rows[0]["kind"], "mulligan")
                    if expected is None:
                        self.assertEqual([row.get("skip") for row in rows[1:]], ["对手法力上限未知"] * 2)
                    else:
                        self.assertEqual([json.loads(r)["enemyHero"]["baseMana"] for r in requests[1:]],
                                         [expected] * 2)

    def test_opening_coin_can_have_implicit_zero_cost(self):
        mark = "GameState.DebugPrintOptions() - id=16"
        text = fixture().replace("FIRST_PLAYER value=1", "FIRST_PLAYER value=0").replace("TURN value=5", "TURN value=2")
        prefix = "GameState.DebugPrintPower() - "
        coin = "".join(prefix + tag + "\n" for tag in (
            "FULL_ENTITY - Creating ID=84 CardID=GAME_005", "tag=CONTROLLER value=1", "tag=ZONE value=HAND",
            "tag=ZONE_POSITION value=3", "tag=CARDTYPE value=SPELL", "tag=CREATOR value=1"))
        for context in (False, True):
            def run(source):
                self.log.write_text(source)
                return review(self.log, 1, code(), deck_context=context)[0]

            free = run(text.replace(mark, coin + prefix + "tag=COST value=0\n" + mark))
            self.assertEqual(json.loads(free[0])["ownHand"][-1]["cost"], 0)
            taxed = run(text.replace(mark, coin + prefix + "tag=COST value=1\n" + mark))
            self.assertEqual(json.loads(taxed[0])["ownHand"][-1]["cost"], 1)
            implicit = text.replace(mark, coin + mark)
            for card in ("GAME_005", "REV_COIN1"):
                with self.subTest(context=context, card=card):
                    self.assertEqual(run(implicit.replace("GAME_005", card)), free)
            for field, other in (("CREATOR value=1", "CREATOR value=31"), ("FIRST_PLAYER value=0", "FIRST_PLAYER value=1"),
                                 ("GAME_005", "CORE_EX1_391"), ("CARDTYPE value=SPELL", "CARDTYPE value=MINION")):
                with self.subTest(context=context, field=field):
                    self.assertEqual(run(implicit.replace(field, other)), [])

    def test_mulligan_slots_follow_hand_positions(self):
        text = choices()
        a = "id=31 cardId=CORE_EX1_606 player=1"
        b = "id=40 cardId=DINO_401 player=1"
        swapped = text.replace(a, "SWAP").replace(b, a).replace("SWAP", b)
        self.assertNotEqual(swapped, text)
        for context in (False, True):
            self.log.write_text(text)
            before = review(self.log, 1, code(), deck_context=context)[0]
            self.assertEqual([c["entityId"] for c in json.loads(before[0])["offered"]], [31, 32, 40])
            self.log.write_text(swapped)
            self.assertEqual(review(self.log, 1, code(), deck_context=context)[0], before)

    def test_no_default_turn_health_hero_power_cost_or_board_order(self):
        def board(eid, place):
            return "".join(f"GameState.DebugPrintPower() - {s}\n" for s in (
                f"FULL_ENTITY - Creating ID={eid} CardID=CS2_182", "tag=ZONE value=PLAY",
                "tag=CARDTYPE value=MINION", "tag=CONTROLLER value=2", "tag=HEALTH value=5",
                f"tag=ZONE_POSITION value={place}"))

        marker = "GameState.DebugPrintOptions() - id=16"
        log = fixture().replace(marker, board(101, 2) + board(102, 1) + marker)
        self.log.write_text(log.replace("tag=COST value=2", "tag=COST value=0", 1))
        state = json.loads(review(self.log, 1, code())[0][0])
        self.assertEqual(state["ownHero"]["heroPowerCost"], 0)
        self.assertEqual([c["entityId"] for c in state["enemyBoard"]], [102, 101])
        for field, bad in (("tag=TURN value=5", ""), ("tag=HEALTH value=30", ""),
                           ("tag=COST value=2", ""), ("tag=HEALTH value=5", ""),
                           ("CardID=CS2_182", "CardID="), (board(101, 2), board(101, 1))):
            with self.subTest(field=field):
                self.log.write_text(log.replace(field, bad, 1))
                self.assertFalse(review(self.log, 1, code())[0])

    def test_compare_sources_and_reject_wrong_types(self):
        def reply(kind, source):
            return [dict(ok=True, type="advise", nodes=16, elapsedMs=4, planReused=False,
                         rootChoices=4, searchRejected=False, policyFallback=False,
                         line=[dict(type=kind, sourceEntityId=source, targetEntityId=0)])]

        replies = [reply("PLAY_CARD", 32), reply("PLAY_CARD", 31), reply("HERO_POWER", 32)]
        _, rows = review(self.log, 1, code(), replies)
        self.assertEqual([m["status"] for m in rows[0]["models"]],
                         ["首选来源目标一致", "同名不同副本，单列", "模型动作与来源不符"])

    def test_granted_prepare_is_ambiguous_even_with_one_power_option(self):
        tag = "GameState.DebugPrintOptions() - id=16"
        grant = "".join("GameState.DebugPrintPower() - " + row + "\n" for row in (
            "FULL_ENTITY - Creating ID=70 CardID=CAP_407e", "tag=CARDTYPE value=ENCHANTMENT",
            "tag=ZONE value=PLAY", "tag=ATTACHED value=32"))
        reply = dict(ok=True, type="advise", nodes=16, elapsedMs=4, rootChoices=4,
                     searchRejected=False, policyFallback=False,
                     line=[dict(type="PLAY_CARD", sourceEntityId=32, targetEntityId=0)])
        self.log.write_text(fixture().replace(tag, grant + tag))
        reqs, rows = review(self.log, 1, code(), [[reply], [reply]])
        self.assertTrue(json.loads(reqs[0])["ownHand"][1]["prepare"])
        self.assertIsNone(rows[0]["actual"])
        self.assertEqual(rows[0]["models"][0]["status"], "模型动作类型不明确")
        self.assertEqual(review_summary(rows)["excluded"], [1])
        self.log.write_text(fixture().replace(tag, grant.replace("value=PLAY", "value=REMOVEDFROMGAME") + tag))
        _, rows = review(self.log, 1, code(), [[reply], [reply]])
        self.assertEqual(review_summary(rows)["checked"], [1])

    def test_forced_moves_and_rejected_searches_stay_visible_but_do_not_score(self):
        old = dict(ok=True, type="advise", nodes=16, elapsedMs=5,
                   line=[dict(type="PLAY_CARD", sourceEntityId=32, targetEntityId=0)])
        good = dict(old, rootChoices=4, searchRejected=False, policyFallback=False)
        for reply, reason in ((old, "缺少搜索记录"),
                              (dict(good, rootChoices=1, nodes=0), "引擎仅一项可选"),
                              (dict(good, nodes=0), "搜索零访问"),
                              (dict(good, nodes=0, searchRejected=True, policyFallback=True), "回退到策略网络"),
                              (dict(good, searchRejected=True), "搜索存在拒绝")):
            with self.subTest(reason):
                _, rows = review(self.log, 1, code(), [[reply], [good]])
                self.assertEqual(rows[0]["models"][0]["step"], old["line"][0])
                self.assertEqual(rows[0]["models"][0]["status"], reason)
                summary = review_summary(rows)
                self.assertEqual(summary["excluded"], [1])
                self.assertEqual(summary["checked"], [])
                self.assertFalse(summary["sides"][1]["ms"])
        _, rows = review(self.log, 1, code(), [[dict(good, lethal=True, nodes=2)], [good]])
        self.assertEqual(review_summary(rows)["checked"], [1])

    def test_end_turn_needs_an_alternative_in_the_client_too(self):
        end = dict(ok=True, type="advise", nodes=16, elapsedMs=5, rootChoices=4,
                   searchRejected=False, policyFallback=False, line=[dict(type="END_TURN")])
        log = fixture().replace("selectedOption=3", "selectedOption=0")
        for options in (log.replace("error=NONE", "error=REQ_ENOUGH_MANA"),
                        "\n".join(s for s in log.splitlines() if "type=POWER" not in s)):
            self.log.write_text(options)
            _, rows = review(self.log, 1, code(), [[end], [end]])
            self.assertEqual(rows[0]["models"][0]["status"], "客户端只记录到结束回合可选")
            self.assertEqual(review_summary(rows)["excluded"], [1])
        self.log.write_text(log)
        _, rows = review(self.log, 1, code(), [[end], [end]])
        self.assertEqual(review_summary(rows)["checked"], [1])

    def test_summary_compares_only_paired_ordinary_actions(self):
        a = dict(status="首选来源目标一致", step=dict(type="HERO_POWER", sourceEntityId=22), ms=5)
        b = dict(a, step=dict(a["step"], targetEntityId=21), status="首选来源目标分歧", ms=20)
        rows = [dict(skip="缺少本次合法选项"), dict(kind="choose", models=[a, b]),
                dict(kind="advise", models=[a, dict(status="局面重建有警告")])]
        self.assertFalse(review_summary(rows)["sides"][0]["ms"])
        rows += [dict(kind="advise", models=[a, b]), dict(kind="advise", models=[a, a])]
        summary = review_summary(rows)
        self.assertEqual(summary["checked"], [4, 5])
        self.assertEqual(summary["different"], [4])
        self.assertEqual(summary["skips"], {"缺少本次合法选项": 1})
        self.assertEqual(summary["sides"][1]["ms"], [5, 20])
        self.assertEqual(summary["sides"][1]["status"]["首选来源目标分歧"], 1)

    def test_requires_fresh_options_and_valid_targets(self):
        send = next(line for line in fixture().splitlines() if "SendOption" in line)
        self.log.write_text(fixture().replace(send, send + "\n" + send))
        requests, rows = review(self.log, 1, code())
        self.assertEqual((len(requests), len(rows)), (1, 2))
        self.assertIn("skip", rows[1])
        for bad in ("GameState.DebugPrintOptions() - option 3 type=POWER mainEntity=[id=31] error=NONE",
                    "GameState.DebugPrintOptions() - target 1 entity=[id=42]",
                    "GameState.DebugPrintOptions() - target 1 entity=UNKNOWN error=NONE",
                    "GameState.DebugPrintPower() - TAG_CHANGE Entity=GameEntity tag=TURN value=6"):
            self.log.write_text(fixture().replace(send, bad + "\n" + send))
            self.assertFalse(review(self.log, 1, code())[0])
        self.log.write_text(fixture().replace("selectedTarget=0", "selectedTarget=99"))
        reply = dict(ok=True, type="advise", nodes=16, elapsedMs=5,
                     line=[dict(type="PLAY_CARD", sourceEntityId=32, targetEntityId=99)])
        _, rows = review(self.log, 1, code(), [[reply]])
        self.assertIsNone(rows[0]["actual"])
        self.assertEqual(rows[0]["models"][0]["status"], "未通过客户端选项核对")

    def test_unmapped_target_cannot_pass_as_targetless(self):
        answer = dict(ok=True, type="advise", nodes=16, elapsedMs=5,
                      line=[dict(type="PLAY_CARD", sourceEntityId=32, target="CS2_106", targetEntityId=0)])
        _, rows = review(self.log, 1, code(), [[answer]])
        self.assertEqual(rows[0]["models"][0]["status"], "目标无法映射")

    def test_real_action_edits_do_not_silently_relabel_a_frozen_request(self):
        deck = self.log.with_name("own.txt")
        deck.write_text(code())
        argv = ["postgame", str(self.log), "--game", "1", "--deck", str(deck),
                "--out", str(self.log.parent / "first")]
        with patch("sys.argv", argv):
            main()
        with patch("sys.argv", argv + ["--deck-context", "--answers", "not-read.json"]):
            with self.assertRaisesRegex(ValueError, "待核对的请求"):
                main()
        self.log.write_text(fixture().replace("selectedOption=3", "selectedOption=2"))
        with patch("sys.argv", argv + ["--answers", "not-read.json"]):
            with self.assertRaisesRegex(ValueError, "原始操作记录已改变"):
                main()

    def test_repeated_option_block_is_not_a_second_decision(self):
        log = fixture()
        block = log[log.index("GameState.DebugPrintOptions"):log.index("GameState.DebugPrintPower() - SHOW_ENTITY")]
        self.log.write_text(log.replace(block, block * 2))
        req, rows = review(self.log, 1, code())
        self.assertEqual((len(req), len(rows)), (1, 2))
        self.assertIn("skip", rows[1])

    def test_attack_target_must_exist_in_the_frozen_enemy_board(self):
        for target in (21, 20, 22, 722):
            log = fixture().replace("mainEntity=[id=32] error=NONE errorParam=",
                "mainEntity=[id=20] error=NONE errorParam=\n"
                f"GameState.DebugPrintOptions() - target 0 entity=[id={target}] error=NONE")
            self.log.write_text(log.replace("selectedTarget=0", f"selectedTarget={target}"))
            answer = dict(ok=True, type="advise", nodes=16, elapsedMs=5,
                          rootChoices=4, searchRejected=False, policyFallback=False,
                          line=[dict(type="HERO_ATTACK", sourceEntityId=20, targetEntityId=target)])
            _, rows = review(self.log, 1, code(), [[answer]])
            self.assertEqual(rows[0]["actual"] is not None, target == 21)
            self.assertEqual(rows[0]["models"][0]["status"] == "首选来源目标一致", target == 21)

    def test_missing_duplicate_and_partial_discover_options(self):
        log = choices()
        for text in (log.replace("CATA_581", ""), log.replace("Entities[2]=[id=74", "Entities[2]=[id=73"),
                     log.replace("Entities[2]=[id=74", "Entities[2]=[bad=74"),
                     log.replace("Entities[2]=[id=74", "Entities[3]=[id=74")):
            self.log.write_text(text)
            self.assertIn("skip", review(self.log, 1, code())[1][-1])
        self.log.write_text(log)
        req, _ = review(self.log, 1, code())
        offered = [dict(c, recommended=i == 1) for i, c in enumerate(json.loads(req[2])["choiceOptions"])]
        for subset, valid in ((offered[::-1], True), (offered[:2], False), (offered[:2] + offered[:1], False)):
            answers = [dict(ok=False), dict(ok=False), dict(ok=True, type="choose", options=subset)]
            _, rows = review(self.log, 1, code(), [answers])
            self.assertEqual(rows[-1]["models"][0]["status"] == "选择单列", valid)
        answers = [dict(ok=False), dict(ok=False), dict(ok=True, type="choose", options=offered)]
        immediate = [*answers[:2], dict(answers[2], postgameChoiceImmediateOnly=True)]
        _, rows = review(self.log, 1, code(), [immediate, answers])
        self.assertTrue(rows[-1]["models"][0]["immediateOnly"])
        self.assertNotIn("immediateOnly", rows[-1]["models"][1])
        self.assertEqual(review_summary(rows)["checked"], [])

    def test_discover_never_recovers_hidden_card_from_entity_cache(self):
        src = "GameState.DebugPrintEntityChoices() - Source="
        line = "Entities[2]=[id=74 cardId=CATA_581 player=1]"
        text = choices().replace(src, "GameState.DebugPrintPower() - TAG_CHANGE Entity=99 tag=COST value=4\n" + src)
        for private in ("CS2_029", "CS2_024", ""):
            base = text.replace("ID=99 CardID=", "ID=99 CardID=" + private)
            for ref in ("id=99 zone=HAND cardId= player=2", "id=99", "id=99 zone=DECK cardId= player=1",
                        "id=99 zone=HAND cardId=CS2_029 player=2"):
                self.log.write_text(base.replace(line, "Entities[2]=[" + ref + "]"))
                requests, rows = review(self.log, 1, code())
                self.assertEqual(len(requests), 2)
                self.assertIn("skip", rows[-1])
            self.log.write_text(base.replace(line, "Entities[2]=[id=74 zone=GRAVEYARD cardId=CATA_581 player=2]"))
            self.assertEqual(len(review(self.log, 1, code())[0]), 2)

    def test_discover_offer_matches_the_entity_at_offer_and_send(self):
        text = choices()
        offer = "Entities[2]=[id=74 cardId=CATA_581 player=1]"
        send = "GameState.SendChoices() - id=43"
        power = "GameState.DebugPrintPower() - "
        other = text.replace(offer, offer.replace("CATA_581", "CS2_024"))
        cases = {
            "other card": other,
            "changed after offer": text.replace(send, power + "CHANGE_ENTITY - Updating Entity=74 CardID=CS2_024\n" + send),
            "other owner in offer": text.replace(offer, offer.replace("player=1", "player=2")),
            "other owner at send": text.replace(send, power + "TAG_CHANGE Entity=74 tag=CONTROLLER value=2\n" + send),
            "late matching id": other.replace(send, power + "SHOW_ENTITY - Updating Entity=74 CardID=CS2_024\n" + send),
        }
        for context in (False, True):
            self.log.write_text(text)
            baseline, _ = review(self.log, 1, code(), deck_context=context)
            self.assertEqual(len(baseline), 3)
            for name, log in cases.items():
                with self.subTest(name=name, context=context):
                    self.log.write_text(log)
                    requests, rows = review(self.log, 1, code(), deck_context=context)
                    self.assertEqual(len(requests), 2)
                    self.assertEqual(requests, baseline[:2])
                    self.assertIn("skip", rows[-1])
            self.log.write_text(text.replace("ID=74 CardID=CATA_581", "ID=74 CardID="))
            self.assertEqual(review(self.log, 1, code(), deck_context=context)[0], baseline)

    def test_only_new_discoveries_can_be_added_to_the_hand(self):
        line = "Entities[2]=[id=74 cardId=CATA_581 player=1]"
        cases = [choices().replace(line, "Entities[2]=[" + ref + "]") for ref in (
            "id=31 zone=HAND cardId= player=1", "id=40 zone=DECK cardId=DINO_401 player=1",
            "id=40 zone=SETASIDE cardId=DINO_401 player=1", "id=74 zone=DECK cardId=CATA_581 player=1")]
        cases += [choices().replace("CORE_BAR_541", src) for src in
                  ("EDR_856", "CORE_DS1_184", "EDR_102t", "CATA_591e", "JAIL_123", "")]
        cases.append(choices().replace("tag=ZONE value=SETASIDE", "tag=ZONE_POSITION value=0"))
        send = "GameState.SendChoices() - id=43"
        move = "GameState.DebugPrintPower() - TAG_CHANGE Entity=74 tag=ZONE value="
        cases.append(choices().replace(send, move + "HAND\n" + send))
        cases.append(choices().replace(line, "Entities[2]=[id=74 zone=DECK cardId=CATA_581 player=1]")
                     .replace(send, move + "SETASIDE\n" + send))
        for context in (False, True):
            self.log.write_text(choices())
            baseline, _ = review(self.log, 1, code(), deck_context=context)
            self.assertEqual(len(baseline), 3)
            for i, case in enumerate(cases):
                with self.subTest(case=i, context=context):
                    self.log.write_text(case)
                    reqs, rows = review(self.log, 1, code(), deck_context=context)
                    self.assertEqual(len(reqs), 2)
                    self.assertEqual(reqs, baseline[:2])
                    self.assertIn("skip", rows[-1])

    def test_mulligan_and_discover_use_only_matching_choice_ids(self):
        self.log.write_text(choices())
        requests, rows = review(self.log, 1, code())
        self.assertEqual([json.loads(q)["type"] for q in requests], ["mulligan", "advise", "choose"])
        self.assertEqual([r["id"] for r in rows], [1, 16, 43])
        for raw in requests:
            self.assertNotIn("Fixture#", raw)
        self.log.write_text(choices().replace("SendChoices() - id=43", "SendChoices() - id=42"))
        self.assertEqual(review(self.log, 1, code())[1][-1]["skip"], "选择编号不符")

    def test_reset_keeps_earlier_requests_but_not_stale_entities_or_history(self):
        start = "GameState.DebugPrintOptions() - id=16"
        power = "GameState.DebugPrintPower() - "
        turn = "TAG_CHANGE Entity=GameEntity tag=TURN value="
        for context in (False, True):
            self.log.write_text(choices())
            before, _ = review(self.log, 1, code(), deck_context=context)
            for events in [("RESET_GAME",), ("BLOCK_START BlockType=GAME_RESET Entity=31", "BLOCK_END"),
                           (turn + "6", turn + "5", turn + "7")]:
                text = choices().replace(start, "".join(power + e + "\n" for e in events) + start)
                self.log.write_text(text + choices())
                requests, rows = review(self.log, 1, code(), deck_context=context)
                self.assertEqual(requests, before[:1])
                self.assertEqual([r["skip"] for r in rows[1:]], ["重来后局面和历史未核实"] * 2)
                self.assertEqual([r["turn"] for r in rows[1:]], [None, None])
                self.assertEqual(review(self.log, 2, code(), deck_context=context)[0], before)
            self.log.write_text(choices().replace(start, power + turn + "5\n" + start))
            self.assertEqual(review(self.log, 1, code(), deck_context=context)[0], before)

    def test_single_discover_send_is_separate_from_the_model_request(self):
        send = "GameState.SendChoices() - id=43"
        text = choices()
        self.log.write_text(text)
        requests, _ = review(self.log, 1, code())
        pick = " m_chosenEntities[0]=[entityName=x id=73 zone=SETASIDE zonePos=0 cardId=CORE_EX1_391 player=1]"
        for tail, result in ((pick, 73), (pick.replace("id=73", "id=74").replace("CORE_EX1_391", "CATA_581"), 74),
                             ("", None), (pick.replace("73", "75"), None), (pick.replace("player=1", "player=2"), None),
                             (pick * 2, None), (pick.replace("[0]", "[1]"), None), (pick.replace("391", "606"), None),
                             ("\n" + pick, None)):
            self.log.write_text(text.replace(send, send + tail))
            current, rows = review(self.log, 1, code())
            self.assertEqual(current, requests)
            self.assertEqual(rows[2]["actual"], dict(type="CHOOSE", source=result, target=0) if result else None)
            self.assertIsNone(rows[0]["actual"])

    def test_following_request_counts_a_discover_once_without_the_pick(self):
        send = "GameState.SendChoices() - id=43"
        following = ("GameState.DebugPrintEntitiesChosen() - id=43 Player=Fixture#1234\n"
                     "GameState.DebugPrintOptions() - id=17\n"
                     "GameState.DebugPrintOptions() - option 0 type=END_TURN mainEntity= error=INVALID errorParam=\n"
                     "GameState.SendOption() - selectedOption=0 selectedSubOption=-1 selectedTarget=0 selectedPosition=0")
        for context in (False, True):
            previous = None
            for eid, cid in ((73, "CORE_EX1_391"), (74, "CATA_581")):
                pick = f" m_chosenEntities[0]=[id={eid} zone=SETASIDE cardId={cid} player=1]"
                self.log.write_text(choices().replace(send, send + pick + "\n" + following))
                requests, rows = review(self.log, 1, code(), deck_context=context)
                self.assertEqual([r["kind"] for r in rows], ["mulligan", "advise", "choose", "advise"])
                self.assertEqual(rows[2]["actual"]["source"], eid)
                if previous:
                    self.assertEqual(requests, previous)
                previous = requests
                self.assertEqual(json.loads(requests[2])["historyEvents"], [])
                self.assertEqual(json.loads(requests[3])["historyEvents"], [dict(
                    turn=5, turnStep=1, eventType=5, isOwn=True, sourceCardId="", targetCardId="",
                    targetSide=0, delta6=[0] * 6)])

    def test_discover_choice_in_the_next_send_line_only_updates_the_observation(self):
        self.log.write_text(choices())
        requests, _ = review(self.log, 1, code())
        send = "GameState.SendChoices() - id=43"
        header = send + " ChoiceType=GENERAL"
        pick = ("\nD 10:35:12.1234567 GameState.SendChoices() -     m_chosenEntities[0]="
                "[entityName=x id=73 zone=SETASIDE zonePos=0 cardId=CORE_EX1_391 player=1]")
        second = pick.replace("73", "74").replace("CORE_EX1_391", "CATA_581")
        for suffix, result in (
            (pick, 73), (second, 74), (pick + second.replace("[0]", "[1]"), None),
            (pick.replace("player=1", "player=2"), None), (pick.replace("[0]", "[1]"), None),
            (pick.replace("391", "606"), None), (pick.replace("SendChoices", "DebugPrintEntitiesChosen"), None),
            ("\nother event" + pick, None),
        ):
            self.log.write_text(choices().replace(send, header + suffix))
            current, rows = review(self.log, 1, code())
            self.assertEqual(current, requests)
            self.assertEqual(len(rows), 3)
            self.assertEqual(rows[2]["actual"], dict(type="CHOOSE", source=result, target=0) if result else None)
        for wrong in (send, header.replace("GENERAL", "MULLIGAN"), header.replace("43", "44")):
            self.log.write_text(choices().replace(send, wrong + pick))
            self.assertIsNone(review(self.log, 1, code())[1][2].get("actual"))

    def test_policy_role_and_public_input_requirements(self):
        path = self.log.with_name("policy.pt")
        public = dict(history_mode="public", public_history="recent", action_head="query", use_deck_context=True,
                      card_init="lexical", token_init="both")
        for name, extra in (("exflat", {"action_head": "flat"}), ("b100", {}), ("r12a", {"has_delta_head": True}),
                            ("lexquery100", public)):
            info = dict(arch_version=3, mask_hand_age=True, history_mode="none",
                        static_weights=True, has_delta_head=False)
            info.update(extra)
            changes = [{"mask_hand_age": False}, {"mode": "flat_v1"}]
            if name == "lexquery100":
                mode = "deck_v2"
                changes.extend([{k: None} for k in public])
            else:
                mode = "none_v2"
                changes.extend([{"use_deck_context": True}, {"history_mode": "public"}, {"action_head": "query"}])
            for change in [{}, *changes]:
                with ZipFile(path, "w") as z:
                    z.writestr("policy/extra/vocab.json", json.dumps({**info, **change}))
                    z.writestr("policy/extra/preprocess", "3 " + change.get("mode", mode))
                for requested in MODELS:
                    with self.subTest(name=name, requested=requested, change=change):
                        if requested == name and not change:
                            check_policy(requested, path)
                        else:
                            with self.assertRaises(ValueError):
                                check_policy(requested, path)

    def test_sealed_initiative_is_explicit_and_constant(self):
        self.log.write_text(choices())
        for candidate in ("b100", "lexquery100"):
            pair = (candidate, "r12a")
            requests, _ = review(self.log, 1, code(), deck_context=candidate == "lexquery100")
            check_requests(requests, pair)
            other = json.loads(POOL.read_text(encoding="utf-8"))["艾雅贼"]
            with self.assertRaisesRegex(ValueError, "牌码不一致"):
                check_requests([requests[0], json.dumps({**json.loads(requests[1]), "deckCode": other})], pair)
            for i, key in enumerate(("hasCoin", "weWentFirst", "weWentFirst")):
                req = json.loads(requests[i])
                flipped = not req.pop(key)
                for change in ({}, {key: int(not flipped)}, {key: flipped}):
                    bad = requests.copy()
                    bad[i] = json.dumps({**req, **change})
                    with self.subTest(candidate=candidate, i=i, change=change), self.assertRaisesRegex(ValueError, "先后手"):
                        check_requests(bad, pair)

    def test_public_model_requires_a_sealed_prefix_and_a_context_aware_advisor(self):
        self.log.write_text(choices())
        pair = ("lexquery100", "r12a")
        old, _ = review(self.log, 1, code())
        requests, _ = review(self.log, 1, code(), deck_context=True)
        check_requests(requests, pair)
        with self.assertRaisesRegex(ValueError, "deck-context"):
            check_requests(old, pair)
        for i, change in [(0, {"historyEvents": [{}]}), (1, {"postgameDeckConfirmed": False}),
                          (1, {"matchId": 1}), (0, {"deckCode": "@file"}), (1, {"ownDeckRemaining": None}),
                          (2, {"oppPlayed": None}), (2, {"postgameHistoryComplete": False}), (2, {"historyEvents": None})]:
            bad = requests.copy()
            bad[i] = json.dumps({**json.loads(bad[i]), **change})
            with self.subTest(change=change), self.assertRaises(ValueError):
                check_requests(bad, pair)
        runs = {}
        for name in pair:
            ready = dict(status="ready", model=name, backend="autostone", eotEval="neural", rolloutK=16,
                         decks=list(json.loads(POOL.read_text(encoding="utf-8"))))
            runs[name] = dict(ready=ready, answers=[dict(ok=False) for _ in requests])
        result = dict(requests=requests, search=SEARCH, runs=runs)
        with self.assertRaisesRegex(ValueError, "顾问配置"):
            load_answers(result, requests)
        runs["lexquery100"]["ready"]["postgameDeckContext"] = True
        self.assertEqual(set(load_answers(result, requests)), set(pair))
        pick = runs["lexquery100"]["answers"][2]
        pick.update(ok=True, type="choose", model="lexquery100")
        with self.assertRaisesRegex(ValueError, "发现估值"):
            load_answers(result, requests)
        pick["postgameChoiceImmediateOnly"] = True
        self.assertEqual(set(load_answers(result, requests)), set(pair))
        with self.assertRaisesRegex(ValueError, "deck-context"):
            load_answers(dict(result, requests=old), old)

    def test_checks_requests_and_models_before_revealing_results(self):
        requests = review(self.log, 1, code())[0]
        runs = {}
        for m in ("exflat", "r12a", "b100"):
            ready = dict(status="ready", model=m, backend="autostone", eotEval="neural", rolloutK=16,
                         decks=list(json.loads(POOL.read_text(encoding="utf-8"))))
            runs[m] = dict(ready=ready, answers=[dict(ok=True, type="advise", model=m, elapsedMs=1, nodes=16,
                                                     rootChoices=4, searchRejected=False, policyFallback=False,
                                                     line=[dict(type="END_TURN", sourceEntityId=0, targetEntityId=0)])])
        data = dict(requests=requests, search=SEARCH, runs=runs.copy())
        for invalid in (runs, {"exflat": runs["exflat"], "b100": runs["b100"]}, {"r12a": runs["r12a"]}):
            with self.assertRaises(ValueError):
                load_answers({**data, "runs": invalid}, requests)
        del data["runs"]["exflat"]
        student = load_answers(data, requests)
        self.assertIn("B · 10 万局", render([], [], list(student)))
        data["runs"] = {m: runs[m] for m in ("exflat", "r12a")}
        answers = load_answers(data, requests)
        _, rows = review(self.log, 1, code(), list(answers.values()))
        page = render(rows, requests, list(answers))
        for private in (code(), "Fixture#", "deckCode", "historyEvents", "/*DATA*/null"):
            self.assertNotIn(private, page)
        self.assertIn("首选来源目标分歧", page)
        with self.assertRaises(ValueError):
            load_answers(data, [requests[0].replace('"turn":5', '"turn":6')])
        runs["exflat"]["answers"][0]["model"] = "r12a"
        with self.assertRaises(ValueError):
            load_answers(data, requests)

    def test_review_names_choice_source_abilities_and_weapons_without_exporting_the_deck(self):
        self.log.write_text(choices())
        requests, rows = review(self.log, 1, code())
        state = json.loads(requests[1])
        state["ownHero"]["weapon"] = dict(cardId="CS2_106", attack=3, durability=2, damage=0)
        requests[1] = json.dumps(state)
        rows[1]["models"] = [dict(step=dict(type="ACTIVATE_OLD_GOD", ability=ability))
                             for ability in ("BE_013t1", "BE_013t2")]
        page = render(rows, requests, ["exflat", "r12a"])
        for label in ("克苏恩的愤怒", "克苏恩的领域", "炽炎战斧", "符文宝珠", '"hasCoin":false', '"weWentFirst":true'):
            self.assertIn(label, page)
        self.assertNotIn(code(), page)
