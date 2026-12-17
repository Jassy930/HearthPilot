"""从一局已经结算的本人对局导出操作前快照，赛后核对原生顾问给出的首步。"""

import argparse
from collections import Counter
import configparser
from functools import cache
import json
from math import ceil
from pathlib import Path
import re
import secrets
import sys
import tempfile

from deck_pool import decode_deck

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from client.hs_config import find_latest_session_dir, log_roots
from client.power_log_parser import (CLASS_ENUM_MAP, HERO_CLASS_PREFIX, OLD_GOD_CARD_IDS, PowerLogTracker,
                                     RE_BLOCK_REF_FIELD, RE_OPTION, RE_OPTIONS, RE_OPTION_TARGET, RE_POWER,
                                     RE_TAG_CHANGE, normalize_card_id)

POOL = Path(__file__).with_name("standard-decks-v3722.json")
# SETASIDE 也会临时展示牌库副本和技能按钮。只对照过选择后直接把新牌加入手中的效果。
PLAIN_DISCOVERIES = {"CORE_BAR_541", "CORE_BT_321", "CORE_ONY_022", "CORE_RLK_066", "CORE_WON_096", "CATA_484"}
SEARCH = ("search_mode=gumbel rollout_k=16 lethal_k=64 gumbel_m=8 rollout_temp=0.7 eot_eval=neural "
          "q_agg=max q_norm=none lethal_ms=0 mull_draws=4 plan_reuse=0 ev_rerank_top=0").split()
MODELS = {"exflat": "exflat · 5 万局", "b100": "B · 10 万局",
          "lexquery100": "lexquery · 10 万局", "r12a": "R12a"}


def closed_game(path, number):
    """按 CREATE_GAME 编号。None 只查最后一局，中断时绝不回退到上一局。"""
    if number is not None and number < 1:
        raise ValueError("局号从 1 开始")
    lines = []
    count = 0
    complete = False
    with path.open(encoding="utf-8-sig", newline="") as src:
        for i, line in enumerate(src, 1):
            power = RE_POWER.search(line)
            body = power[1].strip() if power else ""
            if body == "CREATE_GAME":
                count += 1
                if number is not None and count > number:
                    break
                lines.clear()
                complete = False
            if not count or complete or (number is not None and count != number):
                continue
            lines.append((i, line))
            tag = RE_TAG_CHANGE.fullmatch(body)
            if tag and tag[1] in ("GameEntity", "1") and tag[2] == "STATE" and tag[3] == "COMPLETE":
                complete = True
                if number is not None:
                    break
    if not complete:
        raise ValueError("指定局没有完整的开局和结算标记")
    return lines


def check_match_mode(lines):
    expected = {"GameType": "GT_RANKED", "FormatType": "FT_STANDARD"}
    seen = set()
    for _, line in lines:
        field = re.search(r"GameState\.DebugPrintGame\(\)\s*-\s*(GameType|FormatType)\s*=\s*(\w+)", line)
        if field:
            if field[2] != expected[field[1]]:
                raise ValueError("本局的模式标记与标准天梯不符，保留日志，跳过首测。")
            seen.add(field[1])
    return seen == expected.keys()


def submitted_deck(code):
    try:
        deck = decode_deck(code)
    except ValueError as exc:
        raise ValueError(f"本项目无法解析这副牌，请核对牌码与游戏版本（{exc}）") from exc
    if deck.format != 2:
        raise ValueError("这轮只接受标准模式套牌")
    # 当前标准池的构筑张数和备牌槽，分别对应 FabledRules 和 DeckbuildingRules。
    sizes = {n for card, n in (("JAIL_430", 20), ("TIME_005", 40)) if card in deck.main}
    if len(sizes) > 1:
        raise ValueError("主牌中有冲突的套牌张数限制")
    size = next(iter(sizes), 30)
    if sum(deck.main.values()) != size:
        raise ValueError(f"含组件应有 {size} 张主牌，请重新复制完整套牌")
    slots = {card: n for card, n in (("JAIL_397", 1), ("JAIL_831", 3)) if card in deck.main}
    if Counter(owner for owner, _ in deck.sideboards.elements()) != slots:
        raise ValueError("备牌数量或所属卡不符，请连同备牌重新复制整副套牌")
    if any(owner == "JAIL_397" and card in deck.main for owner, card in deck.sideboards):
        raise ValueError("JAIL_397 的备牌不能同时出现在主牌中")
    return deck


def read_code(path):
    codes = [s.strip() for s in path.read_text(encoding="utf-8-sig").splitlines()
             if s.strip() and not s.lstrip().startswith("#")]
    if len(codes) != 1:
        raise ValueError("请只保存一副牌。支持一行套牌代码或带 # 注释的游戏导出文本")
    submitted_deck(codes[0])
    return codes[0]


def deck_limitation(deck, kind):
    if "JAIL_430" in deck.main:
        return "裂魂者阿扎莉娜的起手池含未知副本，暂不作模型复盘"
    if "JAIL_831" in deck.main and kind != "mulligan":
        return "下水道之王的剩余备牌无法核实，暂只复盘换牌"


@cache
def elite_cards():
    # ChainbreakerHogger 检查 ELITE，随从、法术和组件都可能被复制。
    path = POOL.parents[1] / "fasterstone/facts/violet-hold-2026-09.json"
    facts = json.loads(path.read_text(encoding="utf-8"))
    return {c["id"] for c in facts["cards"] + facts["overlay"]["cards"] if dict(c["tags"]).get(114) == 1}


class HoggerOpening:
    """只接受换牌到首回合之间，原牌没变、霍格独立生成整批副本的开局。"""

    def __init__(self, tracker, deck, offer):
        self.owner = tracker.local_player_id
        self.main = deck.main
        self.copies = Counter(c for c in self.main.elements() if c != "JAIL_384" and c in elite_cards())
        self.original = self.zone(tracker, "DECK") | {c["entityId"] for c in offer}
        self.valid = (len(self.original) == sum(self.main.values()) and self.main["JAIL_384"] == 1
                      and not self.main.keys() & {"TIME_020", "TIME_875t", "CATA_EVENT_110", "JAIL_397"})
        self.created = None
        self.added = set()
        self.ready = False

    def zone(self, tracker, zone):
        return {e.id for e in tracker.entities.values() if e.itag("CONTROLLER") == self.owner and e.tag("ZONE") == zone}

    def observe(self, tracker, line):
        if not self.valid or (self.ready and "tag=CONTROLLER" not in line and "START_OF_GAME_KEYWORD" not in line):
            return
        power = RE_POWER.search(line)
        if not power:
            return
        body = power[1].strip()
        if "tag=CONTROLLER" in body:
            change = RE_TAG_CHANGE.match(body)
            entity = tracker.entities.get(tracker._resolve_entity_ref(change[1])) if change else tracker.current_entity
            if (entity and entity.itag("CONTROLLER") != self.owner and
                    (entity.id in self.original or entity.id in self.added or self.created and entity.id in self.created)):
                self.valid = False
                return
        game = tracker.entities[tracker.game_entity_id]
        if not self.ready and game.tag("STEP") == "MAIN_READY":
            self.ready = True
            self.valid = (bool(self.added) and self.zone(tracker, "DECK") == self.before | self.added
                          and all(tracker.entities[i].deck_source is None for i in self.original | self.added))
        if body.startswith("BLOCK_START"):
            # 嵌套触发中新增的牌不能记给外层霍格。
            if self.created is not None:
                self.valid = False
                return
            action = tracker._active_action_block
            if (not action or action.kind != 12 or action.source_player != self.owner
                    or (action.source.card_id or action.source_card) != "JAIL_384"):
                return
            self.before = self.zone(tracker, "DECK")
            hand = {i for i in self.zone(tracker, "HAND") if tracker.entities[i].card_id != "GAME_005"}
            self.valid = (not self.added and not self.ready and action.source.id in self.original
                          and action.source_card in ("", "JAIL_384")
                          and game.itag("TURN") == 1 and game.tag("STEP") in ("BEGIN_MULLIGAN", "MAIN_BEGIN")
                          and all(tracker.entities[p].tag("MULLIGAN_STATE") == "DONE" for p in tracker.players.values())
                          and self.before | hand == self.original
                          and not Counter(tracker.entities[i].card_id for i in hand) - self.main)
            self.existing = set(tracker.entities)
            self.created = {}
        elif self.created is not None:
            entity = tracker.current_entity
            if body.startswith("FULL_ENTITY"):
                if not entity or entity.id in self.created or entity.id in self.existing:
                    self.valid = False
                else:
                    self.created[entity.id] = None
            elif body.startswith("tag=ZONE ") and entity and entity.id in self.created and not self.created[entity.id]:
                self.created[entity.id] = entity.tag("ZONE")
            elif body == "BLOCK_END":
                self.added = {i for i, zone in self.created.items() if zone == "DECK"}
                self.valid = (self.zone(tracker, "DECK") == self.before | self.added
                              and len(self.added) == sum(self.copies.values()))
                self.created = None

    def remaining(self, tracker):
        if not self.valid or not self.ready or self.owner != tracker.local_player_id:
            return None
        # 只按原牌和副本两组扣除已亮出的离库牌。发现抽取可以改写 CREATOR，不能靠来源标签认副本。
        remaining = self.main + self.copies
        for group, cards in ((self.original, self.main), (self.added, self.copies)):
            known = Counter()
            for eid in group:
                e = tracker.entities[eid]
                if e.itag("CONTROLLER") != self.owner or not e.tag("ZONE"):
                    return None
                original = e.deck_source[0] if e.deck_source else e.card_id
                if original:
                    known[original] += 1
                if e.tag("ZONE") != "DECK" or e.deck_source is not None:
                    if not original:
                        return None
                    remaining[original] -= 1
                    if e.tag("ZONE") == "DECK":
                        remaining[e.card_id] += 1
            # 仍在牌库的明示牌号也应能解释，但不把任何牌号分配给匿名实体。
            if known - cards:
                return None
        return sorted(remaining.elements())


def check_setup(config, source):
    cfg = configparser.ConfigParser(interpolation=None)
    with config.open(encoding="utf-8-sig") as f:
        cfg.read_file(f)
    if not (cfg.getboolean("Power", "FilePrinting", fallback=False)
            and cfg.getboolean("Power", "Verbose", fallback=False)
            and cfg.getint("Power", "LogLevel", fallback=None) == 1):
        raise ValueError("Power 日志未按首测要求配置。未修改任何设置。")
    return decode_deck(read_code(source))


def save_latest(logs_root, folder):
    roots = log_roots() if logs_root is None else [logs_root]
    sessions = {path.resolve() for root in roots if (path := find_latest_session_dir(root))}
    session = max(sessions, key=lambda path: path.name, default=None)
    if len(sessions) > 1 and (any(not p.name.startswith("Hearthstone_") for p in sessions)
                              or sum(p.name == session.name for p in sessions) > 1):
        raise ValueError("多个日志目录无法区分最新启动，请保留原目录并核对启动时间")
    if not session or not (session / "Power.log").is_file():
        raise ValueError("最新游戏会话未生成 Power.log。请确认完全重启过游戏并已正常结算")
    lines = closed_game(session / "Power.log", None)
    folder.mkdir(mode=0o700, exist_ok=True, parents=True)
    dest = Path(tempfile.mkdtemp(prefix=session.name + "-", dir=folder))
    with (dest / "Power.log").open("x", encoding="utf-8", newline="") as out:
        out.writelines(line for _, line in lines)
    return dest


def snapshot(tracker, deck, choice_id, hogger=None):
    # 重来会回滚实体与牌库，后续回合号重新追平也不代表已恢复历史。
    if tracker.history_reset_seen:
        return None, "重来后局面和历史未核实"
    local = tracker.local_player_id
    if local not in (1, 2) or set(tracker.players) != {1, 2}:
        return None, "不能确定座位"
    for eid in tracker.players.values():
        player = tracker.entities[eid]
        if player.tag("PLAYSTATE") in ("WON", "LOST", "TIED", "CONCEDED", "DISCONNECTED", "QUIT"):
            return None, "已结束或离开对局"
        hero = tracker.entities.get(player.itag("HERO_ENTITY"))
        if not hero or (hero.tag("CLASS") not in CLASS_ENUM_MAP
                        and not hero.card_id.startswith(tuple(HERO_CLASS_PREFIX))):
            return None, "职业缺失"
    req = tracker.advisor_request()
    # 即使矛盾的手牌随后洗回牌库，张数相符也无法核实起手和剩余牌。
    if tracker.mulligan_card_conflict:
        return None, "换牌候选与手牌牌号冲突"
    if not req or ((choice_id is None) != (req["type"] == "advise")):
        return None, "缺少稳定的操作前状态"
    if choice_id is not None and tracker.advisor_choice_id(req) != choice_id:
        return None, "选择编号不符"
    if not deck:
        return None, "未提供起始牌表"
    if tracker._hero_class_of(local) != deck.hero_class:
        return None, "职业与牌表不符"
    reason = deck_limitation(deck, req["type"])
    if reason:
        return None, reason
    first = tracker.entities[tracker.players[local]].tag("FIRST_PLAYER")
    other_first = tracker.entities[tracker.players[3 - local]].tag("FIRST_PLAYER")
    if other_first in ("0", "1"):
        if first == other_first:
            return None, "先后手冲突"
        first = "0" if other_first == "1" else "1"
    if tracker.mulligan_offer:
        # 洗回牌库后只核对余牌张数会漏掉同职业的错误牌码。
        offered = tracker.mulligan_offer[1]["offered"]
        if Counter(c["cardId"] for c in offered) - Counter(tracker.own_deck_list):
            return None, "起手与牌表不符"
    for field in ("offered", "ownHand", "choiceOptions"):
        for card in req.get(field, ()):
            entity = tracker.entities[card["entityId"]]
            if entity.tag("COST"):
                continue
            # 客户端有时省略开局发给后手的幸运币的零费标签。
            if (field == "ownHand" and first == "0" and entity.card_id == "GAME_005"
                    and entity.tag("CARDTYPE") == "SPELL" and entity.itag("CREATOR") == tracker.game_entity_id):
                card["cost"] = 0
                continue
            return None, "卡牌费用未知"
    if req["type"] == "mulligan":
        hand = [tracker.entities[c["entityId"]] for c in req["offered"]]
        if (len({c.id for c in hand}) != len(hand)
                or sorted(c.itag("ZONE_POSITION") for c in hand) != list(range(1, len(hand) + 1))
                or any(c.itag("CONTROLLER") != local or c.tag("ZONE") != "HAND" for c in hand)
                or (first in ("0", "1") and (first == "1") == req["hasCoin"])):
            return None, "换牌座位、手牌或先后手不符"
        req["offered"].sort(key=lambda card: tracker.entities[card["entityId"]].itag("ZONE_POSITION"))
    else:
        if first not in ("0", "1"):
            return None, "先后手未知"
        req["weWentFirst"] = first == "1"
        if tracker.entities[tracker.players[3 - local]].itag("CURRENT_PLAYER") == 1:
            return None, "双方同时标记为当前玩家"
        if req["type"] == "advise" and tracker.pending_choice:
            return None, "尚有待选项"
        if req["type"] == "choose" and (req["choiceType"] != "GENERAL" or
                len(req["choiceOptions"]) < 2 or any(not x["cardId"] for x in req["choiceOptions"])):
            return None, "特殊或不完整选择"
        if req["type"] == "choose" and (
                tracker.pending_choice.get("invalid_new_discovery")
                or req["choiceSource"] not in PLAIN_DISCOVERIES
                or any(not tracker.entities[x["entityId"]].matches_new_discovery(x["cardId"], local)
                       for x in req["choiceOptions"])):
            return None, "无法按新牌入手还原该选择"
        if tracker.entities[tracker.game_entity_id].itag("TURN") <= 0:
            return None, "回合未知"
        for hero in req["ownHero"], req["enemyHero"]:
            if tracker.entities[hero["entityId"]].itag("HEALTH") <= 0:
                return None, "英雄生命值未知"
            if not hero["heroPowerId"] or tracker.entities[hero["heroPowerEntityId"]].itag("COST", -1) < 0:
                return None, "英雄技能或费用缺失"
        # 原生顾问按数组顺序放置实体，位置缺失时不能沿用解析器的默认次序。
        for zone in req["ownHand"], req["ownBoard"], req["enemyBoard"]:
            if any(c["zonePosition"] != i or c["cardId"] in ("", "INVALID", "UNKNOWN", "UNKNOWN_SECRET")
                   for i, c in enumerate(zone, 1)):
                return None, "己方手牌或场上实体、位置不完整"
        if any(tracker.entities[c["entityId"]].itag("HEALTH") <= 0 for c in req["ownBoard"] + req["enemyBoard"]):
            return None, "场上实体生命值或耐久未知"
        if tracker._available_mana(local) is None:
            return None, "可用法力未知"
        if not tracker.entities[tracker.players[3 - local]].tag("RESOURCES"):
            if req["turn"] != 1 or first != "1":
                return None, "对手法力上限未知"
            req["enemyHero"]["baseMana"] = 0
        if "JAIL_384" in deck.main:
            req["ownDeckRemaining"] = hogger.remaining(tracker) if hogger else None
            if req["ownDeckRemaining"] is None:
                return None, "霍格开局副本或离库牌无法核实"
        remaining = req["ownDeckRemaining"]
        size = sum(e.tag("ZONE") == "DECK" and e.itag("CONTROLLER") == local
                   for e in tracker.entities.values())
        if len(remaining) != size or any(cid in ("", "INVALID", "UNKNOWN", "UNKNOWN_SECRET") for cid in remaining):
            return None, "余牌不符或疑似占位"
        req["matchId"] = 0
    return req, None


def source_action(tracker, source):
    entity = tracker.entities.get(source)
    if (not entity or not entity.card_id or entity.itag("CONTROLLER") != tracker.local_player_id
            or len(tracker.option_entries.get(("POWER", source), ())) != 1
            or tracker.sub_options.get(source)):
        return None
    if entity.tag("ZONE") == "HAND":
        if entity.itag("PREPARE") or entity.itag("TRADEABLE") or tracker._hand_action_state(entity)["prepare"]:
            return None
        return "PLAY_CARD"
    if entity.tag("ZONE") == "PLAY" and entity.card_id not in OLD_GOD_CARD_IDS:
        return {"HERO": "HERO_ATTACK", "MINION": "MINION_ATTACK", "HERO_POWER": "HERO_POWER",
                "LOCATION": "ACTIVATE_LOCATION"}.get(entity.tag("CARDTYPE"))
    return None


def valid_target(req, action, target):
    enemies = [req["enemyHero"], *req["enemyBoard"]]
    if action in ("HERO_ATTACK", "MINION_ATTACK"):
        return sum(e["entityId"] == target and not e.get("isLocation") for e in enemies) == 1
    visible = [*enemies, req["ownHero"], *req["ownBoard"], *req["ownHand"]]
    return not target or sum(e["entityId"] == target for e in visible) == 1


def actual(line, options, tracker, req):
    fields = dict(re.findall(r"selected(Option|Target|SubOption|Position)=(-?\d+)", line))
    if "Option" not in fields or "Target" not in fields:
        return None
    entry = options.get(int(fields["Option"]))
    if not entry:
        return None
    kind, source, error = entry
    target = int(fields["Target"])
    if kind == "END_TURN" and not target and error in ("NONE", "INVALID"):
        return dict(type="END_TURN", source=0, target=0)
    action = source_action(tracker, source)
    if kind != "POWER" or error != "NONE" or not action or int(fields.get("SubOption", -1)) != -1:
        return None
    if not valid_target(req, action, target):
        return None
    if not tracker.allows_advice(dict(type=action, sourceEntityId=source, targetEntityId=target)):
        return None
    return dict(type=action, source=source, target=target, card=tracker.entities[source].card_id,
                position=fields.get("Position"))


def sent_choice(tail, following, local, req):
    if req["type"] != "choose":
        return None
    # 只在冻结请求后读相邻的本次发送。不能用服务器稍后的回显补选项。
    detail = re.compile(r"GameState\.SendChoices\(\)\s*-\s*(m_chosenEntities.*)")
    if tail.strip() == "ChoiceType=GENERAL":
        next_line = following and detail.search(following[0][1])
        if not next_line:
            return None
        tail, following = next_line[1], following[1:]
    if following and detail.search(following[0][1]):
        return None
    match = re.fullmatch(r"m_chosenEntities\[0\]=\[([^\[\]]+)\]", tail.strip())
    if not match:
        return None
    pairs = RE_BLOCK_REF_FIELD.findall(match[1])
    fields = dict(pairs)
    if len(fields) != len(pairs) or fields.get("player") != str(local):
        return None
    for card in req["choiceOptions"]:
        if (str(card["entityId"]) == fields.get("id")
                and card["cardId"] == normalize_card_id(fields.get("cardId"))):
            return dict(type="CHOOSE", source=card["entityId"], target=0)
    return None


def compare(tracker, req, played, reply):
    if not reply.get("ok") or reply.get("type") != req["type"] or reply.get("planReused"):
        return dict(status="顾问响应异常")
    if reply.get("warnings"):
        return dict(status="局面重建有警告")
    if req["type"] == "mulligan":
        keep = [c["EntityId"] for c in reply["keep"]]
        replace = [c["EntityId"] for c in reply["replace"]]
        if sorted((c["EntityId"], c["CardId"]) for c in reply["keep"] + reply["replace"]) != sorted(
                (c["entityId"], c["cardId"]) for c in req["offered"]):
            return dict(status="换牌选项不符")
        return dict(status="换牌单列", keep=keep, replace=replace)
    if req["type"] == "choose":
        picks = [x for x in reply["options"] if x["recommended"]]
        options = sorted((x["entityId"], x["cardId"]) for x in reply["options"])
        if len(picks) != 1 or options != sorted((x["entityId"], x["cardId"]) for x in req["choiceOptions"]):
            return dict(status="选择选项不符")
        pick = dict(status="选择单列", card=picks[0]["cardId"], entity=picks[0]["entityId"])
        if reply.get("postgameChoiceImmediateOnly"):
            pick["immediateOnly"] = True
        return pick
    if not reply.get("line"):
        return dict(status="缺少首步")
    step = reply["line"][0]
    result = dict(step=step, ms=reply["elapsedMs"], visits=reply["nodes"])
    if step.get("target") and not step.get("targetEntityId"):
        return dict(result, status="目标无法映射")
    if step["type"] == "END_TURN":
        if (step.get("sourceEntityId") or step.get("targetEntityId") or
                tracker.options.get(("END_TURN", 0), ("",))[0] not in ("NONE", "INVALID")):
            return dict(result, status="未通过客户端选项核对")
    else:
        kind = source_action(tracker, step["sourceEntityId"])
        if not kind or step.get("chooseOne", 0) > 0:
            return dict(result, status="模型动作类型不明确")
        if kind != step["type"]:
            return dict(result, status="模型动作与来源不符")
        if not valid_target(req, kind, step.get("targetEntityId", 0)):
            return dict(result, status="未通过客户端选项核对")
    if not tracker.allows_advice(step):
        return dict(result, status="未通过客户端选项核对")
    # 同一根可同时有成功访问和拒绝。旧回包的访问数无法区分这两种情况。
    if (type(reply.get("rootChoices")) is not int or reply["rootChoices"] < 1
            or type(reply.get("searchRejected")) is not bool or type(reply.get("policyFallback")) is not bool):
        return dict(result, status="缺少搜索记录")
    if reply["policyFallback"]:
        return dict(result, status="回退到策略网络")
    if reply["searchRejected"]:
        return dict(result, status="搜索存在拒绝")
    if reply["rootChoices"] == 1:
        return dict(result, status="引擎仅一项可选")
    if reply["nodes"] == 0:
        return dict(result, status="搜索零访问")
    if not played:
        return dict(result, status="真人动作不明确")
    if step["type"] == "END_TURN" and not any(
            kind == "POWER" and error == "NONE" for (kind, _), (error, _) in tracker.options.items()):
        return dict(result, status="客户端只记录到结束回合可选")
    # 站位和分支的编码随客户端版本变化。只比较类型、实体和目标，不声称整步相同。
    if (played["type"] == step["type"] == "PLAY_CARD" and played["source"] != step["sourceEntityId"]
            and played["target"] == step["targetEntityId"]
            and played["card"] == tracker.entities[step["sourceEntityId"]].card_id):
        return dict(result, status="同名不同副本，单列")
    same = played["type"] == step["type"] and (played["type"] == "END_TURN" or
            (played["source"], played["target"]) == (step["sourceEntityId"], step["targetEntityId"]))
    return dict(result, status="首选来源目标一致" if same else "首选来源目标分歧")


def review(path, number, code="", answers=(), *, deck_context=False):
    lines = closed_game(path, number)
    if deck_context and not code:
        raise ValueError("需要核实本人实际牌码和完整日志才能使用起始牌表与公开历史")
    deck = submitted_deck(code) if code else None
    if deck:
        check_match_mode(lines)
    beatrix = next((card for owner, card in deck.sideboards if owner == "JAIL_397"), "") if deck else ""
    tracker = PowerLogTracker("own", deck.main.elements() if deck else [], code, beatrix_card=beatrix,
                              pad_unknown_deck=False)
    hogger = None
    options = {}
    incomplete = False
    sent = set()
    requests, rows = [], []
    for pos, (i, line) in enumerate(lines):
        send = re.search(r"GameState\.SendOption\(\)\s*-\s*", line)
        choice = re.search(r"GameState\.SendChoices\(\)\s*-\s*id=(\d+)\b", line)
        if send or choice:
            # 先冻结请求。发送内容、真人选项和后续结算都不能进入推理文件。
            req, reason = snapshot(tracker, deck, int(choice[1]) if choice else None, hogger)
            key = ("choice", int(choice[1])) if choice else ("option", tracker.options_id)
            if key in sent:
                req, reason = None, "重复发送选择"
            sent.add(key)
            if send and (not options or tracker.options_id is None or incomplete):
                req, reason = None, "缺少本次合法选项"
            row = dict(line=i, turn=None if tracker.history_reset_seen else tracker.event_turn,
                       kind="option" if send else "choice")
            if req:
                if req["type"] == "mulligan" and "JAIL_384" in deck.main:
                    hogger = HoggerOpening(tracker, deck, req["offered"])
                if deck_context:
                    # 顾问在累计公开事件后再截窗。换牌估值与自博弈相同，起点为空历史。
                    req.update(matchId=0, postgameDeckConfirmed=True, postgameHistoryComplete=True,
                               historyEvents=[] if req["type"] == "mulligan" else tracker.history_events)
                row["id"] = tracker.advisor_choice_id(req)
                row["request"] = len(requests)
                requests.append(json.dumps(req, separators=(",", ":")))
                row["kind"] = req["type"]
                row["actual"] = (actual(line, options, tracker, req) if send
                                 else sent_choice(line[choice.end():], lines[pos + 1:pos + 3],
                                                  tracker.local_player_id, req))
                row["models"] = [compare(tracker, req, row["actual"], a[row["request"]]) for a in answers]
            else:
                row["skip"] = reason
            rows.append(row)
            options.clear()
            incomplete = True
        tracker.feed_line(line)
        if hogger:
            hogger.observe(tracker, line)
        event = RE_OPTIONS.search(line)
        if event:
            body = event[1].strip()
            if body.startswith("id="):
                options.clear()
                incomplete = not re.fullmatch(r"id=\d+", body)
            opt = RE_OPTION.match(body)
            if opt:
                index = int(body.split()[1])
                entry = tracker.option_entry
                if index in options:
                    incomplete = True
                options[index] = (*entry, opt[3]) if entry and index not in options else None
            elif body.startswith("option "):
                incomplete = True
            elif body.startswith("target "):
                target = RE_OPTION_TARGET.match(body)
                if not target or (target[2] == "NONE" and not tracker._resolve_entity_ref(target[1])):
                    incomplete = True
    if tracker.in_game or any(len(a) != len(requests) for a in answers):
        raise ValueError("结算或回包数量不符")
    return requests, rows


def check_requests(requests, models):
    first = None
    submitted = None
    for raw in requests:
        req = json.loads(raw)
        kind = req.get("type")
        code = req.get("deckCode")
        if (kind not in ("advise", "mulligan", "choose") or not isinstance(code, str)
                or not code.strip() or code.startswith("@") or req.get("matchId", 0) != 0):
            raise ValueError("需要独立的赛后请求和本人牌码原文")
        if submitted is None:
            submitted = code
            deck = submitted_deck(code)
        if submitted != code:
            raise ValueError("同一局的本人牌码不一致")
        reason = deck_limitation(deck, kind)
        if reason:
            raise ValueError(reason)
        marker = req.get("hasCoin" if kind == "mulligan" else "weWentFirst")
        if type(marker) is not bool:
            raise ValueError("赛后请求缺少明确的先后手")
        current = not marker if kind == "mulligan" else marker
        if first is not None and first != current:
            raise ValueError("同一局的先后手不一致")
        first = current
        if "lexquery100" not in models:
            continue
        if (req.get("matchId") != 0 or req.get("postgameDeckConfirmed") is not True
                or req.get("postgameHistoryComplete") is not True or not isinstance(req.get("historyEvents"), list)
                or (kind == "mulligan" and req["historyEvents"])
                or (kind != "mulligan" and (not isinstance(req.get("ownDeckRemaining"), list)
                                            or not isinstance(req.get("oppPlayed"), list)))):
            raise ValueError("lexquery 需要核实本人牌码和完整日志，再用 --deck-context 导出")


def load_answers(data, requests):
    pair = set(data["runs"])
    if (data["requests"] != requests or data["search"] != SEARCH
            or len(pair) != 2 or "r12a" not in pair or not pair <= MODELS.keys()):
        raise ValueError("响应对应的请求、参数或模型不符")
    check_requests(requests, pair)
    pool = list(json.loads(POOL.read_text(encoding="utf-8")))
    for model, run in data["runs"].items():
        info = run["ready"]
        expected = dict(status="ready", model=model, backend="autostone", eotEval="neural", rolloutK=16, decks=pool)
        if (any(info.get(k) != v for k, v in expected.items())
                or info.get("postgameDeckContext", False) is not (model == "lexquery100")):
            raise ValueError("顾问配置不符")
        if len(run["answers"]) != len(requests):
            raise ValueError("回包数量不符")
        for raw, reply in zip(requests, run["answers"]):
            kind = json.loads(raw)["type"]
            if reply.get("ok") and (reply.get("type") != kind or
                                   (kind != "mulligan" and reply.get("model") != model)):
                raise ValueError("返回类型或模型不符")
            if (kind == "choose" and reply.get("ok")
                    and reply.get("postgameChoiceImmediateOnly", False) is not (model == "lexquery100")):
                raise ValueError("发现估值方式与赛后模型不符")
    return {model: run["answers"] for model, run in data["runs"].items()}


def review_summary(rows):
    passed = {"首选来源目标一致", "首选来源目标分歧", "同名不同副本，单列"}
    checked, different, excluded = [], [], []
    skips = Counter()
    for number, row in enumerate(rows, 1):
        if "skip" in row:
            skips[row["skip"]] += 1
        elif row["kind"] == "advise" and len(row["models"]) == 2:
            pair = row["models"]
            if all(m.get("status") in passed for m in pair):
                checked.append(number)
                steps = [m["step"] for m in pair]
                keys = {(s["type"], s.get("sourceEntityId") or 0, s.get("targetEntityId") or 0) for s in steps}
                if len(keys) == 2:
                    different.append(number)
            else:
                excluded.append(number)
    sides = []
    for i in range(2):
        models = [rows[n - 1]["models"][i] for n in checked]
        times = sorted(m["ms"] for m in models)
        sides.append(dict(status=Counter(m["status"] for m in models),
                          ms=[times[ceil(p * len(times)) - 1] for p in (0.5, 0.95)] if times else []))
    return dict(skips=skips, checked=checked, different=different, excluded=excluded, sides=sides)


def render(rows, requests, order):
    names = json.loads((POOL.parents[1] / "client/card_names_zh.json").read_text(encoding="utf-8"))
    shown, used = [], {}
    for row in rows:
        if "skip" in row:
            shown.append(row)
            continue
        req = json.loads(requests[row["request"]])
        state = {k: req[k] for k in ("ownHero", "enemyHero", "ownBoard", "enemyBoard", "ownHand", "offered",
                                    "choiceOptions", "choiceSource", "enemyHandCount", "opponentClass", "hasCoin",
                                    "weWentFirst")
                 if k in req}
        ids = {state.get("choiceSource")}
        ids.update(m.get("step", {}).get("ability") for m in row["models"])
        for group in state.values():
            for item in group if isinstance(group, list) else [group]:
                if isinstance(item, dict):
                    ids.update((item.get("cardId"), item.get("heroPowerId"), (item.get("weapon") or {}).get("cardId")))
        used.update({cid: names[cid] for cid in sorted(ids & names.keys())})
        shown.append(dict(row, state=state))
    data = dict(rows=shown, names=used, order=[MODELS[m] for m in order], summary=review_summary(rows))
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    return Path(__file__).with_suffix(".html").read_text(encoding="utf-8").replace("/*DATA*/null", payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--game", required=True, type=int, help="从 1 起，按 CREATE_GAME 顺序")
    parser.add_argument("--deck", type=Path, help="含一副本人套牌代码的文本，省略时只核查日志")
    parser.add_argument("--deck-context", action="store_true", help="已核实本人牌码且整局日志连续，保留完整可见前缀")
    parser.add_argument("--out", type=Path, help="新建私有目录，保存请求与单独的人类操作记录")
    parser.add_argument("--answers", type=Path, help="由 postgame_infer.py 生成的双模型结果")
    args = parser.parse_args()
    if bool(args.out) != bool(args.deck) or (args.answers and not args.out):
        parser.error("导出或复核需要同时指定 --deck 和 --out")
    code = read_code(args.deck) if args.deck else ""
    requests, rows = review(args.log, args.game, code, deck_context=args.deck_context)
    print(json.dumps(dict(sends=len(rows), requests=len(requests),
                          counts=Counter(row.get("skip", row["kind"]) for row in rows)), ensure_ascii=False))
    if not args.out:
        return
    batch = "".join(r + "\n" for r in requests)
    req_file = args.out / "requests.jsonl"
    if not requests:
        raise ValueError("没有可用的操作前状态")
    if args.answers:
        if req_file.read_text(encoding="utf-8") != batch:
            raise ValueError("待核对的请求与本次对局不一致")
        if json.loads((args.out / "observed.json").read_text(encoding="utf-8")) != rows:
            raise ValueError("本人的原始操作记录已改变")
        answers = load_answers(json.loads(args.answers.read_text(encoding="utf-8")), requests)
        order = list(answers)
        secrets.SystemRandom().shuffle(order)
        verified, rows = review(args.log, args.game, code, [answers[m] for m in order], deck_context=args.deck_context)
        if verified != requests:
            raise ValueError("复盘时请求发生变化")
        with (args.out / "review.html").open("x", encoding="utf-8") as f:
            f.write(render(rows, requests, order))
        rows = dict(order=order, rows=rows)
        name = "review.json"
    else:
        check_requests(requests, ("lexquery100",) if args.deck_context else ())
        args.out.mkdir(mode=0o700)
        with req_file.open("x", encoding="utf-8") as f:
            f.write(batch)
        name = "observed.json"
    with (args.out / name).open("x", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
