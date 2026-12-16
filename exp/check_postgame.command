#!/bin/zsh
set -eu
cd "${0:A:h:h}"
python3 -B - <<'PY'
import configparser
from pathlib import Path
import sys
sys.path.insert(0, "exp")
from postgame import check_setup, deck_limitation
from client.hs_config import default_hs_config_dir

try:
    deck = check_setup(default_hs_config_dir() / "log.config", Path("data/postgame/我的套牌.txt"))
except (OSError, ValueError, configparser.Error) as exc:
    raise SystemExit(str(exc))
print("Power 日志配置已核对，实际写入要等游戏重启后确认。")
print(f"标准模式 · {deck.hero_class} · 主牌 {sum(deck.main.values())} 张"
      f"（含组件 {sum(deck.companions.values())} 张）· 备牌 {sum(deck.sideboards.values())} 张")
reason = deck_limitation(deck, "advise")
opening_changes = {"JAIL_384", "TIME_020", "TIME_875t", "JAIL_397"} & deck.main.keys()
if reason:
    print(reason + "。仍可保存日志。")
if opening_changes:
    print("这副牌会在开局改变牌库。余牌不能核实时会跳过相关操作。")
if "TIME_005" in deck.main:
    print("时空大盗拉法姆依赖整局出牌历史，后期效果仍需人工复核。")
if reason or opening_changes or "TIME_005" in deck.main:
    print("首测若想多看几步，建议选另一副熟悉的普通 30 张标准套牌。")
print("请和游戏内套牌核对。能解析牌码不代表规则全部一致。结算退出后再点「保存最近一局」。")
PY
