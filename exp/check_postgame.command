#!/bin/zsh
set -eu
cd "${0:A:h:h}"
python3 -B - <<'PY'
import configparser
from pathlib import Path
import sys
sys.path.insert(0, "exp")
from postgame import check_setup
from client.hs_config import default_hs_config_dir

try:
    deck = check_setup(default_hs_config_dir() / "log.config", Path("data/postgame/我的套牌.txt"))
except (OSError, ValueError, configparser.Error) as exc:
    raise SystemExit(str(exc))
print("Power 日志配置已核对，实际写入要等游戏重启后确认。")
print(f"标准模式 · {deck.hero_class} · 主牌 {sum(deck.main.values())} 张"
      f"（含组件 {sum(deck.companions.values())} 张）· 备牌 {sum(deck.sideboards.values())} 张")
print("请和游戏内套牌核对。能解析牌码不代表规则全部一致。结算退出后再点「保存最近一局」。")
PY
