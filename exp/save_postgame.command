#!/bin/zsh
set -eu
umask 077
cd "${0:A:h:h}"
if pgrep -x Hearthstone >/dev/null; then
    echo '请先结算并完全退出炉石传说，再双击本文件。'
    exit 1
fi
python3 -B - <<'PY'
from pathlib import Path
import sys
sys.path.insert(0, "exp")
from postgame import check_match_mode, closed_game, read_code, save_latest

folder = Path("data/postgame")
try:
    game = save_latest(None, folder)
    print("已将最新一局保存在本机", game.resolve())
    if not check_match_mode(closed_game(game / "Power.log", 1)):
        print("日志缺少完整模式标记，请手动确认打的是标准天梯。")
    source = folder / "我的套牌.txt"
    if not source.exists():
        source.touch(mode=0o600, exist_ok=False)
    code = read_code(source)
    with (game / "own.txt").open("x", encoding="utf-8") as f:
        f.write(code + "\n")
    print("已解析并保存标准套牌。请核对启动时间和牌码确属这局。")
except (OSError, ValueError) as exc:
    raise SystemExit(str(exc))
print("没有上传文件或运行模型。可以回到本次对话开始赛后复盘。")
PY
