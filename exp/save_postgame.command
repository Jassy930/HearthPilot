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
from postgame import read_code, save_latest
from client.hs_config import find_logs_root

folder = Path("data/postgame")
try:
    game = save_latest(find_logs_root(), folder)
    print("已将最新一局保存在本机", game.resolve())
    source = folder / "我的套牌.txt"
    if not source.exists():
        source.touch(mode=0o600, exist_ok=False)
    code = read_code(source)
    with (game / "own.txt").open("x", encoding="utf-8") as f:
        f.write(code + "\n")
    print("已保存这一局的套牌代码。请核对它确实是本局使用的套牌。")
except (OSError, ValueError) as exc:
    raise SystemExit(str(exc))
print("没有上传文件或运行模型。可以回到本次对话开始赛后复盘。")
PY
