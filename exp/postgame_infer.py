"""在已分配的 GPU 上处理封存局面的请求文件。没有实时输入和客户端连接。"""

import argparse
import json
import os
from pathlib import Path
import select
import subprocess

from postgame import MODELS, POOL, SEARCH, load_answers


def run(build, model, policy, batch):
    env = dict(os.environ, HEARTHPILOT_DECK_PREP="0", HEARTHPILOT_DECK_GRAPHS="0",
               AUTOSTONE_BENCH_CLIENT_CACHE="1")
    with subprocess.Popen([build / "policy_server", policy], env=env, stdout=subprocess.PIPE, text=True) as server:
        try:
            if not select.select([server.stdout], [], [], 120)[0]:
                raise TimeoutError("等待原生服务超时")
            ready = server.stdout.readline().split()
            if len(ready) != 2 or ready[0] != "READY":
                raise RuntimeError("原生服务启动失败")
            cmd = [build / "cpp/Experiment", "autostone-advisor-serve", f"model=gpu:127.0.0.1:{int(ready[1])}/0",
                   f"label={model}", f"decks={POOL.resolve()}", *SEARCH]
            result = subprocess.run(cmd, input=batch.encode("utf-8"), stdout=subprocess.PIPE, check=True, env=env,
                                    cwd=POOL.resolve().parents[1], timeout=600)
        finally:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
    header, *answers = map(json.loads, result.stdout.decode("utf-8-sig").splitlines())
    return dict(ready=header, answers=answers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("requests", type=Path)
    parser.add_argument("--build", type=Path, required=True)
    for name in MODELS:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    batch = args.requests.read_text(encoding="utf-8")
    requests = batch.splitlines()
    if not requests or args.out.exists() or args.exflat.samefile(args.r12a):
        parser.error("需要非空请求、全新输出路径和不同的模型文件")
    for raw in requests:
        req = json.loads(raw)
        if (req["type"] not in ("advise", "mulligan", "choose") or not req.get("deckCode")
                or req.get("matchId", 0) != 0):
            parser.error("缺少本人牌表或请求类型不符")
    runs = {m: run(args.build.resolve(), m, getattr(args, m), batch) for m in MODELS}
    result = dict(search=SEARCH, requests=requests, runs=runs)
    load_answers(result, requests)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False)


if __name__ == "__main__":
    os.umask(0o077)
    main()
