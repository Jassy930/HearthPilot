"""在已分配的 GPU 上处理封存局面的请求文件。没有实时输入和客户端连接。"""

import argparse
import json
import os
from pathlib import Path
import select
import subprocess
from zipfile import ZipFile

from postgame import MODELS, POOL, SEARCH, check_requests, load_answers


def check_policy(model, path):
    # 顾问会原样回显传入的标签。导出元数据只能验证结构和遮罩，具体训练批次另核对对战清单。
    with ZipFile(path) as package:
        vocab, = [name for name in package.namelist() if name.endswith("/extra/vocab.json")]
        info = json.loads(package.read(vocab))
        mode = package.read(vocab.removesuffix("vocab.json") + "preprocess").split()[:2]
    public = model == "lexquery100"
    if (mode != [b"3", b"deck_v2" if public else b"none_v2"] or info.get("arch_version") != 3
            or info.get("static_weights") is not True or info.get("mask_hand_age") is not True
            or info.get("has_delta_head") is not (model == "r12a")
            or info.get("use_deck_context", False) is not public
            or info.get("history_mode") != ("public" if public else "none")
            or info.get("action_head") != {"lexquery100": "query", "exflat": "flat"}.get(model)
            or (public and (info.get("public_history") != "recent" or info.get("card_init") != "lexical"
                            or info.get("token_init") != "both"))):
        raise ValueError(f"{model} 的权重结构或公平输入设置不符")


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
    candidate = parser.add_mutually_exclusive_group(required=True)
    for name in MODELS:
        if name != "r12a":
            candidate.add_argument("--" + name, type=Path)
    parser.add_argument("--r12a", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    batch = args.requests.read_text(encoding="utf-8")
    requests = batch.splitlines()
    name = next(m for m in MODELS if m != "r12a" and getattr(args, m))
    policies = {name: getattr(args, name), "r12a": args.r12a}
    if not requests or args.out.exists() or policies[name].samefile(args.r12a):
        parser.error("需要非空请求、全新输出路径和不同的模型文件")
    try:
        check_requests(requests, policies)
    except ValueError as exc:
        parser.error(str(exc))
    for model, path in policies.items():
        check_policy(model, path)
    runs = {m: run(args.build.resolve(), m, path, batch) for m, path in policies.items()}
    result = dict(search=SEARCH, requests=requests, runs=runs)
    load_answers(result, requests)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False)


if __name__ == "__main__":
    os.umask(0o077)
    main()
