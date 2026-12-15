"""用同配置的单轮蒸馏计时估算扩量成本。仅解析 metrics.jsonl 和两个检查点的文件大小。"""

import argparse
import json
import math
from pathlib import Path


def rate(step, steps, peak):
    warmup = max(1, steps // 20)
    if step <= warmup:
        return peak * step / warmup
    progress = (step - warmup) / (steps - warmup)
    return peak * (.55 + .45 * math.cos(math.pi * progress))


def estimate(folder, train_games, val_games, save_every, *, lr, batch_games=4):
    if min(train_games, val_games, save_every, batch_games) < 1 or not math.isfinite(lr) or lr <= 0:
        raise ValueError("Expected positive counts and peak learning rate")
    final = (folder / "final.pt").stat().st_size
    resume = (folder / "resume.pt").stat().st_size
    rows = [json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines()]
    if len(rows) < 4:
        raise ValueError("Need initial validation, at least two probes and final validation")
    start, first, last, end = rows[0], rows[1], rows[-2], rows[-1]
    total = math.ceil(start["train_games"] / batch_games)
    interval, full = first["step"], start["val_games"]
    if interval < 1 or full <= 128 or [r["step"] for r in rows] != [*range(0, total, interval), total]:
        raise ValueError("Expected a complete single epoch, regular probes and more than 128 validation games")
    scale = start.get("branch_lr_scale", 1.)
    for i, r in enumerate(rows):
        step = r["step"]
        if (r["epoch"] != int(step != 0) or any(r[k] != start[k] for k in ("train_games", "val_games", "holdout_games"))
                or r.get("branch_lr_scale", 1.) != scale or (r["holdout_games"] and not r.get("defer_holdout"))
                or "holdout_policy_kl" in r
                or ("val_policy_kl" if step in (0, total) else "probe_policy_kl") not in r):
            raise ValueError("Expected one consistent run without holdout scoring")
        if i and not math.isclose(r["lr"], rate(step, total, lr), rel_tol=1e-12):
            raise ValueError(f"Unexpected learning rate at step {step}")
        if not math.isfinite(r["seconds"]) or (i and r["seconds"] <= rows[i - 1]["seconds"]):
            raise ValueError("Expected increasing elapsed seconds")

    # 跳过预读启动，用中间等长抽查和末段全量验证分离两项成本。
    middle = (last["seconds"] - first["seconds"]) / (len(rows) - 3)
    tail = end["seconds"] - last["seconds"]
    remaining = total - last["step"]
    step_s = (middle * full - tail * 128) / (interval * full - remaining * 128)
    game_s = (tail - remaining * step_s) / full
    if min(step_s, game_s) <= 0:
        raise ValueError("Cannot separate training and validation from these timings")
    steps = math.ceil(train_games / batch_games)
    probes = (steps - 1) // save_every
    probe_games = probes * min(128, val_games)
    extra_eval = 2 * (val_games - full) + probe_games - (len(rows) - 2) * 128
    elapsed = end["seconds"] + (steps - total) * step_s + extra_eval * game_s
    initial = start["seconds"] + (val_games - full) * game_s
    if min(initial, elapsed) <= 0:
        raise ValueError("Timings cannot be extrapolated to this split")
    # 末批先全量验证再替换断点，中断可能需要重做整个末次验证。
    startup = max(0., first["seconds"] - start["seconds"] - middle)
    tail_gap = (steps - probes * save_every) * step_s + val_games * game_s
    first_gap = save_every * step_s + min(128, val_games) * game_s if probes else tail_gap
    return dict(train_games=train_games, val_games=val_games, steps=steps, warmup=max(1, steps // 20),
                peak_lr=lr, branch_peak_lr=lr * scale, final_lr=rate(steps, steps, lr),
                lr_sum=math.fsum(rate(i, steps, lr) for i in range(1, steps + 1)),
                save_every=save_every, probe_games=probe_games, resume_writes=probes + 2,
                update_ms_est=1000 * step_s, validation_game_ms_est=1000 * game_s,
                first_checkpoint_s_est=initial, to_final_report_s_est=elapsed,
                longest_checkpoint_gap_s_est=max(first_gap + startup, tail_gap),
                # 第 0 步未建立 AdamW 动量，用终权重大小近似。临时文件写完再替换旧恢复点。
                written_bytes_est=2 * final + (probes + 1) * resume,
                retained_bytes_est=resume + final, peak_bytes_est=resume + (max(final, resume) if probes else final))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="同一架构和设备、完整单轮、无中途重启的训练目录")
    parser.add_argument("--train-games", type=int, required=True, help="目标切分实际训练局数，已剔除留出")
    parser.add_argument("--val-games", type=int, required=True, help="目标切分普通验证局数")
    parser.add_argument("--batch-games", type=int, default=4)
    parser.add_argument("--lr", type=float, required=True, help="原训练的主干峰值，逐点检查未取整的学习率")
    parser.add_argument("--save-every", type=int, nargs="+", default=[500, 1000])
    args = parser.parse_args()
    for interval in args.save_every:
        print(json.dumps(estimate(args.folder, args.train_games, args.val_games, interval,
                                  lr=args.lr, batch_games=args.batch_games), allow_nan=False))
