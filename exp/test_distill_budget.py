import json
import math

import pytest

from distill_budget import estimate, rate


@pytest.fixture
def run(tmp_path):
    # 101 步，前四次各切 25 步。完整验证 320 局，保留首批预读 1 秒。
    rows = []
    seconds = 8.
    for step in (0, 25, 50, 75, 100, 101):
        full = step in (0, 101)
        seconds += (320 if full else 128) * .02
        row = dict(step=step, epoch=int(step > 0), train_games=403, val_games=320, holdout_games=12,
                   branch_lr_scale=10, defer_holdout=True)
        row["val_policy_kl" if full else "probe_policy_kl"] = .1
        if step:
            seconds += (step - rows[-1]["step"]) * .04 + (step == 25)
            row["lr"] = 3e-7 + (3e-6 - 3e-7) * (1 + math.cos(math.pi * ((step - 5) / 96))) / 2
        rows.append(dict(row, seconds=seconds))
    (tmp_path / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    (tmp_path / "resume.pt").write_bytes(b"z" * 110)
    (tmp_path / "final.pt").write_bytes(b"z" * 45)
    return tmp_path


@pytest.mark.parametrize("train,val,steps,warmup,area", [
    (45000, 5000, 11250, 562, 6159.45), (90000, 10000, 22500, 1125, 12318.8),
    (32898, 3630, 8225, 411, 4503.25), (65876, 7318, 16469, 823, 9016.85)])
def test_expansion_keeps_schedule_and_counts_only_intermediate_probes(run, train, val, steps, warmup, area):
    for interval in (500, 1000):
        result = estimate(run, train, val, interval, lr=3e-6)
        probes = math.ceil(steps / interval) - 1
        assert (result["steps"], result["warmup"]) == (steps, warmup)
        assert result["resume_writes"] == probes + 2
        assert result["probe_games"] == probes * 128
        assert result["written_bytes_est"] == 90 + 110 * (probes + 1)
        assert (result["retained_bytes_est"], result["peak_bytes_est"]) == (155, 220)
        assert result["first_checkpoint_s_est"] == pytest.approx(8 + .02 * val)
        assert result["to_final_report_s_est"] == pytest.approx(9 + .04 * steps + .02 * (val * 2 + probes * 128))
        assert result["longest_checkpoint_gap_s_est"] == pytest.approx(.04 * (steps - probes * interval) + .02 * val)
        assert result["branch_peak_lr"] == pytest.approx(3e-5)
        assert result["lr_sum"] == pytest.approx(area * 3e-6)
        assert result["final_lr"] == pytest.approx(3e-7)
        assert rate(warmup, steps, 3e-6) == pytest.approx(3e-6)


def test_final_batch_does_not_trigger_an_extra_probe(run):
    same = estimate(run, 403, 320, 25, lr=3e-6)
    end = json.loads((run / "metrics.jsonl").read_text().splitlines()[-1])
    assert same["to_final_report_s_est"] == pytest.approx(end["seconds"])
    once = estimate(run, 403, 320, 101, lr=3e-6)
    assert once["probe_games"] == 0 and once["resume_writes"] == 2
    assert once["peak_bytes_est"] == once["retained_bytes_est"]
    assert once["longest_checkpoint_gap_s_est"] == pytest.approx(1 + .04 * 101 + .02 * 320)


def test_parallel_validation_and_serial_probe_use_separate_costs(run):
    path = run / "metrics.jsonl"
    rows = list(map(json.loads, path.read_text().splitlines()))
    for row in rows:
        step = row["step"]
        row["validation_workers"] = 2
        row["evaluation_seconds"] = 320 * .01 if not step else 320 * .005 if step == 101 else 128 * .02
        row["seconds"] -= 320 * (.01 + (.015 if step == 101 else 0))
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    result = estimate(run, 403, 1000, 25, lr=3e-6)
    assert result["validation_workers"] == 2
    assert result["probe_game_ms_est"] == pytest.approx(20)
    assert result["validation_game_ms_est"] == pytest.approx(5)
    assert result["first_checkpoint_s_est"] == pytest.approx(18)
    assert result["to_final_report_s_est"] == pytest.approx(9 + 101 * .04 + 1000 * .015 + 4 * 128 * .02)
    assert result["longest_checkpoint_gap_s_est"] == pytest.approx(5.04)
    for key in ("evaluation_seconds", "validation_workers"):
        changed = [dict(row) for row in rows]
        del changed[2][key]
        path.write_text("".join(json.dumps(row) + "\n" for row in changed))
        with pytest.raises(ValueError, match="validation workers"):
            estimate(run, 403, 1000, 25, lr=3e-6)


@pytest.mark.parametrize("change,reason", [
    ({"lr": 3e-6}, "learning rate"), ({"defer_holdout": False}, "without holdout"),
    ({"step": 77}, "regular probes"), ({"seconds": 1.}, "increasing"),
    ({"branch_lr_scale": 1}, "consistent run"), ({"holdout_policy_kl": .2}, "holdout")])
def test_mismatched_reference_cannot_supply_a_budget(run, change, reason):
    path = run / "metrics.jsonl"
    rows = list(map(json.loads, path.read_text().splitlines()))
    rows[3].update(change)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match=reason):
        estimate(run, 45000, 5000, 1000, lr=3e-6)
