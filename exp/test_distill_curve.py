import json

import pytest
import torch

from distill_curve import curves, read_run


def training(scale=1.):
    settings = dict(student="multideck", public_history="public_counts", batch_games=2, epochs=2,
                    seed=42, device="cuda", bf16=True, lr=3e-4,
                    collector=("private/checkpoint", 123, 456),
                    source=dict(files=[("private/shard", 10, 20)], mask_hand_age=True, eot=(True, 3), held=[20]))
    history = []
    for i, (n, kl) in enumerate([(0, None), (2, 1.), (5, .7), (6, .6), (1, .4), (3, .3), (8, .2)]):
        row = dict(step=i, epoch=(i + 2) // 3, train_games=5, val_games=200, holdout_games=2,
                   params=8, seconds=i + .1)
        if i:
            row.update(search_policy_steps=n, train_policy_kl=kl * scale)
        if i % 3:
            row.update(probe_policy_kl=scale / (i + 1))
        else:
            row.update(val_policy_kl=scale / (i + 1), holdout_policy_kl=scale / (i + 2))
        history.append(row)
    return settings, history


def test_window_uses_target_counts_and_resets_per_epoch(tmp_path):
    a = training()
    torch.save(dict(settings=a[0], history=a[1]), tmp_path / "resume.pt")
    b = training(.5)
    b[1].pop(1)  # 只有参照组在第 1 步保存了中间断点。
    report = curves(dict(base=read_run(tmp_path), next=b))
    assert "private" not in json.dumps(report)
    points = report["points"]
    assert [p["games_seen"] for p in points] == [0, 4, 5, 7, 9, 10]
    assert [p["window_targets"] for p in points] == [0, 5, 1, 1, 2, 5]
    assert [p["models"]["base"]["window_train_kl"] for p in points[1:]] == pytest.approx([.7, .1, .4, .25, .14])
    assert [p["probe_games"] for p in points] == [0, 128, 0, 128, 128, 0]
    probe = points[1]["models"]["next"]
    assert "val" not in probe and "holdout" not in probe
    assert probe["probe"]["delta_policy_kl"] == pytest.approx(-.5 / 3)
    end = points[-1]["models"]["next"]
    assert "probe" not in end
    assert end["val"]["delta_policy_kl"] == pytest.approx(-.5 / 7)
    assert end["holdout"]["delta_policy_kl"] == pytest.approx(-.5 / 8)


@pytest.mark.parametrize("key,value", [
    ("collector", ("other", 123, 456)), ("source", dict(mask_hand_age=True, held=[3])),
    ("seed", 43), ("batch_games", 4), ("epochs", 3), ("bf16", False), ("device", "cpu"),
])
def test_unmatched_budget_split_or_prior_is_not_a_control(key, value):
    other = training()
    other[0][key] = value
    with pytest.raises(ValueError, match=key):
        curves(dict(ref=training(), other=other))


def test_legacy_history_unmasked_input_or_unequal_visits():
    settings, history = training()
    with pytest.raises(ValueError, match="public_counts"):
        curves(dict(legacy=(dict(settings, public_history="counts"), history)))
    with pytest.raises(ValueError, match="masked"):
        curves(dict(legacy=(dict(settings, source={}), history)))
    with pytest.raises(ValueError, match="EOT"):
        curves(dict(legacy=(dict(settings, source=dict(mask_hand_age=True, eot=(True, 2))), history)))
    history[-1]["search_policy_steps"] += 1
    with pytest.raises(ValueError, match="budget"):
        curves(dict(ref=training(), other=(settings, history)))


def test_final_pair_requires_only_the_declared_change():
    key = "single_win_odds"
    settings, history = training()
    settings.update(public_history="recent", initial_weights=settings["collector"], branch_lr_scale=10)
    candidate = dict(settings, single_win_odds=2)
    runs = dict(q1=(settings, history), q2=(candidate, history))
    with pytest.raises(ValueError, match="public_counts"):
        curves(runs)
    assert curves(runs, only_change=key)["models"]["q2"][key] == 2
    with pytest.raises(ValueError, match="Expected only"):
        curves(runs, only_change="lr")
    candidate["branch_lr_scale"] = 1
    with pytest.raises(ValueError, match="branch_lr_scale"):
        curves(runs, only_change=key)


@pytest.mark.parametrize("left,right", [("public_counts", "recent"), ("recent", "public_counts"),
                                        ("turns", "decay")])
def test_history_ablation_only_allows_public_modes_and_matching_budgets(left, right):
    a, b = training(), training(.9)
    a[0].update(public_history=left, action_head="query")
    b[0].update(public_history=right, action_head="query")
    runs = dict(control=a, candidate=b)
    with pytest.raises(ValueError, match="public_counts"):
        curves(runs)
    paired = curves(runs, only_change="public_history")
    assert paired["models"]["candidate"]["public_history"] == right
    assert paired["points"][-1]["models"]["candidate"]["val"]["delta_policy_kl"] < 0
    b[0]["action_head"] = "flat"
    with pytest.raises(ValueError, match="action_head"):
        curves(runs, only_change="public_history")
    b[0].update(action_head="query", public_history="counts")
    with pytest.raises(ValueError, match="public_counts"):
        curves(runs, only_change="public_history")
    del b[0]["public_history"]
    with pytest.raises(ValueError, match="public_counts"):
        curves(runs, only_change="public_history")


def test_capacity_report_keeps_pre_resume_peak_outside_common_steps():
    a, b = training(), training()
    b[0]["v4_size"] = "m"
    for row in b[1]:
        row.update(v4_size="m", params=12, peak_cuda_bytes=90 if row["step"] == 1 else 60)
    a[1].pop(1)
    report = curves(dict(s=a, m=b), only_change="v4_size")
    assert report["models"]["s"]["peak_cuda_bytes"] is None
    assert report["models"]["m"]["peak_cuda_bytes"] == 90
    assert report["points"][-1]["models"]["m"]["peak_cuda_bytes"] == 60
    for field, bad in (("params", 8), ("v4_size", "l")):
        original = b[1][1][field]
        b[1][1][field] = bad
        with pytest.raises(ValueError, match="parameter count or v4_size"):
            curves(dict(s=a, m=b))
        b[1][1][field] = original


def test_final_pair_rejects_partial_swapped_and_mislabeled_weights(tmp_path):
    key = "single_win_odds"
    settings, history = training()
    settings[key] = 2
    weights = dict(config={}, vocab={}, state_dict=dict(w=torch.tensor([1.])))
    final = dict(weights, step=6, epoch=2, **{k: settings[k] for k in ("seed", "lr", "student", key)})
    torch.save(dict(weights, settings=settings, history=history[:-1]), tmp_path / "resume.pt")
    with pytest.raises(ValueError, match="incomplete"):
        read_run(tmp_path, final_key=key)
    torch.save(dict(weights, settings=settings, history=history), tmp_path / "resume.pt")
    for change, reason in ((dict(step=3), "step"), (dict(single_win_odds=1), key),
                           (dict(state_dict=dict(w=torch.tensor([2.]))), "weights")):
        torch.save(dict(final, **change), tmp_path / "final.pt")
        with pytest.raises(ValueError, match=reason):
            read_run(tmp_path, final_key=key)
