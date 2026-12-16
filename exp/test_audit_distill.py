"""合成已保存的单轮记录，不执行更新或推理。"""

import json

import pytest
import torch

from audit_distill import audit, initial_student, LR
from distill_budget import rate
from distill_data import data_files, file_stamp
from test_card_semantics import catalog
from test_distill_resume import tiny
from test_duel_external import deck, plan
from test_train_distill import VOCAB
import train_autostone as auto


def write_run(root, monkeypatch, student):
    monkeypatch.setattr("deck_pool.decode_deck", deck)
    monkeypatch.setattr("train_distill.random_model", tiny)
    dirs = [root / "one", root / "two"]
    splits = [[], [], []]
    for i, folder in enumerate(dirs):
        first = 10 + 4 * i
        p = plan(folder, first, {"A": "abcde", "B": "fghij"})
        p.write_text(json.dumps(dict(json.loads(p.read_text()), Pairs=[[0, 1]] * 4)))
        (folder / "rollout-0.jsonl").write_text("{}\n" * 8)
        for j in range(8):
            seed = first + j // 2
            splits[int(seed % 10 == 0)].append((i, j * 3, seed))
    source = dict(files=data_files(dirs)[1], held=[], dense_dim=128, mask_hand_age=True, eot=(True, 3))
    index, teacher = root / "index.pt", root / "teacher.pt"
    torch.save(dict(source=source, splits=splits, mean=torch.zeros(128), std=torch.ones(128)), index)
    torch.save(dict(vocab=VOCAB), teacher)
    model = initial_student(student, 42, VOCAB)
    optimizer = auto.online_optimizer(model, LR)
    saved = optimizer.state_dict()
    weight = model.pol_head2.weight
    pos = next(i for i, p in enumerate(optimizer.param_groups[0]["params"]) if p is weight)
    slot = dict(exp_avg=torch.zeros_like(weight), exp_avg_sq=torch.ones_like(weight))
    saved["state"][pos] = slot
    base = dict(student="base" if student == "B" else "multideck", **model.config.variants())
    recipe = dict(**base, seed=42, epochs=1, batch_games=4, lr=LR, bf16=True,
                  source=source, collector=file_stamp(teacher), device="cuda")
    history, snapshots = [], []
    for step in (0, 1, 3, 4):
        row = dict(**base, epoch=int(step > 0), step=step, train_games=14, val_games=2, holdout_games=0,
                   use_deck_context=model.config.use_deck_context, from_collector=False, mask_hand_age=True,
                   params=sum(p.numel() for p in model.parameters()), seconds=step + 1., peak_cuda_bytes=256)
        row["val_policy_kl" if step in (0, 4) else "probe_policy_kl"] = .25
        history.append(row)
        if not step:
            continue
        row.update(search_policy_steps=8 * step, train_policy_kl=.5, lr=rate(step, 4, LR))
        for group in saved["param_groups"]:
            group["lr"] = row["lr"]
        with torch.no_grad():
            weight.add_(.01)
        slot["step"] = torch.tensor(float(step))
        path = root / "resume.pt" if step == 4 else root / f"step-{step}.pt"
        if step != 4:
            snapshots.append(path)
        auto.save_checkpoint(path, model, VOCAB, optimizer=saved, settings=recipe, history=history,
                             train_totals=(8 * step, 4. * step), rng=torch.get_rng_state(),
                             cuda_rng=torch.arange(16, dtype=torch.uint8))
    auto.save_checkpoint(root / "final.pt", model, VOCAB, **base, seed=42, epoch=1, step=4, lr=LR, from_collector=False)
    (root / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in history))
    return dict(run=root, student=student, seed=42, games=16, collector=teacher, data_index=index,
                offline_dirs=dirs, snapshot=snapshots[::-1], targets=32)


@pytest.mark.parametrize("student", ["B", "lexquery"])
def test_complete_single_epoch(tmp_path, monkeypatch, catalog, student):
    args = write_run(tmp_path, monkeypatch, student)
    result = audit(**args)
    assert [r["step"] for r in result["stages"]] == [1, 3, 4]
    assert result["stages"][-1]["search_policy_steps"] == 32
    assert str(tmp_path) not in json.dumps(result)
    assert audit(**(args | dict(snapshot=[])))["stages"] == result["stages"][-1:]
    for changes in (dict(seed=43), dict(targets=31), dict(offline_dirs=args["offline_dirs"][::-1]),
                    dict(snapshot=args["snapshot"] * 2), dict(student="B" if student == "lexquery" else "lexquery")):
        with pytest.raises(ValueError):
            audit(**(args | changes))


def test_reject_wrong_snapshot_and_torn_run(tmp_path, monkeypatch, catalog):
    args = write_run(tmp_path, monkeypatch, "lexquery")
    snap, resume, final = args["snapshot"][0], tmp_path / "resume.pt", tmp_path / "final.pt"

    def reject(path, change, message):
        original = path.read_bytes()
        record = torch.load(path, weights_only=True)
        change(record)
        torch.save(record, path)
        with pytest.raises(ValueError, match=message):
            audit(**args)
        path.write_bytes(original)

    reject(snap, lambda r: r["history"][0].update(seconds=0), "metrics.jsonl")
    reject(snap, lambda r: r["state_dict"]["sem_emb"].zero_(), "sem_emb")
    reject(snap, lambda r: r["settings"].update(privileged_supervision=True), "recipe")
    reject(snap, lambda r: r["config"].update(public_history="turns"), "configuration")
    reject(snap, lambda r: r["optimizer"]["state"].clear(), "AdamW")
    reject(snap, lambda r: next(iter(r["optimizer"]["state"].values())).update(step=2), "AdamW")
    reject(snap, lambda r: r["optimizer"]["param_groups"][0].update(lr=.1), "learning rate")
    reject(resume, lambda r: r.update(train_totals=(32, 5.)), "train_totals")
    reject(resume, lambda r: r.update(cuda_rng=None), "cuda_rng")
    reject(resume, lambda r: r["state_dict"]["dense_mean"].fill_(1.), "dense_mean")
    reject(final, lambda r: r["state_dict"]["pol_head2.weight"].zero_(), "weights differ")
    metrics = tmp_path / "metrics.jsonl"
    metrics.write_text(metrics.read_text().replace('"seconds": 5.0', '"seconds": 6.0'))
    with pytest.raises(ValueError, match="metrics.jsonl"):
        audit(**args)
