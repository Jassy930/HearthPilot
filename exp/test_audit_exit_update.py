"""为两种亲本构造最小落盘记录，损坏单项检测。无前向、训练或 GPU 请求。"""

import json
import random
from types import SimpleNamespace

import pytest
import torch

from audit_distill import initial_student
from audit_exit_update import audit, RECIPE
from distill_data import data_files
from test_card_semantics import catalog
from test_distill_resume import tiny
from test_duel_external import deck, plan
from test_train_distill import VOCAB
import train_autostone as auto


def write_runs(root, monkeypatch, student):
    monkeypatch.setattr("deck_pool.decode_deck", deck)
    monkeypatch.setattr("train_distill.random_model", tiny)
    parent, teacher = root / "parent.pt", root / "teacher.pt"
    model = initial_student(student, 42, VOCAB)
    auto.save_checkpoint(parent, model, VOCAB, epoch=1, seed=42, step=22500, from_collector=False,
                         student="base" if student == "B" else "multideck")
    auto.save_checkpoint(teacher, tiny(5, 17), VOCAB)
    s0, s1, t1 = [root / name for name in ("s0", "s1", "t1")]
    parts = {}
    for folder, first, prior in ((s0, 100, parent), (s1, 228, parent), (t1, 228, teacher)):
        path = plan(folder, first, {"A": "abcde", "B": "fghij"})
        path.write_text(json.dumps(dict(json.loads(path.read_text()), Pairs=[[0, 1]] * 128)))
        (folder / "collector.pt").symlink_to(prior)
        parts[folder] = []
        with (folder / "rollout-0.jsonl").open("wb") as stream:
            for seed in range(first, first + 128):
                for seat in (1, 2):
                    n = 2 if folder == t1 else 1
                    parts[folder].append((seed, stream.tell(), n))
                    steps = [dict(Actions=[0, 1], Seat=2, SearchVisits=[8, 8])] * n
                    steps.append(dict(Actions=[0, 1], Seat=1, SearchVisits=[0, 0]))
                    row = dict(GroupId=0, Seat=seat, Primary="A", Opponent="B", Seed=seed, Winner=1, Steps=steps)
                    stream.write((json.dumps(row) + "\n").encode())

    result = dict(student=student, parent=parent, teacher=teacher, s0=s0, s1=s1, t1=t1)
    for key, other in (("self", s1), ("mixed", t1)):
        run, index = root / key, root / (key + ".pt")
        result[key + "_run"], result[key + "_index"] = run, index
        dirs = [s0, other]
        pairs = [(s0, parent), (other, teacher)] if other == t1 else []
        opts = SimpleNamespace(**RECIPE, init=parent, data_index=index, holdout_seeds=None,
                               expand_vocab_embeddings=None, offline_pairs=pairs, offline_dirs=[] if pairs else dirs)
        splits, counts = [[], [], []], []
        for i, folder in enumerate(dirs):
            for seed, offset, n in parts[folder]:
                splits[int(seed % 10 == 0)].append((i, offset, seed))
                if seed % 10:
                    counts.append(n)
        source = dict(files=data_files(dirs)[1], held=[], dense_dim=128, mask_hand_age=True, eot=(True, 3))
        torch.save(dict(source=source, splits=splits), index)
        settings = auto.offline_resume_settings(opts, pairs or [(d, None) for d in dirs])
        ids = list(range(460))
        random.Random(42).shuffle(ids)
        updates = []
        for batch in auto.batches(ids, 4):
            n = sum(counts[i] for i in batch)
            updates.append(dict(policy_steps=n, search_policy_steps=n, search_policy_losing_steps=n,
                                priv_vf_loss=0., bc_aux_loss=0., kl_bc=.01, kl_self=.01, target_kl=.25))
        opt = auto.online_optimizer(model, 3e-6)
        weight = model.pol_head2.weight
        opt.state[weight] = dict(step=torch.tensor(115.), exp_avg=torch.zeros_like(weight),
                                 exp_avg_sq=torch.ones_like(weight))
        with torch.no_grad():
            weight.add_(.01)
        auto.save_checkpoint(run / "resume.pt", model, VOCAB, epoch=1, ids=ids, updates=updates, settings=settings,
                             optimizer=opt.state_dict(), rng=torch.get_rng_state(), cuda_rng=torch.arange(16, dtype=torch.uint8))
        auto.save_checkpoint(run / "final.pt", model, VOCAB, epoch=1)
        row = dict(epoch=1, lr=3e-6, train_games=460, val_games=52, mask_hand_age=True,
                   search_policy_steps=sum(counts), target_kl=.25)
        (run / "exit-log.jsonl").write_text(json.dumps(row) + "\n")
    return result


@pytest.mark.parametrize("student", ["B", "lexquery"])
def test_check_both_sources(tmp_path, monkeypatch, catalog, student):
    args = write_runs(tmp_path, monkeypatch, student)
    result = audit(**args)
    assert result["self"]["search_policy_steps"] == 460
    assert result["mixed"]["search_policy_steps"] == 690
    assert result["mixed"]["val_search_steps"] == 78
    assert str(tmp_path) not in json.dumps(result)


def test_reject_wrong_sources_updates_and_outputs(tmp_path, monkeypatch, catalog):
    args = write_runs(tmp_path, monkeypatch, "B")
    resume = args["mixed_run"] / "resume.pt"

    def reject(path, change, reason):
        original = path.read_bytes()
        record = torch.load(path, weights_only=True)
        change(record)
        torch.save(record, path)
        with pytest.raises(ValueError, match=reason):
            audit(**args)
        path.write_bytes(original)

    def wrong_option(**opts):
        def edit(saved):
            settings = json.loads(saved["settings"])
            settings["options"].update(opts)
            saved["settings"] = json.dumps(settings)
        return edit

    reject(resume, wrong_option(offline_pairs=[[str(args[d]), str(args["parent"])] for d in ("s0", "t1")]), "offline_pairs")
    reject(resume, wrong_option(aux_weight=.1), "aux_weight")
    reject(resume, wrong_option(anchor=str(args["teacher"])), "anchor")
    reject(resume, lambda r: r["updates"][0].update(search_policy_losing_steps=0), "per-batch")
    reject(resume, lambda r: r["ids"].reverse(), "order")
    reject(resume, lambda r: r["state_dict"]["dense_mean"].fill_(7.), "dense_mean")
    reject(args["self_run"] / "final.pt", lambda r: r["state_dict"]["pol_head2.weight"].zero_(), "weights differ")
    reject(args["mixed_index"], lambda r: r["splits"][0].reverse(), "physical index")
    (args["t1"] / "plan.json").write_text((args["s0"] / "plan.json").read_text())
    with pytest.raises(ValueError, match="S1/T1"):
        audit(**args)
