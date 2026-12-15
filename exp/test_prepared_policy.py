"""dyn1 只允许在旧方法、预处理方法和原始模型同形状逐位相等时导出。"""

import json
from unittest.mock import patch

import pytest
import torch

import export_native_policy as exporter
from multideck import public_summary
from test_distill_resume import tiny
from test_public_history import event
from test_train_distill import VOCAB, game
from test_v4 import DECKS, action_game, inputs_for
import train_autostone as auto


def package(tmp_path, model, **options):
    checkpoint = tmp_path / "model.pt"
    auto.save_checkpoint(checkpoint, model, VOCAB)
    shard = tmp_path / "rollout-0.jsonl"
    g = game()
    g["Steps"] *= 8
    shard.write_text(json.dumps(g))
    with patch.object(exporter, "load_decks", return_value=DECKS):
        exporter.export(checkpoint, shard, tmp_path, device="cpu", **options)
    files = {"prepared": "", "vocab.json": "", "preprocess": ""}
    net = torch.jit.load(str(tmp_path / "policy.pt"), _extra_files=files)
    return net, files


@pytest.mark.parametrize(("mode", "task", "head"), [
    ("counts", None, "flat"), ("public_counts", None, "query"), ("public_counts", "opponent-public", "flat"),
    ("recent", "horizon", "flat"), ("turns", "resources", "flat"), ("decay", "opponent-privileged", "flat")])
@torch.no_grad()
def test_prepared_export_preserves_exact_outputs_after_reload(tmp_path, mode, task, head):
    model = tiny(5, 42, True, action_head=head, public_history=mode, aux_task=task, mask_hand_age=True).eval()
    net, files = package(tmp_path, model, prepared=True)
    assert files["prepared"] == f"flat_v1 {mode}".encode()
    assert files["preprocess"].split()[1] == (b"deck_v1" if mode == "counts" else b"deck_v2")
    assert model.config.variants().items() <= json.loads(files["vocab.json"]).items()
    graph = str(net.prepared_policy.inlined_graph)
    assert "aten::argsort" not in graph and "aux_head" not in graph and "ev_meta" not in graph
    assert "duplicate_counts" not in str(net.prepared_values.inlined_graph)
    assert "duplicate_counts" not in str(net.inlined_graph)
    g = action_game()
    events = [event(k, i % 2, i // 10 + 1) for i in range(340) for k in (1, 12, 6 if i % 6 == 0 else 9)]
    g["EventsSeat1"] = events
    step = g["Steps"][0]
    step["State"]["Turn"] = 35
    for cursor, width in ((0, 1), (13, 8), (len(events), 256)):
        step["EventCursor"] = cursor
        batch = inputs_for(g, model.config)[0]
        order = torch.arange(width) % 6
        for k in ("act_info", "act_flags", "act_ids", "act_mask"):
            batch[k] = batch[k][:, order]
        if width > 1:
            batch["act_mask"][0, -1] = False
        with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
            expected = exporter.Policy(model)(batch)
        with torch.jit.optimized_execution(False):
            batch["start_memory"], batch["start_mask"] = net.encode_decks(batch.pop("start_cards"))
            policy, values = exporter.prepared_inputs(batch, mode)
            assert not any(k.startswith("ev_") for k in policy)
            assert not any(k.startswith("act_") or k == "duplicate_counts" for k in values)
            counts = policy["duplicate_counts"]
            assert counts.dtype == torch.float32 and counts.shape == (2, width)
            assert counts[~batch["act_mask"]].eq(1).all()
            if width == 8:
                assert counts[0].tolist() == [2, 1, 1, 1, 1, 1, 2, 1]
            if mode in ("counts", "public_counts"):
                assert "public_summary" not in values
            else:
                raw = values["public_summary"]
                assert raw.dtype == dict(recent=torch.int64, turns=torch.float32, decay=torch.float64)[mode]
                summary = public_summary(batch["ev_meta"], batch["ev_lengths"], mode)
                torch.testing.assert_close(raw if mode == "recent" else raw.float().log1p(), summary, rtol=0, atol=0)
            torch.testing.assert_close(net.prepared_policy(policy), expected, rtol=0, atol=0)
            torch.testing.assert_close(net.prepared_values(values), expected[:, :1], rtol=0, atol=0)
            # 普通入口不接受外部提供的捷径。
            batch["duplicate_counts"] = torch.zeros_like(counts)
            batch["public_summary"] = torch.zeros(2, 1)
            torch.testing.assert_close(net(batch), expected, rtol=0, atol=0)
            torch.testing.assert_close(net.values(batch), expected[:, :1], rtol=0, atol=0)


@pytest.mark.parametrize("case", ["default", "base", "hierarchical", "unknown"])
def test_ineligible_or_legacy_export_has_no_prepared_contract(tmp_path, case):
    head = {"base": "v3", "hierarchical": "hierarchical"}.get(case, "flat")
    model = tiny(5, 42, case != "base", action_head=head)
    if case == "unknown":
        model.unknown_card_id_start = 3
    net, files = package(tmp_path, model, **({} if case == "default" else {"prepared": True}))
    assert not files["prepared"]
    assert not hasattr(net, "prepared_policy") and not hasattr(net, "prepared_values")


@torch.no_grad()
def test_frozen_deck_reference_treats_new_cards_and_owners_as_padding(tmp_path):
    model = tiny(5, 42, True, action_head="query", public_history="recent").eval()
    model.unknown_card_id_start = 3
    net, _ = package(tmp_path, model)
    cards = torch.tensor([[[1, 2, 0, 1], [2, 1, 3, 2], [4, 1, 1, 3]]])
    padded = torch.tensor([[[1, 2, 0, 1], [2, 1, 0, 2], [0, 0, 0, 0]]])
    for encode in (model.encode_starting_decks, net.encode_decks):
        memory, mask = encode(cards)
        expected, valid = encode(padded)
        assert torch.equal(mask, valid)
        torch.testing.assert_close(memory[mask], expected[valid], rtol=0, atol=0)


def test_export_rejects_wrong_preparation_before_saving(tmp_path, monkeypatch):
    original = exporter.prepared_inputs

    def wrong(batch, mode):
        policy, values = original(batch, mode)
        policy["duplicate_counts"].add_(1)
        return policy, values

    monkeypatch.setattr(exporter, "prepared_inputs", wrong)
    with pytest.raises(AssertionError):
        package(tmp_path, tiny(5, 42, True, action_head="flat"), prepared=True)
    assert not (tmp_path / "policy.pt").exists()
