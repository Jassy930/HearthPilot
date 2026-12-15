import json
import sys
from unittest.mock import patch

import pytest
import torch

from test_distill_resume import tiny
from test_train_distill import VOCAB, game
import train_autostone as auto
import train_distill as distill


@pytest.mark.parametrize("mode", [None, "attributes", "positions", "both"])
def test_only_scale_selected_student_weights_before_first_update(tmp_path, mode):
    deck = mode in ("attributes", "both")
    teacher = tiny(5, 31)
    auto.save_checkpoint(tmp_path / "teacher.pt", teacher, VOCAB)
    games = [dict(game(), Seed=i) for i in (1, 2, 10)]
    (tmp_path / "rollout-0.jsonl").write_text("".join(json.dumps(g) + "\n" for g in games))
    expected = tiny(5, 42, deck)
    auto.set_dense_stats(expected, games[:2])
    weights = expected.state_dict()
    if mode in ("attributes", "both"):
        weights["zone_attr_proj.weight"] *= 4
    if mode in ("positions", "both"):
        weights["slot_emb.weight"] *= .25
    update = distill.update

    def first(model, collector, *args):
        torch.testing.assert_close(model.state_dict(), weights, atol=0, rtol=0)
        torch.testing.assert_close(collector.state_dict(), teacher.state_dict(), atol=0, rtol=0)
        result = update(model, collector, *args)
        assert not torch.equal(model.pol_head2.weight, weights["pol_head2.weight"])
        assert all(p.grad is None for p in collector.parameters())
        return result

    def fit(out, variant, *options):
        argv = ["train_distill.py", "--student", "multideck" if deck else "base", "--mask-hand-age",
                "--collector", str(tmp_path / "teacher.pt"), "--batch-games", "1", "--offline-dirs", str(tmp_path),
                "--out", str(tmp_path / out), *options]
        if variant:
            argv.extend(("--token-init", variant))
        with (patch.object(sys, "argv", argv), patch.object(distill, "random_model", tiny),
              patch("multideck.load_decks", return_value={"mine": ((1, 1, 0, 1),)})):
            distill.main()

    with patch.object(distill, "update", first):
        fit("part", mode, "--max-updates", "1")
    with pytest.raises(ValueError, match="Resume requires"):
        fit("part", None if mode else "both", "--resume")
    fit("part", mode, "--resume")
    fit("full", mode)
    full, resumed = [torch.load(tmp_path / folder / "final.pt", weights_only=True) for folder in ("full", "part")]
    assert full.get("token_init") == resumed.get("token_init") == mode
    torch.testing.assert_close(resumed["state_dict"], full["state_dict"], atol=0, rtol=0)
    assert all(json.loads(row).get("token_init") == mode
               for row in (tmp_path / "part/metrics.jsonl").read_text().splitlines())


@pytest.mark.parametrize("options", [["--evaluate", "old"], ["--from-collector", "--student", "multideck"]])
def test_init_rejects_existing_weights(options):
    argv = ["train_distill.py", "--collector", "old", "--offline-dirs", ".", "--out", "out",
            "--token-init", "both", *options]
    with patch.object(sys, "argv", argv), pytest.raises(SystemExit, match="2"):
        distill.main()
