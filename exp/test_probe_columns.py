"""用同一次合成前向对照原来的逐局张量拼接和连续列。"""

from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from decision_probe_modules import ModuleProbe
from distill_probe import DistillProbe, actor_strata
from distill_repeats import RepeatProbe
from probe_columns import MetricColumn
from test_decision_probe_modules import game
from test_distill_resume import tiny
from test_train_distill import VOCAB
import v4_table


def test_column_copies_only_the_strided_values_and_reads_without_copying():
    values = torch.tensor([[1., 9., 9.], [1. + 2.**-45, 9., 9.]], dtype=torch.double)
    col = MetricColumn()
    col.append(values[:, 0])
    values.fill_(0)
    col.append(values[:1, 0])
    actual = col.numpy()
    assert actual.tolist() == [1., 1. + 2.**-45, 0.]
    assert actual.nbytes == len(col.data) == 24 and np.shares_memory(actual, col.numpy())
    with pytest.raises(ValueError, match="dtype"):
        col.append(torch.zeros(1, dtype=torch.float32))
    with pytest.raises(ValueError, match="one-dimensional"):
        col.append(values)


def test_actor_strata_use_distinct_deck_names_and_preserve_original_masks():
    names = ["流派甲 #1", "流派甲 #2", "Longer name #3", "unclassified", "Never played"]
    classes = ["MAGE", "MAGE", "ROGUE", "unclassified", "PRIEST"]
    pool = {key: SimpleNamespace(hero_class=cls) for key, cls in zip(names, classes, strict=True)}
    actors = [names[i] for i in (2, 2, 0, 3, 1, 0, 2)]
    expected = {}
    for field, items in (("class", [pool[a].hero_class for a in actors]),
                         ("archetype", [a.rsplit(" #", 1)[0] for a in actors])):
        codes = np.asarray(items)
        expected.update({f"{field}_{s}": (codes == s).tolist() for s in np.unique(codes) if s != "unclassified"})
    reads = []

    class Observed(dict):
        def __getitem__(self, name):
            reads.append(name)
            return super().__getitem__(name)

    actual = [(key, mask.tolist()) for key, mask in actor_strata(actors, Observed(pool))]
    assert actual == list(expected.items())
    assert reads == list(dict.fromkeys(actors))


def test_reports_and_paired_intervals_match_original_concatenation(monkeypatch):
    chunks = defaultdict(list)
    append = MetricColumn.append

    def capture(column, tensor):
        chunks[column].append(tensor)
        append(column, tensor)

    monkeypatch.setattr(MetricColumn, "append", capture)

    def model(seed, head="v3"):
        return tiny(5, seed, mask_hand_age=True, action_head=head).eval(), VOCAB, {}

    pool = {"Test #1": SimpleNamespace(hero_class="MAGE"), "Test #2": SimpleNamespace(hero_class="ROGUE")}
    models = dict(collector=model(41), base=model(42), full=model(42, "flat"))
    repeat = dict(models, second=model(43), other=model(43, "flat"))
    probes = [
        DistillProbe(models, pool, single_win_pair=("base", "full")),
        ModuleProbe(models),
        RepeatProbe(repeat, pool, {42: ("base", "full"), 43: ("second", "other")}, "cpu"),
    ]
    for i, winner in enumerate((1, 2, 0, 1)):
        g = dict(game(), Seed=10 + 10 * (i // 2), Seat=1 + i % 2, Winner=winner,
                 Primary="Test #1", Opponent="Test #2")
        if i == 0:
            for key in ("Actions", "SearchQ", "SearchVisits"):
                g["Steps"][0][key] *= 3
        if i == 1:
            g["Turn0Samples"].append(dict(g["Turn0Samples"][0], Seat=2))
        if i == 3:
            for step in g["Steps"]:
                step["SearchVisits"] = [0] * len(step["Actions"])
        for probe in probes:
            probe.add(g)

    reports = [probe.report() for probe in probes]
    flat = reports[0]["models"]["full"]
    assert reports[0]["rows"] == 6 and flat["segments"]["actions_8_plus"]["rows"] == 1
    assert flat["segments"]["archetype_Test"]["rows"] == 6
    assert flat["delta_kl_vs_base"]["ci95"] is not None
    assert probes[2].values["seed"].numpy().tolist() == [10] * 13 + [20] * 12
    assert reports[2]["eot"]["rows"] == 4 and reports[2]["kl"]["validation_seeds"] == 2
    for column, parts in chunks.items():
        expected = torch.cat(parts).numpy()
        assert column.numpy().dtype == expected.dtype and column.numpy().tobytes() == expected.tobytes()
    monkeypatch.setattr(MetricColumn, "numpy", lambda column: torch.cat(chunks[column]).numpy())
    assert [probe.report() for probe in probes] == reports
    assert list(v4_table.rows(dict(validation=probes[0].report()))) == list(v4_table.rows(dict(validation=reports[0])))
