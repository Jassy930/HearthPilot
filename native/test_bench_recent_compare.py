"""用合成计数核验近期历史服务的同批对照，不运行模型。"""
import unittest

from bench_recent_compare import CASES, check


def sample(arm, skip=0):
    data = dict(reference="external", training_only=True, games=[[111, 1]], warmup=12, repeat=100,
                requested_deck_prep=not arm.startswith("raw"), requested_deck_graphs=False,
                metadata=dict(use_deck_context=True, mask_hand_age=True, history_mode="public",
                              public_history="recent", prepared="flat_v1 recent", action_head="query"),
                batch_drift=[{} for _ in CASES], cases=[])
    log = []
    if data["requested_deck_prep"]:
        log.append("Deck preparation flat_v1 recent")
    if arm.startswith("recent"):
        log.append("Recent graph enabled")
    rows = calls = captured = replayed = 0

    def stats():
        if data["requested_deck_prep"]:
            log.append(f"Deck prepared rows={rows}")
        if arm.startswith("recent"):
            log.append(f"Recent graph calls={calls} captured={captured} replayed={replayed}")

    for kind, n in CASES:
        data["cases"].append(dict(kind=kind, size=n, bytes=[], unique_rows=[], unique_starting=[],
                                  unique_remaining=[], inputs=[dict(samples=50, wire_widths={}, actions=1)]*2,
                                  measured=dict(rows=100*n, batches=100, fallback=100*n, graphs=0, ties=0)))
        for i, k in enumerate((12, 100)):
            if skip != n:
                rows += k * n
                if n <= 32:
                    calls += k
                    captured += i == 0
                    replayed += k if i else k-5
            stats()
    rows += 3072
    calls += 592
    replayed += 592
    stats()
    return data, "\n".join(log)


class TestCompare(unittest.TestCase):
    def test_coverage(self):
        raw, prep, split = [check(arm, *sample(arm)) for arm in ("raw1", "prep1", "recent2")]
        self.assertEqual(raw[0], prep[0])
        self.assertEqual(prep, split)
        self.assertEqual(sum(raw[1]), 0)
        self.assertEqual(sum(prep[1]), 85000)
        self.assertEqual(check("recent1", *sample("recent1", skip=128))[1][3], 0)

    def test_reject(self):
        data, log = sample("recent2")
        for bad in (log.replace("enabled", "off"), log.replace("1264", "1263"),
                    log.replace("replayed=7\n", "replayed=0\n"), log.replace("rows=12\n", "rows=13\n")):
            with self.assertRaises(ValueError):
                check("recent2", data, bad)
        for changes in (dict(reference="self"), dict(training_only=False), dict(games=[[100, 1]]),
                        dict(requested_deck_prep=False), dict(cases=data["cases"][:-1])):
            with self.assertRaises(ValueError):
                check("recent2", data | changes, log)
