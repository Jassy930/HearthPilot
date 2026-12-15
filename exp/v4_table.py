"""把 distill_probe 的逐模型结果转为可复核的 V4 对照表。"""

import argparse
import csv
import json
import math
from pathlib import Path
import sys


POLICY = ("kl", "top1", "top3", "type", "source", "target", "branch")
ACTIONS = ("actions_2", "actions_3_7", "actions_8_plus")
DECK = ("deck_0_5", "deck_6_15", "deck_16_plus")


def rows(report, segmented=False):
    for split, data in report.items():
        if not data["mask_hand_age"] or data["games"] != 2 * data["seeds"]:
            raise ValueError(f"{split}: expected masked hand age and two seats per seed")
        for model, m in data["models"].items():
            key = dict(split=split, model=model)
            if not math.isclose(sum(m[x] for x in POLICY[3:]), m["kl"], abs_tol=1e-10):
                raise ValueError(f"{key}: policy KL decomposition mismatch")
            segments = m["segments"]
            for partition in (ACTIONS, DECK):
                parts = [segments[k] for k in partition if k in segments]
                if (sum(p["rows"] for p in parts) != data["rows"] or
                        not math.isclose(sum(p["contribution"] for p in parts), m["kl"], abs_tol=1e-10)):
                    raise ValueError(f"{key}: incomplete partition {partition}")
            if segmented:
                for name, part in sorted(segments.items()):
                    yield dict(**key, segment=name, **part)
                continue
            row = dict(**key, **{k: data[k] for k in ("games", "seeds", "rows")}, **m["parameters"])
            row.update({k: m[k] for k in POLICY})
            for name in ACTIONS + DECK:
                part = segments.get(name, {"rows": 0, "contribution": 0.})
                for k in ("rows", "kl", "contribution"):
                    row[f"{name}_{k}"] = part.get(k)
            for name in ("opening", "decision", "eot"):
                for k in ("rows", "decisive", "auc", "brier", "log_loss", "ece"):
                    row[f"{name}_{k}"] = m["values"][name].get(k)
            row.update(reference=None, delta=None, ci95_low=None, ci95_high=None)
            for k, diff in m.items():
                if k.startswith("delta_kl_vs_"):
                    ref = k.removeprefix("delta_kl_vs_")
                    if not math.isclose(diff["mean"], m["kl"] - data["models"][ref]["kl"], abs_tol=1e-10):
                        raise ValueError(f"{key}: wrong paired KL reference")
                    lo, hi = diff["ci95"] or (None, None)
                    row.update(reference=ref, delta=diff["mean"], ci95_low=lo, ci95_high=hi)
            yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", type=Path)
    parser.add_argument("--segments", action="store_true", help="按职业、流派、动作数、资源和动作类型输出")
    args = parser.parse_args()
    table = list(rows(json.loads(args.probe.read_text(encoding="utf-8")), args.segments))
    if not table:
        parser.error("Empty probe")
    writer = csv.DictWriter(sys.stdout, fieldnames=table[0], lineterminator="\n")
    writer.writeheader()
    for row in table:
        writer.writerow({k: round(v, 8) if isinstance(v, float) else v for k, v in row.items()})
