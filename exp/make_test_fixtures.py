"""在隔离的测试副本中生成旧对手和双层搜索的最小夹具。"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import train_meta_net as meta
import train_meta_transformer as transformer
import train_unistone as uni


def make_fixtures(runs: Path):
    runs.mkdir()
    net = runs / "p3702-net-v5-full"
    tf = runs / "p3702-tf-v5-full"
    stone = runs / "v63-unistone-g4"
    plans = runs / "v97-two-layer"
    for directory in (net, tf, stone, plans):
        directory.mkdir()

    vocab = {"<UNK>": 0, "CS2_182": 1, "CS2_172": 2, "CATA_565": 3, "BE_287": 4}
    for seed in range(3):
        torch.manual_seed(seed)
        model = meta.MetaSearchNet(len(vocab), emb_dim=8, h1=16, h2=8, h_attr_dim=8,
                                   b_attr_dim=14, use_effects=True)
        meta.export_model(model, vocab, np.zeros(64), np.ones(64), net / f"meta-s{seed}.json")
        model = transformer.MetaTransformer(len(vocab), emb_dim=8, d_model=16, n_heads=2,
                                            ffn_dim=16, n_layers=1, h_attr_dim=9,
                                            b_attr_dim=14, use_effects=True)
        transformer.export_transformer(model, vocab, np.zeros(67), np.ones(67), 1, 0,
                                       tf / f"tf-s{seed}.json")
        model = uni.UniStoneNet(len(vocab), emb_dim=8, d_model=16, n_heads=2, ffn_dim=16,
                                layers=1, fast_h1=16, fast_h2=8, policy_hidden=8)
        uni.export_model(model, vocab, np.zeros(99), np.ones(99), 1, 0, stone / f"unistone-s{seed}.json")

    common = {
        "role_switch": {}, "must_kill_threats": [{"card_id": "BE_055", "bonus": 0.2}],
        "avoid_blunder_cards": [], "board_control_bias": 0.2, "face_push_bias": 0.0,
        "hero_power_float_penalty": 0.2,
    }
    setup = {"card_id": "CATA_565", "bonus": 0.85, "min_max_mana": 1, "max_max_mana": 10,
             "require_safe": True, "protect_in_top_m": True}
    book = {
        "schema_version": 1,
        "global_must_kill_threats": [{"card_id": "JAIL_880", "bonus": 0.2}],
        "decks": {
            "吉兆萨": {**common, "default_role": "control", "setup_cards": [setup]},
            "海盗战": {**common, "default_role": "beatdown", "setup_cards": []},
        },
    }
    (plans / "deck_plans_top10.json").write_text(json.dumps(book), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, help="测试副本下尚不存在的 exp/runs 目录")
    args = parser.parse_args()
    if args.runs.exists():
        parser.error(f"拒绝覆盖已有目录 {args.runs}")
    make_fixtures(args.runs)
