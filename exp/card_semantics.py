"""只从仓库冻结的公开卡表构造属性或英文效果词袋，不读取对局或预训练参数。"""

from collections import Counter
from dataclasses import replace
import json
import math
from pathlib import Path
import re

import torch
from torch.nn import functional as F

from build_v82_embeddings import clean_card_text


CATALOG = Path(__file__).resolve().parents[1] / "fasterstone/facts/violet-hold-2026-09.json"
# 生命、攻击、费用、耐久、职业、种族、类型、法术派系。忽略卡号、名称、来源和生成链。
TAGS = (45, 47, 48, 187, 199, 200, 202, 1635)


def features(card, mode):
    if mode == "stats":
        tags = dict(card["tags"])
        return Counter((k, tags[k]) for k in TAGS if k in tags)
    if mode == "lexical":
        text = clean_card_text(card.get("text") or "").lower()
        return Counter(re.findall(r"[a-z]+|[0-9]+", text))
    raise ValueError(f"Unknown card initialization {mode}")


def _catalog(mode):
    data = json.loads(CATALOG.read_text(encoding="utf-8"))
    cards = data["cards"] + data["overlay"]["cards"]
    docs = {c["id"]: features(c, mode) for c in cards if not c.get("snapshot")}
    return f'{data["meta"]}/{data["overlay"]["sourceBuild"]}/bag-v1', docs


def _mix(codes, vocab, mode, docs):
    # 在完整公开卡表上固定词典和文档频率，留出方案、采样器词表与对局频率均不参与拟合。
    df = Counter(word for doc in docs.values() for word in doc)
    columns = {word: i for i, word in enumerate(sorted(df))}
    rows, offsets, indices, weights = [], [], [], []
    for card, row in vocab.items():
        doc = docs.get(card)
        if not doc:
            continue
        rows.append(row)
        offsets.append(len(indices))
        for word, count in sorted(doc.items()):
            indices.append(columns[word])
            weights.append(count * (1 + math.log((1 + len(docs)) / (1 + df[word]))) if mode == "lexical" else 1.)
    if not rows:
        return 0
    # 固定投影不推进训练随机流。保留等权的独立身份码和每行原范数，避免同文本卡完全重合。
    basis = torch.randn(len(columns), codes.size(1), generator=torch.Generator().manual_seed(0))
    public = F.embedding_bag(torch.tensor(indices), basis, torch.tensor(offsets), mode="sum",
                             per_sample_weights=torch.tensor(weights))
    raw = codes[rows]
    mixed = F.normalize(raw) + F.normalize(public)
    codes[rows] = F.normalize(mixed) * raw.norm(dim=1, keepdim=True)
    return len(rows)


@torch.no_grad()
def initialize_cards(model, vocab, mode, seed):
    source, docs = _catalog(mode)
    if not _mix(model.sem_emb, vocab, mode, docs):
        raise ValueError("No card features for the supplied vocabulary")
    model.config = replace(model.config, card_init=mode, card_source=source, card_seed=seed)


@torch.no_grad()
def extend_checkpoint(checkpoint, out):
    """把同一公开卡表中缺失的所有卡号追加到独立副本，原模型及旧行不变。"""
    import train_autostone as auto

    saved = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    if "optimizer" in saved or saved.get("unknown_card_id_start") is not None:
        raise ValueError("Use a final student checkpoint without reference vocabulary masking")
    with torch.random.fork_rng(devices=[]):
        model, vocab = auto.load_checkpoint(checkpoint, "cpu")
        cfg = model.config
        if cfg.card_init is None:
            raise ValueError("Expected a stats or lexical student")
        source, docs = _catalog(cfg.card_init)
        added = sorted(docs.keys() - vocab.keys())
        if not added:
            raise ValueError("Vocabulary already covers the public catalog")
        if cfg.card_source != source:
            raise ValueError("Card feature source differs from training")
        # 词典、IDF 或投影发生变化时，版本名相同也不能混用两个坐标系。
        torch.random.default_generator.manual_seed(cfg.card_seed)
        raw = auto.AutoStoneNet(len(vocab) + 1, cfg).sem_emb
        raw[1:].normal_(std=cfg.sem_dim ** -.5)
        _mix(raw, vocab, cfg.card_init, docs)
        if not torch.equal(raw, model.sem_emb):
            raise ValueError("Cannot reproduce the original fixed public card vectors")
        codes = torch.empty(len(added), cfg.sem_dim).normal_(std=cfg.sem_dim ** -.5)
        mixed = _mix(codes, {card: i for i, card in enumerate(added)}, cfg.card_init, docs)
        _, expanded = auto.expand_model_vocab(model, vocab, dict(zip(added, codes.tolist())))
    saved["config"]["card_source"] = saved["card_source"] = f"{source}/append-v1/{len(vocab)}"
    saved.update(vocab=expanded, state_dict=model.state_dict())
    with out.open("xb") as f:
        torch.save(saved, f)
    return dict(original=len(vocab), added=len(added), with_features=mixed, random_only=len(added) - mixed,
                card_init=cfg.card_init, card_seed=cfg.card_seed, card_source=saved["card_source"])


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="为公开卡表初始化的学生生成独立扩词表检查点")
    parser.add_argument("checkpoint", type=Path, help="原始学生 final.pt")
    parser.add_argument("out", type=Path, help="新检查点文件，不覆盖已有文件")
    print(json.dumps(extend_checkpoint(**vars(parser.parse_args()))))
