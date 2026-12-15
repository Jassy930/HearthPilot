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


@torch.no_grad()
def initialize_cards(model, vocab, mode, seed):
    data = json.loads(CATALOG.read_text(encoding="utf-8"))
    cards = data["cards"] + data["overlay"]["cards"]
    docs = {c["id"]: features(c, mode) for c in cards if not c.get("snapshot")}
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
        raise ValueError("No card features for the supplied vocabulary")
    # 固定投影不推进训练随机流。保留等权的独立身份码和每行原范数，避免同文本卡完全重合。
    codes = model.sem_emb
    basis = torch.randn(len(columns), codes.size(1), generator=torch.Generator().manual_seed(0))
    public = F.embedding_bag(torch.tensor(indices), basis, torch.tensor(offsets), mode="sum",
                             per_sample_weights=torch.tensor(weights))
    raw = codes[rows]
    mixed = F.normalize(raw) + F.normalize(public)
    codes[rows] = F.normalize(mixed) * raw.norm(dim=1, keepdim=True)
    source = f'{data["meta"]}/{data["overlay"]["sourceBuild"]}/bag-v1'
    model.config = replace(model.config, card_init=mode, card_source=source, card_seed=seed)
