"""多牌组 V3 迁移的可选初始化。仅在组装新学生时调用一次。"""

import math

import torch


@torch.no_grad()
def initialize_deck_readout(model):
    """保留迁移模型初始输出，让两处读取牌表的投影首步就有输入。"""
    if not model.config.use_deck_context or model.history_norm.weight.count_nonzero():
        raise ValueError("Expected a fresh multi-deck V3 transfer")

    # 汇总行若全零，LayerNorm 反向会放大约 316 倍。用两个相反的分量给它单位方差，
    # 只屏蔽这两维，汇总仍为零，实际卡牌在其余维度保留内容。
    scale = math.sqrt(model.hist_bos.size(-1) / 2)
    model.hist_bos.zero_()
    model.hist_bos[..., 0] = scale
    model.hist_bos[..., 1] = -scale
    model.history_norm.weight[2:].fill_(1.)

    # 让牌表编码块从恒等映射开始。两个分支的零点都放在输出投影上。
    for block in model.history_blocks:
        for layer in (block.attn.out, block.ffn[-1]):
            layer.weight.zero_()
            layer.bias.zero_()
    for block in model.state_blocks:
        block.cross.out.weight.zero_()
