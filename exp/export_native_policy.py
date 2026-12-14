"""离线导出无历史策略网络及真实轨迹的对照数据，供 C++ 独立执行。"""
import argparse
import json
from pathlib import Path

import torch

from autostone_fast_inference import _serving_model, prepare_policy_rows
from train_autostone import encode_state, eot_mask_tag_ids, load_checkpoint, pack_states


class Policy(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, batch):
        out = self.model(batch)
        return torch.cat((out["value_logit"][:, None], out["policy_logits"]), dim=1)

    def values(self, batch):
        return self.model(batch)["value_logit"][:, None]


@torch.no_grad()
def export(checkpoint, rollout, out):
    model, vocab = load_checkpoint(checkpoint, "cuda")
    model.eval().requires_grad_(False)
    cfg = model.config
    if (cfg.history_mode != "none" or cfg.arch_version != 3 or not cfg.mask_eot_dead_features
            or cfg.eot_mask_version != 3 or (cfg.dense_dim, cfg.tok_attr_dim, cfg.max_comp) != (128, 44, 6)):
        raise ValueError("Expected no-history V3 with EOT mask v3 and V8.2 wire dimensions")
    # 只取当前视角公开的模型输入，不导出训练用的全知特征。
    sizes = (1, 8, 32, 128, 256, 512)
    rows = []
    with rollout.open(encoding="utf-8-sig") as f:
        for line in f:
            for step in json.loads(line)["Steps"]:
                if len(step["Actions"]) > 1:
                    rows.append(encode_state(step, vocab, config=cfg))
                if len(rows) == sizes[-1]:
                    break
            if len(rows) == sizes[-1]:
                break
    if len(rows) < 8:
        raise ValueError("Need at least eight decisions with multiple actions")
    global_ids, eot_ids = eot_mask_tag_ids(vocab, cfg)
    rows = prepare_policy_rows(rows, cfg, global_ids)
    serving, _ = _serving_model(model, "cuda")
    if serving is None:
        raise ValueError("Embedding table exceeds the fast serving limit")
    # 固定权重下，组件只依赖卡号和角色，动作未指向实体时的向量只依赖卡号。
    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        ids = torch.arange(model.card_delta.num_embeddings, device="cuda")
        roles = torch.arange(model.comp_role_emb.num_embeddings, device="cuda")
        components = serving.embed_components(ids[:, None], roles).flatten(0, 1).contiguous()
        pointers = serving.embed_pointer(ids).contiguous()
    serving.embed_components = lambda ids, role: torch.nn.functional.embedding(ids * roles.numel() + role, components)
    serving.embed_pointer = lambda ids: torch.nn.functional.embedding(ids, pointers)
    torch._C._jit_set_autocast_mode(False)
    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        example = (pack_states(rows[:8], "cuda", config=cfg),)
        trace = torch.jit.trace_module(Policy(serving).eval(), {"forward": example, "values": example},
                                       check_trace=False)
    trace = torch.jit.freeze(trace, preserved_attrs=["values"], optimize_numerics=False)
    out.mkdir(parents=True, exist_ok=True)
    for size in sizes:
        if size > len(rows):
            break
        batch = pack_states(rows[:size], "cuda", config=cfg)
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            expected = Policy(model)(batch)
        # JIT 的二次优化会改变多组件卡牌的 BF16 结果。C++ 回放也必须关闭。
        with torch.jit.optimized_execution(False):
            torch.testing.assert_close(trace(batch), expected, rtol=0, atol=0)
            torch.testing.assert_close(trace.values(batch), expected[:, :1], rtol=0, atol=0)
        torch.save({k: v.cpu() for k, v in dict(batch, expected=expected).items()}, out / f"batch-{size}.pt")
        print(f"batch={size} tokens={batch['tok_ids'].size(1)} actions={batch['act_info'].size(1)}")
    # 将协议和掩码与权重放在同一个文件，服务只声明已实现的推理接口。
    info = dict(vocab=vocab, arch_version=3, dense_dim=128, tok_attr_dim=44, max_comp=6,
                history_mode="none", static_weights=True, has_delta_head=False, has_clock_head=False)
    tags = [len(vocab), cfg.ev_type_vocab, len(global_ids), *sorted(global_ids), len(eot_ids), *sorted(eot_ids)]
    torch.jit.save(trace, str(out / "policy.pt"), _extra_files={
        "vocab.json": json.dumps(info), "eot_v3": " ".join(map(str, tags))})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("rollout", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    export(args.checkpoint, args.rollout, args.out)
