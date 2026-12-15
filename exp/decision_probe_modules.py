"""在普通验证集上固定搜索目标，逐项关闭 readquery 的公开输入或读出。"""

import argparse
from collections import defaultdict
from copy import copy
from dataclasses import replace
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch

from action_heads import action_groups, split_duplicates
import decision_probe as probe
from decision_probe_causality import check_cursors
from decision_probe_transfer import aligned_inputs
from deck_pool import read_holdout
from distill_curve import read_run
from distill_data import data_files, file_stamp
from distill_probe import divergence, value_metrics
from eval_opponent import paired_gain
import train_autostone as auto
from transfer_deck_init import initialize_deck_readout
from transfer_v4 import expand_to_m, initialize


def same_features(left, right):
    return (left.unknown_card_id_start == right.unknown_card_id_start
            and all(torch.equal(getattr(left, k), getattr(right, k)) for k in ("dense_mean", "dense_std", "sem_emb")))


def initial_model(path, seed, final, vocab, *, center_main_role=False):
    net = initialize(path, vocab, seed, True, action_head="query", public_history="recent")
    initialize_deck_readout(net, center_main_role=center_main_role)
    if final.config.v4_size == "m":
        expand_to_m(net)
    if net.config != final.config or not same_features(net, final):
        raise ValueError("Different transfer configuration, normalization or fixed card vectors")
    return net.eval()


def variants(model):
    # 只替换副本的只读配置，不改共享参数。flat 保留乘积交互和 D2 重复动作平分。
    def view(**fields):
        net = copy(model)
        net.config = replace(model.config, **fields)
        return net

    return dict(full=model, empty_start=model, empty_remaining=model, empty_prefix=model,
                no_recent=view(public_history="public_counts"), no_query=view(action_head="flat"),
                v3_path=view(use_deck_context=False, public_history="counts", action_head="v3"))


def inputs_for(name, batch):
    fields = {"empty_start": ("start_cards",), "empty_remaining": ("deck", "deck_counts"),
              "empty_prefix": ("event_counts", "ev_lengths", "ev_meta")}.get(name)
    return {**batch, **{k: torch.zeros_like(batch[k]) for k in fields}} if fields else batch


def masked_main_inputs(model, batch):
    inputs = batch.copy()
    cards = inputs.pop("start_cards")
    # 直接改卡号会移除有效行。只在静态副本查向量时遮住普通主牌，角色 1 的所属卡本来就是 0。
    main = cards[..., 3].eq(1)
    encoder = copy(model)
    encoder.embed_card = lambda ids: model.embed_card(ids.masked_fill(main, 0))
    inputs["start_memory"], inputs["start_mask"] = encoder.encode_starting_decks(cards)
    return inputs


class ModuleProbe:
    def __init__(self, models, device="cpu", *, mask_main_embeddings=False):
        self.spec = models["full"]
        model, vocab, _ = self.spec
        c = model.config
        if (c.action_head, c.public_history, c.resource_encoder, c.aux_task) != ("query", "recent", "mean", None):
            raise ValueError("Expected readquery with recent history and mean OwnDeck")
        for name, (net, ids, _) in models.items():
            if name != "full" and (ids != vocab or net.config.use_deck_context):
                raise ValueError("Expected V3 controls with the same vocabulary")
        if "base" in models:
            base = models["base"][0]
            if base.config.action_head != "v3" or not same_features(model, base):
                raise ValueError("Expected t-base with the original V3 action head and matching preprocessing")
        probe.prepare_public_models(models, device)
        self.nets = variants(model)
        if mask_main_embeddings:
            self.nets["no_main_embeddings"] = model
        self.nets.update({name: spec[0] for name, spec in models.items() if name != "full"})
        self.device = device
        self.args = SimpleNamespace(in_turn_vf_weight=.25, turn0_weight=1.5, gumbel_cvisit=10.,
                                    gumbel_cscale=.5, q_norm="none", q_norm_eps=.01)
        self.seeds = set()
        self.games = self.timed_states = self.duplicate_rows = 0
        self.seconds = defaultdict(float)
        self.rows = defaultdict(list)

    @torch.inference_mode()
    def add(self, game):
        check_cursors(game)
        batch, labels = aligned_inputs(game, self.spec, self.args, None)
        shared = probe.model_inputs(batch, self.device)
        outputs = {}
        for name, net in self.nets.items():
            inputs = inputs_for(name, shared)
            if self.device == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            if name == "no_main_embeddings":
                inputs = masked_main_inputs(net, inputs)
            outputs[name] = probe.predict(net, inputs)
            if self.games:
                self.seconds[name] += time.perf_counter() - start
        if self.games:
            self.timed_states += len(labels["kind"])
        self.seeds.add(game["Seed"])
        self.games += 1
        self.rows["kind"].append(labels["kind"])
        self.rows["outcome"].append(labels["outcome"])
        for name, out in outputs.items():
            self.rows[name, "value"].append(out["value_logit"])

        select = labels["has_search_q"]
        rows = labels["policy_rows"][select]
        if not len(rows):
            return
        target = auto.search_policy_target(outputs["collector"], batch, labels, select, self.args).double()
        target /= target.sum(-1, keepdim=True)
        mask = batch["act_mask"][rows]
        logits = {k: out["policy_logits"][rows] for k, out in outputs.items()}
        # 同一主干额外只做 D2 平分，分开量化结构变化与训练所得的残差。
        ids = self.nets["full"]._map_unknown_card_ids(shared["act_ids"])
        groups = action_groups(shared["act_info"], ids, shared["act_flags"])
        # 平分时的 log 在原设备上计算，避免 CPU/CUDA 舍入差异被记入读出增量。
        raw = outputs["v3_path"]["policy_logits"].to(self.device)
        logits["v3_split"] = split_duplicates(raw, groups, shared["act_mask"]).cpu()[rows]
        self.duplicate_rows += int((logits["v3_split"] != logits["v3_path"]).any(1).sum())
        self.rows["seed"].append(torch.full_like(rows, game["Seed"]))
        self.rows["best"].append(target.argmax(1))
        full = logits["full"].double().softmax(-1)
        for name, scores in logits.items():
            if not torch.isfinite(scores[mask]).all() or not torch.isneginf(scores[~mask]).all():
                raise ValueError(f"{name}: invalid legal logits or padding")
            p = scores.double().softmax(-1)
            self.rows[name, "top"].append(p.argmax(1))
            self.rows[name, "kl"].append(divergence(target, p).sum(1))
            self.rows[name, "from_full"].append(divergence(full, p).sum(1))

    def report(self):
        if not self.rows["seed"]:
            raise ValueError("No visited multi-action policy targets")
        data = {k: torch.cat(v).numpy() for k, v in self.rows.items()}
        seeds, cluster = np.unique(data["seed"], return_inverse=True)
        best, ref = data["best"], data["full", "top"]
        result = {}

        def delta(left, right):
            return paired_gain(data[left, "kl"] - data[right, "kl"], cluster)

        for name in (*self.nets, "v3_split"):
            top = data[name, "top"]
            hit = (top == best).astype(float) - (ref == best)
            part = dict(kl=float(data[name, "kl"].mean()), delta_kl=delta(name, "full"),
                        kl_from_full=float(data[name, "from_full"].mean()), flips=int((top != ref).sum()),
                        flip_rate=paired_gain(top != ref, cluster), top1=float((top == best).mean()),
                        delta_top1=paired_gain(hit, cluster),
                        gained=int((hit > 0).sum()), lost=int((hit < 0).sum()))
            part["values"] = {}
            for i, phase in ((1, "eot"), (2, "opening")):
                use = data["kind"] == i
                values = data["v3_path" if name == "v3_split" else name, "value"][use]
                metrics = value_metrics(data["outcome"][use], values)
                if len(values):
                    p = torch.from_numpy(values).double().sigmoid()
                    ref_p = torch.from_numpy(data["full", "value"][use]).double().sigmoid()
                    metrics["mean_abs_dp"] = float((p - ref_p).abs().mean())
                if metrics.get("auc") is not None:
                    baseline = metrics if name == "full" else result["full"]["values"][phase]
                    metrics["delta_auc"] = metrics["auc"] - baseline["auc"]
                part["values"][phase] = metrics
            if name in self.seconds:
                part["forward_us_per_state"] = 1e6 * self.seconds[name] / self.timed_states
            result[name] = part
        if "no_main_embeddings" in self.nets:
            result["empty_start"]["delta_kl_vs_no_main_embeddings"] = delta("empty_start", "no_main_embeddings")
        path = dict(learned=delta("full", "v3_split"), duplicate_split=delta("v3_split", "v3_path"))
        if "base" in self.nets:
            path.update(backbone=delta("v3_path", "base"), total=delta("full", "base"))
        return dict(games=self.games, seeds=len(self.seeds), policy_seeds=len(seeds), rows=len(best),
                    duplicate_rows=self.duplicate_rows, states=len(data["kind"]), timed_states=self.timed_states,
                    v4_size=self.spec[0].config.v4_size, mask_hand_age=True, cases=result, path_delta_kl=path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline-dirs", type=Path, nargs="+", required=True)
    parser.add_argument("--data-index", type=Path, required=True)
    parser.add_argument("--holdout-seeds", type=Path, help="训练时的留出文件，仅排除，不读留出局")
    parser.add_argument("--per-dir", type=int, help="每目录取前 N 个普通验证种子的两座，默认全部")
    parser.add_argument("--collector", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True, help="readquery 训练目录，核对 final.pt 和 resume.pt")
    parser.add_argument("--mask-main-embeddings", action="store_true", help="额外遮蔽起始牌表中普通主牌的卡向量，保留数量与掩码")
    compare = parser.add_mutually_exclusive_group()
    compare.add_argument("--initial-from", type=Path, help="改测训练前初值，传本次 --init-v3 的原始权重")
    compare.add_argument("--base-run", type=Path, help="同预算 V3 迁移蒸馏 t-base 的训练目录")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args(argv)
    if args.per_dir is not None and args.per_dir < 1:
        parser.error("Expected positive --per-dir")
    start = time.perf_counter()
    settings, history = read_run(args.run, final_key="deck_readout_init")
    source = settings["source"]
    if (not settings.get("from_v3") or not settings.get("deck_readout_init") or not source.get("mask_hand_age")
            or settings["collector"] != file_stamp(args.collector)
            or source["files"] != data_files(args.offline_dirs)[1]
            or source["held"] != sorted(read_holdout(args.holdout_seeds))):
        raise ValueError("Expected matching readquery training data, collector and holdout")
    args.defer_holdout = bool(args.holdout_seeds)
    args.model = [f"full={args.run / 'final.pt'}", f"collector={args.collector}"]
    if args.initial_from and file_stamp(args.initial_from) != settings["initial_weights"]:
        raise ValueError("Different V3 initialization")
    if args.base_run:
        base, other = read_run(args.base_run, final_key="from_v3")
        common = ("initial_weights", "from_v3", "source", "collector", "seed", "epochs", "batch_games",
                  "lr", "no_dropout", "bf16", "device", "search_change_weight", "single_win_odds")
        if (base["student"] != "base" or any(settings.get(k) != base.get(k) for k in common)
                or other[-1]["search_policy_steps"] != history[-1]["search_policy_steps"]):
            raise ValueError("Expected matched V3 distillation")
        args.model.append(f"base={args.base_run / 'final.pt'}")

    center = settings.get("center_main_role", False)

    def create(models, _):
        if args.initial_from:
            final, vocab, tokens = models["full"]
            net = initial_model(args.initial_from, settings["seed"], final, vocab, center_main_role=center)
            models["full"] = net, vocab, tokens
        return ModuleProbe(models, args.device, mask_main_embeddings=args.mask_main_embeddings)

    result = probe.run(args, create)
    if center:
        result["center_main_role"] = True
    result.update(device=args.device, seed=settings["seed"], step=0 if args.initial_from else history[-1]["step"],
                  lr=settings["lr"], branch_lr_scale=settings.get("branch_lr_scale", 1),
                  holdout_excluded=len(source["held"]), wall_seconds=time.perf_counter() - start)
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
