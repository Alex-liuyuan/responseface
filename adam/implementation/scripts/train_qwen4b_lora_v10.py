"""Two-phase multi-task LoRA v10 training for Qwen3.5-4B ADMA multimodal controller.

Fixes the GoldRecord option-key extraction bug from v9 (now verified via paper.score)
and uses a clean two-phase schedule on the strictly zero-overlap train_pool (949):
  - Phase 1 (2 epochs): Multimodal P1 error verifier BCE (949) + TRUE independent MC CE (828)
  - Phase 2 (2 epochs, cosine lower LR): Execution-verified SFT (234 winners) + DPO (230 pairs)
    with inference-aligned competing_info from Phase-1 LoRA + Verifier/MC replay.
  - Strictly out-of-sample 5-fold OOF calibration on disjoint cal_ver (119) for both
    suspicion_model and router_weights. Zero overlap with w24c12, dev48, development_panel(114).
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
import re
import time

import numpy as np
import torch
import torch.nn.functional as F

from central.qwen4b_controller import (
    FrozenQwen4B,
    Qwen4BMultimodalController,
    _candidate_arithmetic_flags,
    build_directive_messages,
    suspicion_feature_vector,
)
from core.ledger import immutable, load
from core.legacy import modules
from scripts import run_paper_adma as paper
from scripts.data import convert
from training_inputs import build_lookup


def strip_prefix(instr: str) -> str:
    return re.sub(r"^[PEC]\d+\s*:\s*", "", str(instr or "").strip()).strip()


def roc_auc(labels, scores):
    pos = [s for y, s in zip(labels, scores) if y == 1]
    neg = [s for y, s in zip(labels, scores) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = sum(1.0 if p > n else (0.5 if p == n else 0.0) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def true_gold_option_key(view, gold):
    """Exact option letter extraction using the official paper.score() function."""
    if not view.options:
        return None
    for k, _ in view.options:
        ks = str(k).strip()
        if paper.score(gold, ks):
            m = re.search(r"\b([A-E])\b", ks.upper())
            return m.group(1) if m else ks.upper()[:1]
    return None


def fit_l2_logistic(X: np.ndarray, y: np.ndarray, *, l2: float = 2.0):
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    center = X.mean(axis=0)
    scale = X.std(axis=0)
    scale = np.where(scale < 1e-4, 1.0, scale)
    Z = (X - center) / scale

    pos_w = float((y == 0).sum()) / max(1.0, float((y == 1).sum()))
    sample_w = np.where(y > 0.5, pos_w, 1.0).astype(np.float32)

    zt = torch.tensor(Z, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32)
    wt = torch.tensor(sample_w, dtype=torch.float32)

    w = torch.zeros(Z.shape[1], dtype=torch.float32, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=0.5, max_iter=100, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        logits = zt @ w + b
        bce = F.binary_cross_entropy_with_logits(logits, yt, weight=wt)
        reg = 0.5 * l2 * (w @ w) / len(y)
        loss = bce + reg
        loss.backward()
        return loss

    opt.step(closure)
    return (
        center.astype(np.float32),
        scale.astype(np.float32),
        w.detach().numpy().astype(np.float32),
        float(b.detach().item()),
    )


def oof_logistic_scores(X: np.ndarray, y: np.ndarray, *, l2: float = 2.0, n_folds: int = 5):
    n = len(y)
    oof = np.zeros(n, dtype=np.float32)
    idx_pos = [i for i in range(n) if y[i] == 1]
    idx_neg = [i for i in range(n) if y[i] == 0]
    folds = [[] for _ in range(n_folds)]
    for j, idx in enumerate(idx_pos):
        folds[j % n_folds].append(idx)
    for j, idx in enumerate(idx_neg):
        folds[j % n_folds].append(idx)
    for k in range(n_folds):
        val_idx = set(folds[k])
        tr_idx = [i for i in range(n) if i not in val_idx]
        c, s, coef, b = fit_l2_logistic(X[tr_idx], y[tr_idx], l2=l2)
        for i in val_idx:
            oof[i] = float(((X[i] - c) / s) @ coef + b)
    return oof


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--distill-dir", type=Path, default=paper.ROOT.parent / "raw/training")
    ap.add_argument("--out", type=Path, default=paper.ROOT / "runs/adma_qwen4b_lora_v10_20261130")
    ap.add_argument("--device", default="cuda:4")
    ap.add_argument("--lora-layers", type=int, default=12)
    ap.add_argument("--lora-rank", type=int, default=16)
    args = ap.parse_args()

    t0 = time.time()
    random.seed(paper.SEED)
    np.random.seed(paper.SEED)
    torch.manual_seed(paper.SEED)

    distill_dir = args.distill_dir
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    split_doc = load(distill_dir / "split.json")
    lookup = build_lookup(distill_dir)

    # Re-verify strict disjointness
    w24_rows = load(distill_dir / "held.json")
    w24_ids = {(r["domain"], r["base_id"]) for r in w24_rows}
    om48_ids = {(r["domain"], r["base_id"]) for r in load(distill_dir / "dev48.json")}
    confirmation = load(paper.ROOT.parent / "results/PANEL.json")["panel"]
    evaluation_ids = {(r["domain"], r["base_id"]) for r in confirmation}
    protected = w24_ids | om48_ids | evaluation_ids
    draft_by_id = {(r["domain"], r["base_id"]): r["first"] for r in load(distill_dir / "inputs.json")}

    train_records = split_doc["train_pool"]
    cal_records = split_doc["cal_ver"]
    all_tr_cal = {(r["domain"], r["base_id"]) for r in train_records + cal_records}
    assert not (all_tr_cal & protected), "FATAL: Training/cal overlaps protected sets!"
    assert not ({(r["domain"], r["base_id"]) for r in train_records} & {(r["domain"], r["base_id"]) for r in cal_records}), "FATAL: train overlaps cal!"

    def load_p1(rec):
        return draft_by_id[(rec["domain"], rec["base_id"])]

    ver_items = []
    mc_items = []
    mc_dist = Counter()
    for rec in train_records:
        key = (rec["domain"], rec["base_id"])
        p1 = load_p1(rec)
        if p1 is None or key not in lookup:
            continue
        v, gold = lookup[key][0]
        label = 0.0 if rec["initial_correct"] else 1.0
        ver_items.append({"key": key, "view": v, "cand": p1, "label": label})
        gk = true_gold_option_key(v, gold)
        if gk is not None:
            mc_items.append({"key": key, "view": v, "gold_key": gk})
            mc_dist[gk] += 1

    # Assert balanced option distribution (sanity guard against option-extraction bugs)
    assert max(mc_dist.values()) / max(1, sum(mc_dist.values())) < 0.45, f"Suspicious MC label skew: {mc_dist}"
    print(f"Verified MC gold_key distribution: {dict(sorted(mc_dist.items()))} (total={len(mc_items)})", flush=True)

    cal_items = []
    for rec in cal_records:
        key = (rec["domain"], rec["base_id"])
        p1 = load_p1(rec)
        if p1 is None or key not in lookup:
            continue
        v, gold = lookup[key][0]
        cal_items.append({
            "key": key, "view": v, "cand": p1,
            "label": 0 if rec["initial_correct"] else 1,
            "gold_key": true_gold_option_key(v, gold),
        })

    held_ver = []
    for r in w24_rows:
        key = (r["domain"], r["base_id"])
        if key not in lookup:
            continue
        p1 = load_p1(r)
        if p1 is not None:
            v, gold = lookup[key][0]
            held_ver.append({
                "key": key, "view": v, "cand": p1,
                "label": 1 if r["stratum"] == "wrong" else 0,
                "gold_key": true_gold_option_key(v, gold),
            })

    n_ver_w = sum(x["label"] > 0.5 for x in ver_items)
    n_ver_c = sum(x["label"] <= 0.5 for x in ver_items)
    pos_weight = n_ver_c / max(1, n_ver_w)
    print(f"Loaded ver={len(ver_items)} (w={n_ver_w}, c={n_ver_c}, pos_w={pos_weight:.2f}), mc={len(mc_items)}, cal={len(cal_items)}", flush=True)

    backbone = FrozenQwen4B(device=args.device, lora_layers=args.lora_layers, lora_rank=args.lora_rank)

    def eval_split(items, *, use_lora=True):
        backbone.set_lora_enabled(use_lora)
        labels, los, margins, combs = [], [], [], []
        mc_hits, mc_tot = 0, 0
        with torch.no_grad():
            for x in items:
                lo, _ = backbone.verify_forward(x["view"], x["cand"])
                det = backbone.indep_mc_details(x["view"], x["cand"], use_lora=use_lora)
                m = det["margin"] if det is not None else None
                comb = lo + (0.35 * m if m is not None else 0.0)
                labels.append(int(x["label"]))
                los.append(lo)
                margins.append(m if m is not None else 0.0)
                combs.append(comb)
                if x.get("gold_key") and det is not None:
                    logits_t, vkeys = backbone.indep_mc_logits_grad(x["view"])
                    if logits_t is not None:
                        pred_k = vkeys[int(logits_t.argmax().item())]
                        mc_hits += int(pred_k == x["gold_key"])
                        mc_tot += 1
        backbone.set_lora_enabled(True)
        w_lo = [s for y, s in zip(labels, los) if y == 1]
        c_lo = [s for y, s in zip(labels, los) if y == 0]
        return {
            "ver_auc": roc_auc(labels, los),
            "comb_auc": roc_auc(labels, combs),
            "mc_acc": mc_hits / max(1, mc_tot),
            "w_mean": float(np.mean(w_lo)) if w_lo else 0.0,
            "c_mean": float(np.mean(c_lo)) if c_lo else 0.0,
        }

    base_cal = eval_split(cal_items, use_lora=False)
    base_held = eval_split(held_ver, use_lora=False)
    print(f"Base (no LoRA) | cal={base_cal} | held_diag={base_held}", flush=True)

    # =========================================================================
    # PHASE 1: Joint Verifier BCE (949) + TRUE Independent MC CE (828) (2 epochs)
    # =========================================================================
    backbone.set_lora_enabled(True)
    params = backbone.lora_parameters()
    opt = torch.optim.AdamW(params, lr=6e-5, weight_decay=0.01)
    grad_accum = 8
    history = []

    for ep in range(1, 3):
        tasks = [("ver", x) for x in ver_items] + [("mc", x) for x in mc_items]
        random.shuffle(tasks)
        opt.zero_grad(set_to_none=True)
        losses = {"ver": [], "mc": []}
        lr = 6e-5 * (0.4 + 0.6 * (2 - ep))
        for g in opt.param_groups:
            g["lr"] = lr
        for step, (kind, item) in enumerate(tasks, 1):
            if kind == "ver":
                lo = backbone.verify_logodds_grad(item["view"], item["cand"])
                target = torch.tensor(item["label"], device=backbone.device, dtype=torch.float32)
                smooth_target = target * 0.90 + 0.05
                w_cls = pos_weight if item["label"] > 0.5 else 1.0
                loss = F.binary_cross_entropy_with_logits(lo, smooth_target) * (0.8 * w_cls)
            else:
                logits_t, vkeys = backbone.indep_mc_logits_grad(item["view"])
                if logits_t is None or item["gold_key"] not in vkeys:
                    continue
                tgt_idx = torch.tensor(vkeys.index(item["gold_key"]), device=backbone.device, dtype=torch.long)
                loss = F.cross_entropy(logits_t.unsqueeze(0), tgt_idx.unsqueeze(0), label_smoothing=0.05) * 0.65
            (loss / grad_accum).backward()
            losses[kind].append(float(loss.detach().item()))
            if step % grad_accum == 0 or step == len(tasks):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
        cal_m = eval_split(cal_items, use_lora=True)
        held_m = eval_split(held_ver, use_lora=True)
        rec = {
            "phase": 1, "epoch": ep, "lr": lr,
            "ver_loss": float(np.mean(losses["ver"])),
            "mc_loss": float(np.mean(losses["mc"])),
            "cal": cal_m, "held_diag": held_m,
        }
        history.append(rec)
        print(
            f"[Phase 1 Ep {ep}/2] ver={rec['ver_loss']:.4f} mc={rec['mc_loss']:.4f} | "
            f"cal: ver_AUC={cal_m['ver_auc']:.4f} comb_AUC={cal_m['comb_auc']:.4f} mc_acc={cal_m['mc_acc']:.3f} | "
            f"held: ver_AUC={held_m['ver_auc']:.4f} comb_AUC={held_m['comb_auc']:.4f} mc_acc={held_m['mc_acc']:.3f}",
            flush=True,
        )

    # =========================================================================
    # Build inference-aligned SFT + DPO dataset using Phase-1 trained indep_mc!
    # =========================================================================
    sft_items = []
    dpo_items = []
    cal_keys = {(r["domain"], r["base_id"]) for r in cal_records}
    for r in load(distill_dir / "teacher_attempts.json"):
        if "error" in r:
            continue
        key = (r["domain"], r["base_id"])
        assert key not in protected and key not in cal_keys, f"Leakage in distill: {key}"
        if key not in lookup:
            continue
        v, _ = lookup[key][0]
        p1 = load_p1(r)
        if p1 is None:
            continue
        susp = (r["stratum"] == "wrong")
        comp_info = None
        if susp and v.options:
            det = backbone.indep_mc_details(v, p1, use_lora=True)
            if det and det.get("semantic"):
                comp_info = det
        msgs = build_directive_messages(
            v, "challenge", "challenger", "P1", p1,
            suspicious=susp, competing_info=comp_info,
            include_context=True, include_image=bool(v.image_base64),
        )
        fx_instr = paper.fixed_instruction(type("B", (), {"view": v})(), type("M", (), {"operation": "challenge", "target": "P1"})())
        fx_body = strip_prefix(fx_instr)

        attempts = r.get("attempts") or []
        winners = [a for a in attempts if a.get("correct") and not a.get("fallback") and strip_prefix(a.get("instruction", "")) != fx_body]
        losers = [a for a in attempts if not a.get("correct") and not a.get("fallback")]
        if not winners:
            continue
        win = winners[0]
        win_body = strip_prefix(win["instruction"])
        if not win_body:
            continue
        fx_ok = r.get("fixed_ok")
        weight = (2.2 if fx_ok is False else 1.5) if susp else (1.5 if fx_ok is False else 1.0)
        sft_items.append({
            "key": key, "domain": r["domain"], "stratum": r["stratum"], "suspicious": susp,
            "view": v, "cand": p1, "messages": msgs, "target": win_body,
            "weight": weight, "fixed_ok": fx_ok,
        })
        if fx_ok is False and fx_body and fx_body != win_body:
            dpo_items.append({
                "key": key, "stratum": r["stratum"], "kind": "fixed", "view": v,
                "messages": msgs, "chosen": win_body, "rejected": fx_body,
            })
        for lo in losers:
            lo_body = strip_prefix(lo.get("instruction", ""))
            if lo_body and lo_body != win_body:
                dpo_items.append({
                    "key": key, "stratum": r["stratum"], "kind": "hard_att", "view": v,
                    "messages": msgs, "chosen": win_body, "rejected": lo_body,
                })

    # Add 80 on-policy base-4B DPO pairs and compute frozen reference logprobs
    backbone.set_lora_enabled(False)
    rng_neg = random.Random(paper.SEED)
    sft_for_base = list(sft_items)
    rng_neg.shuffle(sft_for_base)
    base_neg_added = 0
    for item in sft_for_base[:80]:
        img = item["view"].image_base64 if item["view"].image_base64 else None
        raw = backbone.generate_text(
            item["messages"], image_base64=img, max_new_tokens=150, temperature=0.0, repetition_penalty=1.10, use_lora=False
        )
        base_body = strip_prefix(raw)
        if base_body and base_body != item["target"] and len(base_body) >= 24:
            dpo_items.append({
                "key": item["key"], "stratum": item["stratum"], "kind": "on_policy_base",
                "view": item["view"], "messages": item["messages"],
                "chosen": item["target"], "rejected": base_body,
            })
            base_neg_added += 1

    with torch.no_grad():
        for pair in dpo_items:
            img = pair["view"].image_base64 if pair["view"].image_base64 else None
            pair["ref_w"] = float(backbone.sequence_logprob(pair["messages"], pair["chosen"], image_base64=img, mean=False).item())
            pair["ref_l"] = float(backbone.sequence_logprob(pair["messages"], pair["rejected"], image_base64=img, mean=False).item())
    backbone.set_lora_enabled(True)
    print(f"Phase 2 corpus: SFT={len(sft_items)} (w={sum(x['suspicious'] for x in sft_items)}, c={sum(not x['suspicious'] for x in sft_items)}), DPO={len(dpo_items)} (base_neg={base_neg_added})", flush=True)

    # =========================================================================
    # PHASE 2: Joint SFT + DPO + Verifier/MC Replay (2 epochs, gentle LR to prevent SFT collapse)
    # =========================================================================
    beta_dpo = 0.08
    best_sel = -1e9
    best_state = None
    opt2 = torch.optim.AdamW(params, lr=4e-5, weight_decay=0.01)

    for ep in range(1, 3):
        # Sample 50% replay of ver & mc alongside 1x sft + 1x dpo so discriminative heads stay razor-sharp
        ver_sub = random.sample(ver_items, len(ver_items) // 2)
        mc_sub = random.sample(mc_items, len(mc_items) // 2)
        tasks = (
            [("ver", x) for x in ver_sub]
            + [("mc", x) for x in mc_sub]
            + [("sft", x) for x in sft_items]
            + [("dpo", x) for x in dpo_items]
        )
        random.shuffle(tasks)
        opt2.zero_grad(set_to_none=True)
        losses = {"ver": [], "mc": [], "sft": [], "dpo": []}
        lr = 4e-5 * (0.45 + 0.55 * (2 - ep))
        for g in opt2.param_groups:
            g["lr"] = lr

        for step, (kind, item) in enumerate(tasks, 1):
            if kind == "ver":
                lo = backbone.verify_logodds_grad(item["view"], item["cand"])
                target = torch.tensor(item["label"], device=backbone.device, dtype=torch.float32)
                smooth_target = target * 0.90 + 0.05
                w_cls = pos_weight if item["label"] > 0.5 else 1.0
                loss = F.binary_cross_entropy_with_logits(lo, smooth_target) * (0.75 * w_cls)
            elif kind == "mc":
                logits_t, vkeys = backbone.indep_mc_logits_grad(item["view"])
                if logits_t is None or item["gold_key"] not in vkeys:
                    continue
                tgt_idx = torch.tensor(vkeys.index(item["gold_key"]), device=backbone.device, dtype=torch.long)
                loss = F.cross_entropy(logits_t.unsqueeze(0), tgt_idx.unsqueeze(0), label_smoothing=0.05) * 0.65
            elif kind == "sft":
                img = item["view"].image_base64 if item["view"].image_base64 else None
                mean_lp = backbone.sequence_logprob(item["messages"], item["target"], image_base64=img, mean=True)
                loss = (-mean_lp) * float(item["weight"])
            else:
                img = item["view"].image_base64 if item["view"].image_base64 else None
                pi_w = backbone.sequence_logprob(item["messages"], item["chosen"], image_base64=img, mean=False)
                pi_l = backbone.sequence_logprob(item["messages"], item["rejected"], image_base64=img, mean=False)
                margin = (pi_w - item["ref_w"]) - (pi_l - item["ref_l"])
                loss = -F.logsigmoid(beta_dpo * torch.clamp(margin, -40.0, 40.0)) * 0.75

            (loss / grad_accum).backward()
            losses[kind].append(float(loss.detach().item()))
            if step % grad_accum == 0 or step == len(tasks):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt2.step()
                opt2.zero_grad(set_to_none=True)

        cal_m = eval_split(cal_items, use_lora=True)
        held_m = eval_split(held_ver, use_lora=True)
        rec = {
            "phase": 2, "epoch": ep, "lr": lr,
            "ver_loss": float(np.mean(losses["ver"])),
            "mc_loss": float(np.mean(losses["mc"])),
            "sft_loss": float(np.mean(losses["sft"])),
            "dpo_loss": float(np.mean(losses["dpo"])),
            "cal": cal_m, "held_diag": held_m,
        }
        history.append(rec)
        print(
            f"[Phase 2 Ep {ep}/2] ver={rec['ver_loss']:.4f} mc={rec['mc_loss']:.4f} "
            f"sft={rec['sft_loss']:.4f} dpo={rec['dpo_loss']:.4f} | "
            f"cal: ver_AUC={cal_m['ver_auc']:.4f} comb_AUC={cal_m['comb_auc']:.4f} mc_acc={cal_m['mc_acc']:.3f} | "
            f"held: ver_AUC={held_m['ver_auc']:.4f} comb_AUC={held_m['comb_auc']:.4f} mc_acc={held_m['mc_acc']:.3f}",
            flush=True,
        )
        sel = cal_m["comb_auc"] + 0.15 * cal_m["mc_acc"] + 0.02 * ep
        if sel > best_sel:
            best_sel = sel
            best_state = {k: v.clone() for k, v in backbone.lora_state_dict().items()}

    backbone.load_lora_state_dict(best_state)
    print("Loaded best Phase-2 LoRA state (selected strictly on cal_ver) for OOF calibration...", flush=True)

    # =========================================================================
    # Post-LoRA OOF Calibration strictly on disjoint cal_ver (119)
    # =========================================================================
    def extract_cal_features(items):
        Xs, ys, margins = [], [], []
        for x in items:
            lo, _ = backbone.verify_forward(x["view"], x["cand"])
            det = backbone.indep_mc_details(x["view"], x["cand"], use_lora=True)
            im = det["margin"] if det is not None else None
            dummy_prop = type("P", (), {"candidate": type("C", (), x["cand"])()})()
            dummy_board = type("B", (), {"current": "P1", "proposals": {"P1": dummy_prop}, "view": x["view"]})()
            _, cd, rd = _candidate_arithmetic_flags(dummy_board)
            vec = suspicion_feature_vector(x["view"].domain, lo, im, cd, rd)
            Xs.append(vec)
            ys.append(int(x["label"]))
            margins.append(im)
        return np.stack(Xs, axis=0), np.asarray(ys, dtype=np.int32), margins

    X_cal, y_cal, m_cal = extract_cal_features(cal_items)
    oof_scores = oof_logistic_scores(X_cal, y_cal, l2=2.0, n_folds=5)
    center, scale, coef, intercept = fit_l2_logistic(X_cal, y_cal, l2=2.0)
    cal_oof_auc = roc_auc(y_cal.tolist(), oof_scores.tolist())
    print(f"Calibrated domain_logistic OOF AUC on cal_ver: {cal_oof_auc:.4f}", flush=True)

    # Suspicion threshold: balanced operating point (target TPR ~0.78-0.84 AND TNR >= 0.55 so correct cases actually get CONFIRMATION_CHECK!)
    indep_override_tau = 0.75
    best_stau, best_s_obj = 0.0, -1e9
    for tau in np.linspace(-1.5, 1.5, 61):
        preds = [
            bool(sc > tau or (im is not None and im > indep_override_tau))
            for sc, im in zip(oof_scores, m_cal)
        ]
        tpr = float(np.mean([p for p, y in zip(preds, y_cal) if y == 1]))
        tnr = float(np.mean([not p for p, y in zip(preds, y_cal) if y == 0]))
        pen = 1.5 * max(0.0, 0.78 - tpr) + 1.5 * max(0.0, 0.55 - tnr)
        obj = 0.55 * tpr + 0.45 * tnr - pen
        if obj > best_s_obj:
            best_s_obj, best_stau = obj, float(tau)

    # Router threshold: maximize expected E1/E3 accuracy (high TNR on correct -> direct arbitrate, high TPR on wrong -> challenge)
    best_rtau, best_r_obj = 0.2, -1e9
    for tau in np.linspace(-1.0, 2.0, 61):
        tpr = float(np.mean([sc > tau for sc, y in zip(oof_scores, y_cal) if y == 1]))
        tnr = float(np.mean([sc <= tau for sc, y in zip(oof_scores, y_cal) if y == 0]))
        expected_acc = 0.68 * (0.95 * tnr + 0.78 * (1.0 - tnr)) + 0.32 * (0.45 * tpr)
        if expected_acc > best_r_obj:
            best_r_obj, best_rtau = expected_acc, float(tau)

    suspicion_model = {
        "mode": "domain_logistic",
        "center": [round(float(v), 6) for v in center],
        "scale": [round(float(v), 6) for v in scale],
        "coefficients": [round(float(v), 6) for v in coef],
        "intercept": round(float(intercept), 6),
        "threshold": round(best_stau, 4),
        "indep_override_tau": indep_override_tau,
    }
    router_weights = {
        "mode": "domain_logistic",
        "center": [round(float(v), 6) for v in center],
        "scale": [round(float(v), 6) for v in scale],
        "coefficients": [round(float(v), 6) for v in coef],
        "intercept": round(float(intercept), 6),
        "threshold": round(best_rtau, 4),
    }

    X_held, y_held, m_held = extract_cal_features(held_ver)
    held_scores = ((X_held - center) / scale) @ coef + intercept
    held_auc = roc_auc(y_held.tolist(), held_scores.tolist())
    s_cal_pred = [bool(sc > best_stau or (im is not None and im > indep_override_tau)) for sc, im in zip(oof_scores, m_cal)]
    s_held_pred = [bool(sc > best_stau or (im is not None and im > indep_override_tau)) for sc, im in zip(held_scores, m_held)]
    print(
        f"Suspicion (tau={best_stau:+.2f}): "
        f"Cal_OOF TPR={np.mean([p for p,y in zip(s_cal_pred,y_cal) if y==1]):.2f} "
        f"TNR={np.mean([not p for p,y in zip(s_cal_pred,y_cal) if y==0]):.2f} | "
        f"Held TPR={np.mean([p for p,y in zip(s_held_pred,y_held) if y==1]):.2f} "
        f"TNR={np.mean([not p for p,y in zip(s_held_pred,y_held) if y==0]):.2f} (AUC={held_auc:.4f})",
        flush=True,
    )
    print(
        f"Router (tau={best_rtau:+.2f}): "
        f"Cal_OOF TPR={np.mean([sc>best_rtau for sc,y in zip(oof_scores,y_cal) if y==1]):.2f} "
        f"TNR={np.mean([sc<=best_rtau for sc,y in zip(oof_scores,y_cal) if y==0]):.2f} | "
        f"Held TPR={np.mean([sc>best_rtau for sc,y in zip(held_scores,y_held) if y==1]):.2f} "
        f"TNR={np.mean([sc<=best_rtau for sc,y in zip(held_scores,y_held) if y==0]):.2f}",
        flush=True,
    )

    controller = Qwen4BMultimodalController(
        backbone,
        router_weights=router_weights,
        suspicion_tau=round(best_stau, 4),
        enable_finqa_verify=False,
        arbitrate_after_withdraw=True,
        two_stage_challenge=False,
        indep_weight=0.35,
        use_lora_for_generation=True,
        use_lora_for_indep_mc=True,
        suspicion_model=suspicion_model,
    )
    ckpt_meta = controller.save(out / "qwen4b_lora_v10.pt")

    training_ids = sorted({f"{r['domain']}::{r['base_id']}" for r in train_records + cal_records})
    summary = {
        "checkpoint": ckpt_meta,
        "lora_layers": args.lora_layers,
        "lora_rank": args.lora_rank,
        "router_weights": router_weights,
        "suspicion_model": suspicion_model,
        "n_verifier": len(ver_items),
        "n_mc_aux": len(mc_items),
        "mc_label_dist": dict(sorted(mc_dist.items())),
        "n_sft": len(sft_items),
        "n_sft_wrong": sum(x["suspicious"] for x in sft_items),
        "n_sft_correct": sum(not x["suspicious"] for x in sft_items),
        "n_dpo": len(dpo_items),
        "n_cal_ver": len(cal_items),
        "cal_oof_auc": cal_oof_auc,
        "held_diag_auc": held_auc,
        "base_cal": base_cal,
        "base_held_diag": base_held,
        "history": history,
        "training_ids": training_ids,
        "excluded_protected": {
            "w24c12": len(w24_ids),
            "dev48": len(om48_ids),
            "frozen_confirmation": len(evaluation_ids),
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    immutable(out / "TRAINING.json", summary)
    print("LORA_V10_TRAIN_COMPLETE", json.dumps(ckpt_meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
