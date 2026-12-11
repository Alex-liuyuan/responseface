"""Run the full 3-experiment ADMA paper evaluation with the v19 budget-safe rival-audit controller.

All arms (fixed and controller-generated) share the exact same ToolGuidedRoleGatewayV19,
5-tool verification toolbox (including deep_verification_auditor), tool permissions,
20,000 challenge step ceiling inside the frozen 48,000 trajectory limit, role model,
and cumulative 48,000-token budget.
"""
import argparse
from pathlib import Path
from shutil import copytree

import torch

from budgeted.client import BudgetedClient
from central.protocol import ROLES
from central.qwen4b_controller import FrozenQwen4B
from central.qwen4b_controller_v19 import Qwen4BMultimodalControllerV19
from central.tools_v19 import ToolGuidedRoleGatewayV19, ToolKernelV19, VALID_TOOL_NAMES_V19
from core.ledger import exclusive_lock, file_hash, immutable, load
from scripts import run_paper_adma as paper
from frozen_panel import restore as panel_from_manifest
from scripts.test_paper_adma_commit import CommitExperiment, execute_trials


class Qwen4BAlignedExperimentV19(CommitExperiment):
    arbitrate_after_review = True

    def __init__(self, args, release, ckpt_path: Path):
        self.out = args.out
        self.config = paper.load_gateway(args.env)
        if getattr(args, "role_model", None):
            self.config = type(self.config)(**{**self.config.__dict__, "model": args.role_model})
        expected_model = getattr(args, "role_model", None) or release["role_model"]
        if self.config.model != expected_model or self.config.temperature != 0:
            raise paper.FatalRunError("Role model or decoding settings differ from the frozen protocol")
        self.local = paper.local()
        ckpt_meta = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        lora_layers = int(ckpt_meta.get("lora_layers", 8))
        lora_rank = int(ckpt_meta.get("lora_rank", 16))
        del ckpt_meta
        self.actors = []
        shared_cache = None
        shared_lock = None
        for dev in args.device:
            bb = FrozenQwen4B(device=dev, lora_layers=lora_layers, lora_rank=lora_rank)
            ctrl = Qwen4BMultimodalControllerV19.load(ckpt_path, bb)
            if args.router_threshold is not None:
                ctrl.router_weights = {"mode": "logodds_threshold", "threshold": float(args.router_threshold)}
            if args.suspicion_tau is not None:
                ctrl.suspicion_tau = float(args.suspicion_tau)
            if getattr(args, "deep_suspicion_tau", None) is not None:
                ctrl.deep_suspicion_tau = float(args.deep_suspicion_tau)
            if getattr(args, "no_gen_lora", False):
                ctrl.use_lora_for_generation = False
            if getattr(args, "mmbench_circular_offset", None) is not None:
                ctrl.mmbench_circular_offset = float(args.mmbench_circular_offset)
            if shared_cache is None:
                shared_cache = ctrl._verify_cache
                shared_lock = ctrl._cache_lock
            else:
                ctrl._verify_cache = shared_cache
                ctrl._cache_lock = shared_lock
            self.actors.append(ctrl)

    def kernel(self, directory, limit):
        if not hasattr(self.local, "counter"):
            self.local.counter = paper.create_counter(self.config.model)
        client = BudgetedClient(self.config, directory / "calls", limit, prompt_counter=self.local.counter)
        gateway = ToolGuidedRoleGatewayV19(
            dict.fromkeys((*ROLES, "tool"), client),
            limit,
            repair_contract=True,
            structured_answers=True,
        )
        return ToolKernelV19(gateway, limit, paper.STEPS, paper.CALLS, feedback_repair=True)


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    release = {"role_model": "qwen3.5-35b-a3b", "version": "adma-cited-comparison-acceptance-20261127"}
    ckpt_path = args.checkpoint.resolve(strict=True)
    ckpt_sha = file_hash(ckpt_path)
    if ckpt_sha != "90d817ecb7db13f72661d178a5fb3a1254dbde662c97fdb0d2f9c84d015f7a97":
        raise ValueError("Expected the frozen controller_adapter.pt")

    prefix = args.out / "PROTOCOL.json"
    first_source = None
    if prefix.exists():
        old = load(prefix)
        panel, sources = panel_from_manifest(old), old["sources"]
        if old["role_model"] != (args.role_model or release["role_model"]) or old["controller_checkpoint_sha256"] != ckpt_sha:
            raise ValueError("Choose a separate output directory for each model and checkpoint")
        first_source = old.get("first_source")
    elif args.panel_from_run:
        src_run = args.panel_from_run.resolve(strict=True)
        old = load(src_run / "PROTOCOL.json")
        panel, sources = panel_from_manifest(old), old["sources"]
        target_role_model = getattr(args, "role_model", None) or release["role_model"]
        src_role_model = old.get("role_model") or release["role_model"]
        first_src_dir = getattr(args, "first_from_run", None)
        if first_src_dir is not None and not getattr(args, "no_reuse_first", False):
            fsrc = first_src_dir.resolve(strict=True)
            fproto = load(fsrc / "PROTOCOL.json")
            f_role = fproto.get("role_model") or release["role_model"]
            assert f_role == target_role_model, f"first-from-run role_model mismatch: {f_role} != {target_role_model}"
            fpanel = fproto["panel"]
            assert len(fpanel) <= len(old["panel"]), "first-from-run panel longer than target panel"
            for idx_p, entry in enumerate(fpanel):
                tgt = old["panel"][idx_p]
                assert (entry["domain"], entry["base_id"], entry["input"]) == (tgt["domain"], tgt["base_id"], tgt["input"]), (
                    f"first-from-run prefix mismatch at index {idx_p}"
                )
            if (fsrc / "first").is_dir():
                copytree(fsrc / "first", args.out / "first", dirs_exist_ok=True)
                first_source = f"{fsrc} (prefix {len(fpanel)}/{len(old['panel'])})"
        elif (not getattr(args, "no_reuse_first", False)) and src_role_model == target_role_model:
            if (src_run / "first").is_dir():
                copytree(src_run / "first", args.out / "first", dirs_exist_ok=True)
                first_source = str(src_run)
    else:
        raise ValueError("Pass --panel-from-run with the published frozen panel")

    train_meta_p = ckpt_path.parent / "TRAINING.json"
    if train_meta_p.exists():
        tmeta = load(train_meta_p)
        trained_ids = set(tmeta.get("training_ids", []))
        panel_ids = {f"{pairs[0][0].domain}::{pairs[0][0].base_id}" for pairs in panel}
        overlap = panel_ids & trained_ids
        assert not overlap, f"FATAL: Panel overlaps with training data: {list(overlap)[:5]}"

    files = [
        Path(__file__),
        paper.ROOT / "central/tools_v19.py",
        paper.ROOT / "central/qwen4b_controller_v19.py",
        paper.ROOT / "central/tools_v18.py",
        paper.ROOT / "central/qwen4b_controller_v18.py",
        paper.ROOT / "central/tools_v16.py",
        paper.ROOT / "central/qwen4b_controller_v16.py",
        paper.ROOT / "central/qwen4b_controller.py",
        paper.ROOT / "scripts/test_paper_adma_commit.py",
        Path(paper.__file__),
    ]
    run_type = (
        "independent_confirmation_qwen4b_v19_budget_safe_rival_audit"
        if args.independent_confirmation
        else "development_qwen4b_v19_budget_safe_rival_audit"
    )
    if not prefix.exists():
        protocol = {
            "run_type": run_type,
            "controller_version": "v19_budget_safe_rival_audit",
            "shared_tools": list(VALID_TOOL_NAMES_V19),
            "tool_permissions": "identical_across_fixed_and_generated_arms",
            "budget": paper.LIMIT,
            "steps": paper.STEPS,
            "workers": args.workers,
            "devices": args.device,
            "sources": sources,
            "gold_during_execution": False,
            "panel": [
                {
                    "domain": pairs[0][0].domain,
                    "base_id": pairs[0][0].base_id,
                    "input": [v.fingerprint() for v, _ in pairs],
                }
                for pairs in panel
            ],
            "implementation": {f.name: file_hash(f) for f in files},
            "release": release["version"],
            "role_model": getattr(args, "role_model", None) or release["role_model"],
            "controller_checkpoint": str(ckpt_path),
            "controller_checkpoint_sha256": ckpt_sha,
            "router_threshold_override": args.router_threshold,
            "suspicion_tau_override": args.suspicion_tau,
            "deep_suspicion_tau": -0.55 if args.deep_suspicion_tau is None else float(args.deep_suspicion_tau),
            "mmbench_circular_offset": 0.55 if args.mmbench_circular_offset is None else float(args.mmbench_circular_offset),
            "goals": {
                "primary_pp": 5.0,
                "wrong_draft_pp": 10.0,
                "paired_interval_lower_above_zero": True,
                "factorial": "positive Holm-adjusted main effects (p < 0.05)",
            },
            "terminal_rule": "Commit the current version after a registered accept when finish is legal; arbitrate after review withdrawal.",
        }
        if first_source:
            protocol["first_source"] = first_source
        immutable(prefix, protocol)

    exp = Qwen4BAlignedExperimentV19(args, release, ckpt_path)
    execute_trials(exp, list(enumerate(panel)), args.workers)
    assert (args.out / "REPORT.md").stat().st_size > 0
    assert load(args.out / "STATE.json")["stage"] == "done"
    print("QWEN4B_V19_PAPER_EVAL_COMPLETE", args.out, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--device", action="append", required=True)
    p.add_argument("--env", default=paper.ENV, type=Path)
    p.add_argument("--workers", type=int, default=16, choices=range(1, 17))
    p.add_argument("--panel-from-run", type=Path, default=None)
    p.add_argument("--independent-confirmation", action="store_true")
    p.add_argument("--per-domain", type=int, default=90)
    p.add_argument("--router-threshold", type=float, default=None)
    p.add_argument("--suspicion-tau", type=float, default=None)
    p.add_argument("--deep-suspicion-tau", type=float, default=-0.55)
    p.add_argument("--no-gen-lora", action="store_true")
    p.add_argument("--role-model", type=str, default=None)
    p.add_argument("--no-reuse-first", action="store_true")
    p.add_argument("--first-from-run", type=Path, default=None)
    p.add_argument("--mmbench-circular-offset", type=float, default=None)
    args = p.parse_args()
    with exclusive_lock(args.out / "EXECUTION.lock"):
        run(args)


if __name__ == "__main__":
    main()
