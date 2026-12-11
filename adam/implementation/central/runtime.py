"""Budgeted, version-checked transitions for the central controller."""
from copy import deepcopy
from dataclasses import asdict
from decimal import Decimal, InvalidOperation

import torch

from central.critic_state import CRITIC_SCHEMA, global_features
from central.guidance_grounding import evidence_anchors, table_ratio_check
from central.instructions import checked_instruction, guidance_problem
from central.protocol import (ROLES, ActionBudget, Board, Directive, Evidence, Issue, Proposal, Verdict,
                              issue_record, legal, repair_route, strategies)
from central.roles import materials
from core.contracts import AttemptFailed, BudgetExceeded, FatalRunError, digest
from core.ledger import immutable


def generated_strategies(board, directive):
    # These legacy profiles inject task directions or dispatch a second role call.
    return tuple(p for p in strategies(board, directive)
                 if p.name not in {"alternative", "defend", "independent_first"})


def clarification_action(board, move, generation):
    if (board.feedback_repair or not board.coordinator_assist or move.role == "coordinator"
            or generation.get("valid") is True):
        return None
    clarification = Directive("interpret_round", board.current)
    return clarification if clarification in legal(board) else None


def action_result(board, directive, before_version, outcome, failure):
    """Summarize the executed step using public, versioned results."""
    op = directive.operation
    report = dict(operation=op, role=directive.role, target=directive.target,
                  version=board.current)
    if failure:
        return report | {"failure": failure}
    if op in {"propose", "revise"}:
        draft = board.proposals[outcome["proposal_version"]]
        old = board.proposals.get(before_version)
        changed = (draft.candidate.answer.strip().casefold() != old.candidate.answer.strip().casefold()
                   if old else None)
        report.update(candidate_changed=changed, reasoning=draft.candidate.reasoning[:320],
                      source_request=draft.candidate.source_request)
        if "arithmetic_evidence" in outcome:
            key = outcome["arithmetic_evidence"]
            check = board.evidence[key].finding
            report["arithmetic_check"] = dict(evidence_id=key, agrees_with_candidate=check["agrees_with_candidate"],
                                               expression=check["expression"], result=check["result"])
    elif op == "challenge":
        report.update(issues={key: board.issues[key].check_method[:160] for key in outcome["issues"][:3]},
                      issue_count=len(outcome["issues"]), source_request=outcome["request"])
        if "audit" in outcome:
            report["audit"] = outcome["audit"]
    elif op == "review_revision":
        report.update(disposition=outcome["disposition"], reason=outcome["reason"][:240],
                      source_request=outcome["source_request"])
    elif op == "arbitrate":
        ruling = outcome["ruling"]
        report.update(verdict=ruling["label"], registered=outcome["registered"],
                      rejection=outcome["rejection"], reason=ruling["reason"][:240],
                      refs=ruling["refs"], source_request=ruling["source_request"])
        if board.feedback_repair:
            report["remaining_issues"] = outcome["remaining_issues"]
    elif directive.role == "coordinator":
        report.update(summary=outcome["summary"][:240], next_check=outcome.get("next_check", "")[:240],
                      source_request=outcome["source_request"])
    elif op == "verify":
        key = outcome["evidence_id"]
        finding = board.evidence[key].finding
        report.update(evidence_id=key, kind=outcome["kind"], finding={
            field: finding[field] for field in ("passed", "available", "agrees_with_candidate")
            if field in finding})
        if board.feedback_repair and key in board.challenge_checks():
            report["finding"].update(board.challenge_checks()[key])
    return report


class Kernel:
    def __init__(self, gateway, token_limit=20_000, max_steps=20, call_limit=64, *, feedback_repair=False):
        if any(type(x) is not int or x < 1 for x in (token_limit, max_steps, call_limit)):
            raise ValueError("Invalid protocol limits")
        self.gateway = gateway
        self.token_limit = token_limit
        self.max_steps = max_steps
        self.call_limit = call_limit
        self.feedback_repair = feedback_repair

    def new_board(self, view):
        return Board(view, ActionBudget(limit=self.call_limit, token_limit=self.token_limit),
                     feedback_repair=self.feedback_repair, adaptive_arbitration=self.feedback_repair,
                     coordinator_assist=self.feedback_repair)

    def _verify(self, board, strategy, prefix):
        draft = board.proposals[board.current].candidate
        if strategy.name == "exact_quote":
            kind = "quote_presence"
            quotes = {e["quote"] for e in draft.evidence if e["location"] == "input_text"
                      and len(e["quote"].strip()) >= 3 and e["quote"] in board.view.context}
            finding = {"quotes": sorted(quotes), "passed": bool(quotes), "entailment_verified": False}
        else:
            kind = "arithmetic"
            finding = (table_ratio_check(board.view, draft.answer)
                       if board.adaptive_arbitration and self.gateway.structured_answers else None)
            if finding is None:
                finding = self.gateway.ask(board, "extract_calculation", prefix)
                matched = False
                if finding["available"]:
                    value = dict(board.view.options).get(draft.answer, draft.answer).strip()
                    try:
                        matched = (Decimal(value.replace(",", "").removeprefix("$").removesuffix("%"))
                                   == Decimal(finding["result"]) and (
                                       not value.endswith("%") or finding["percent_conversion"]))
                    except InvalidOperation:
                        pass
                finding["agrees_with_candidate"] = matched
        key = f"E{len(board.evidence) + 1}"
        board.evidence[key] = Evidence(board.current, kind, "input:" + board.view.fingerprint(), finding)
        self._invalidate_acceptance(board)
        return {"evidence_id": key, "kind": kind}

    @staticmethod
    def _invalidate_acceptance(board):
        verdict = board.verdicts.get(board.current)
        if board.adaptive_arbitration and verdict and verdict.label == "accept":
            del board.verdicts[board.current]

    def _apply(self, board, directive, strategy, prefix, instruction=None, *, generated=False):
        op, role = directive.operation, directive.role
        if op == "abstain":
            board.status, board.reason = "unresolved", "policy_abstained"
            return {}
        if op == "finish":
            board.status = board.verdicts[board.current].label
            return {"committed": board.current}
        if op == "verify":
            return self._verify(board, strategy, prefix)
        if op == "revise" and strategy.name == "source_only":
            candidate, _ = self.gateway.ask(board, "propose", prefix,
                                            {"controller_guidance": instruction} if instruction else None,
                                            generated=generated)
            key = f"P{len(board.proposals) + 1}"
            board.proposals[key] = Proposal(candidate, board.current)
            board.current = key
            return {"proposal_version": key, "request": candidate.source_request}

        basis = board.facts("context")
        packet_role = {"prepare_proposer": "proposer", "prepare_challenger": "challenger",
                       "prepare_arbitration": "arbiter"}.get(op)
        payload = {}
        if op != "propose" and board.current:
            payload = materials(board, packet_role or role,
                                issue_id=directive.target if op == "review_revision" else "",
                                use_packet=strategy.name == "cached_packet" or (
                                    board.allow_first_revision and op == "revise"))
        elif op == "propose":
            payload = None
        if board.coordinator_assist and op == "interpret_round":
            payload.update(allowed_refs=payload.get("allowed_refs", ["E0"]),
                           clarification=evidence_anchors(board.view, detailed=board.feedback_repair))
        if board.feedback_repair and op == "challenge":
            payload["challenge_focus"] = board.challenge_checks()
        if board.feedback_repair and op == "revise":
            payload["challenge_focus"] = board.challenge_checks()
            payload["required_issue_ids"] = [
                key for key, issue in board.open_issues().items()
                if issue.origin == board.current and issue.evidence_refs
            ]
        if op == "update_context":
            payload["previous_report"] = board.report
        if op == "revise" and board.allow_first_revision and board.independent_repair:
            payload["independent_repair"] = board.independent_repair
        if op in {"revise", "review_revision"} and (board.allow_recovery or board.adaptive_arbitration) and board.arbiter_feedback:
            feedback = board.arbiter_feedback
            if feedback["ruling"]["version"] == board.current:
                payload["previous_arbitration"] = feedback
        if op == "review_revision" and board.allow_recovery and "origin_proposal" in payload:
            origin = payload["origin_proposal"]["candidate"]
            claim = board.issues[directive.target].claim
            payload["origin_proposal"] = {
                "disputed_claim": next((entry for entry in origin["claims"] if entry["id"] == claim), None)}
        if strategy.name == "alternative":
            payload = dict(strategy_id="alternative", task="Develop and compare two candidate solutions, then justify one.")
        if strategy.name == "defend":
            payload.update(strategy_id="defend", task="Keep the answer and defend it only where the evidence supports it.")
        if strategy.name == "independent_first":
            # No old draft, issue, summary, or candidate answer in the independent call.
            independent = self.gateway.ask(board, "independent", prefix + "/blind")
            payload["independent_attempt"] = asdict(independent)
        if instruction is not None:
            payload = dict(payload or {}, controller_guidance=instruction)
        result = (self.gateway.ask(board, op, prefix, payload, generated=True) if generated
                  else self.gateway.ask(board, op, prefix, payload))

        if op in {"propose", "revise"}:
            candidate, responses = result
            key = f"P{len(board.proposals) + 1}"
            board.proposals[key] = Proposal(candidate, board.current, responses)
            board.current = key
            outcome = {"proposal_version": key, "request": candidate.source_request}
            if board.feedback_repair:
                for item in candidate.evidence:
                    if item["location"] == "computed_arithmetic" and "check" in item:
                        evidence_id = f"E{len(board.evidence) + 1}"
                        board.evidence[evidence_id] = Evidence(key, "candidate_calculation",
                                                               "input:" + board.view.fingerprint(), item["check"])
                        outcome["arithmetic_evidence"] = evidence_id
            return outcome
        if op == "challenge":
            added = []
            for item in result["issues"]:
                issue = Issue(board.current, item["claim"], item["reason"], result["source_request"],
                              item["failure_condition"], item["check_method"],
                              tuple(item.get("evidence_refs", ())), item.get("observation", ""))
                if any((i.origin, i.claim, i.reason) == (issue.origin, issue.claim, issue.reason)
                       for i in board.issues.values()):
                    continue
                check = (issue.failure_condition, issue.check_method)
                if all(check) and any((existing.failure_condition, existing.check_method) == check
                                      for existing in board.open_issues().values()):
                    continue
                key = f"C{len(board.issues) + 1}"
                board.issues[key] = issue
                added.append(key)
            if added:
                self._invalidate_acceptance(board)
            outcome = {"issues": added, "request": result["source_request"]}
            if "audit" in result:
                outcome.update(audit=result["audit"], findings={key: issue_record(board.issues[key]) for key in added})
            return outcome
        if op == "review_revision":
            if result["disposition"] == "withdraw":
                board.closed[board.current, directive.target] = result["source_request"]
            return result
        if role == "coordinator":
            output = {**result, "basis": basis}
            if packet_role:
                board.packets[packet_role] = output
            else:
                board.report = output
            return output

        ruling = Verdict(board.current, result["label"], result["reason"], tuple(result["refs"]),
                         result["source_request"], result["confidence"])
        rejection = ""
        evidence_refs = {"E0", *(key for key, e in board.evidence.items()
                                  if not board.feedback_repair or e.version == board.current)}
        if ruling.label != "defer" and not set(ruling.refs) & evidence_refs:
            rejection = "missing_grounded_reference"
        if ruling.label == "accept":
            open_issues = board.open_issues()
            decisions = result.get("issue_decisions", {}) if board.feedback_repair else {}
            supported = {key for key, decision in decisions.items()
                         if decision["resolved"] and decision["refs"]
                         and set(decision["refs"]) <= evidence_refs}
            if open_issues.keys() - supported:
                rejection = rejection or "open_objections"
            if board.feedback_repair and any(
                    item.version == board.current and item.kind == "candidate_calculation"
                    and not item.finding["agrees_with_candidate"] for item in board.evidence.values()):
                rejection = rejection or "candidate_arithmetic_mismatch"
            if board.adaptive_arbitration and self.gateway.structured_answers:
                candidate = board.proposals[board.current].candidate
                check = table_ratio_check(board.view, candidate.answer)
                if check is not None and not check["agrees_with_candidate"]:
                    rejection = "source_ratio_mismatch"
                    evidence = Evidence(board.current, "arithmetic", "input:" + board.view.fingerprint(), check)
                    if evidence not in board.evidence.values():
                        board.evidence[f"E{len(board.evidence) + 1}"] = evidence
                    self._invalidate_acceptance(board)
        if not rejection:
            if board.feedback_repair and ruling.label == "accept":
                for key in open_issues:
                    board.closed[board.current, key] = ruling.source_request
            board.verdicts[board.current] = ruling
        outcome = {"ruling": asdict(ruling) | {"refs": list(ruling.refs)},
                   "registered": not rejection, "rejection": rejection}
        if board.feedback_repair:
            outcome["issue_decisions"] = result.get("issue_decisions", {})
            outcome["remaining_issues"] = list(board.open_issues())
        if board.allow_recovery or board.adaptive_arbitration:
            board.arbiter_feedback = outcome
        return outcome

    def execute(self, board, directive, strategy, prefix, *, instruction=None):
        return self._execute(board, directive, strategy, prefix, instruction=instruction)

    def execute_generated(self, board, directive, strategy, prefix, generation):
        if directive.role not in ROLES or strategy not in generated_strategies(board, directive):
            raise ValueError("Not a supported generated role action")
        instruction = checked_instruction(board, directive, generation.get("instruction"))
        problem = None
        if generation.get("valid") is not True or instruction is None:
            instruction = None
        elif board.feedback_repair:
            problem = guidance_problem(board, directive, instruction)
            if problem:
                instruction = None
        return self._execute(board, directive, strategy, prefix, instruction=instruction, generated=True,
                             guidance_rejection=problem)

    def _execute(self, board, directive, strategy, prefix, *, instruction=None, generated=False,
                 guidance_rejection=None):
        if directive not in legal(board) or strategy not in strategies(board, directive):
            raise ValueError("Illegal action, strategy, or stale target")
        if instruction is not None:
            instruction = checked_instruction(board, directive, instruction)
            if instruction is None:
                raise ValueError("Blocked generated instruction")
        before = digest(board.snapshot())
        before_version = board.current
        offset = board.budget.committed_tokens
        if strategy.name != "exact_quote":
            board.attempted.add((directive.operation, directive.target, board.facts(directive.operation)))
        board.budget.ceiling = min(board.budget.token_limit, offset + strategy.tokens)
        failure = None
        outcome = {}
        try:
            if generated and instruction is None:
                failure = "InvalidGeneratedInstruction"
                if directive.operation == "propose" and not board.feedback_repair:
                    board.status, board.reason = "unresolved", failure
            else:
                outcome = self._apply(board, directive, strategy, prefix, instruction, generated=generated)
        except (BudgetExceeded, AttemptFailed) as exc:
            failure = type(exc).__name__
            if directive.operation == "propose" and not board.feedback_repair:
                board.status, board.reason = "unresolved", failure
        finally:
            board.budget.ceiling = None
        charged = board.budget.committed_tokens - offset
        if (board.budget.pending or board.budget.violations or charged > strategy.tokens
                or board.budget.committed_tokens > board.budget.token_limit):
            raise FatalRunError("ADMA action token contract violated")
        board.last_result = action_result(board, directive, before_version, outcome, failure)
        if board.feedback_repair:
            if guidance_rejection:
                board.last_result["guidance_rejection"] = guidance_rejection
            self._record_feedback(board, directive, outcome, instruction, failure)
        return dict(before_sha256=before, after_sha256=digest(board.snapshot()), outcome=outcome,
                    action_feedback=board.last_result,
                    charged_tokens=charged, failure=failure)

    @staticmethod
    def _record_feedback(board, directive, outcome, instruction, failure):
        report = board.last_result
        if instruction:
            report["instruction"] = instruction
        op = directive.operation
        if not failure:
            if op == "challenge" and outcome["issues"]:
                report["new_check"] = digest([
                    (board.issues[key].failure_condition.casefold(), board.issues[key].check_method.casefold())
                    for key in outcome["issues"]])
            elif op == "verify" and report["finding"].get("available"):
                finding = board.evidence[outcome["evidence_id"]].finding
                report["new_check"] = digest([finding.get("expression"), finding.get("result")])
            elif op == "review_revision" and outcome["disposition"] == "withdraw":
                report["new_check"] = digest(["withdraw", directive.target])
            elif op == "arbitrate" and outcome["registered"] and report["verdict"] in {"reject", "defer"}:
                report["new_check"] = digest([report["verdict"], report["reason"].casefold()])
            elif directive.role == "coordinator" and outcome.get("next_check") and outcome["refs"]:
                report["new_check"] = digest(["coordinator", outcome["next_check"].casefold()])
        board.feedback_history.append(dict(report))

    def run(self, view, policy, prefix, *, exploration_seed=None, trace_path=None,
            record_critic=False, role_versions=None, opponents=None, initial_board=None,
            capture=None, enable_instructions=True, recovery_proposals=0, coordinator_assist=False,
            adaptive_arbitration=False):
        if (type(recovery_proposals) is not int or not 0 <= recovery_proposals <= 16
                or (recovery_proposals and initial_board is not None)):
            raise ValueError("Invalid fresh-rollout recovery limit")
        if initial_board is not None and (record_critic or initial_board.view.fingerprint() != view.fingerprint()
                                          or initial_board.budget.token_limit != self.token_limit
                                          or initial_board.budget.limit != self.call_limit):
            raise ValueError("Invalid shared prefix for evaluation")
        if role_versions is not None and not record_critic:
            raise ValueError("Role version overrides require a training trace")
        versions = (dict(role_versions) if role_versions is not None else {
            role: digest([self.gateway.clients[role].config.model, self.gateway.prompt_sha256])
            for role in ROLES
        }) if record_critic else None
        if versions is not None and (set(versions) != set(ROLES)
                                     or not all(isinstance(v, str) and 0 < len(v) <= 128 for v in versions.values())):
            raise ValueError("Invalid frozen role versions")
        opponents = dict(opponents or {})
        if opponents and (not record_critic or exploration_seed is None
                          or len(opponents) != 1 or not set(opponents) <= {"proposer", "challenger"}):
            raise ValueError("An audited training episode may freeze one proposer or challenger strategy")
        board = self.new_board(view) if initial_board is None else deepcopy(initial_board)
        if coordinator_assist:
            board.coordinator_assist = True
        if adaptive_arbitration:
            board.adaptive_arbitration = True
        if recovery_proposals:
            board.allow_first_revision = board.allow_recovery = True
            board.rehearing_revision_limit = recovery_proposals
        shared_tokens = board.budget.committed_tokens
        events = []
        policy_sha = policy.fingerprint()
        opponent_shas = {role: snapshot.fingerprint() for role, snapshot in opponents.items()}
        if any(value == policy_sha for value in opponent_shas.values()):
            raise ValueError("Opponent must be a distinct historical policy")
        for role, stamp in opponent_shas.items():
            versions[role] = digest([versions[role], stamp])
        rng = torch.Generator().manual_seed(exploration_seed) if exploration_seed is not None else None
        for step in range(self.max_steps):
            if board.status != "running":
                break
            input_feedback = board.last_result
            critic = global_features(board, events, versions, self.max_steps) if record_critic else None
            schedule = legal(board)
            if enable_instructions and hasattr(policy, "instruct"):
                schedule = repair_route(board, schedule) or schedule
            move, first = policy.select("schedule", board, schedule, rng)
            strategy_policy = opponents.get(move.role, policy)
            use_generator = (enable_instructions and hasattr(policy, "instruct") and move.role in ROLES
                             and (board.feedback_repair or not (
                                 board.coordinator_assist and move.operation == "interpret_round")))
            if use_generator and not hasattr(strategy_policy, "instruct"):
                raise ValueError("A historical role policy must also generate its instruction")
            profiles = generated_strategies(board, move) if use_generator else strategies(board, move)
            profile, second = strategy_policy.select("strategy", board, profiles, rng, directive=move)
            if move.role in opponents:
                second = {**second, "learned": False, "historical_policy_sha256": opponent_shas[move.role]}
            generation = None
            requested_move = None
            if capture is not None:
                capture(step, board, move, profile)
            request = f"{prefix}/{step:03}/{move.role}/{move.operation}"
            if use_generator:
                generation = strategy_policy.instruct(board, move, profile, rng)
                clarification = clarification_action(board, move, generation)
                if clarification:
                    requested_move, move = move, clarification
                    move, first = policy.select("schedule", board, (move,), rng)
                    profile, second = policy.select("strategy", board, strategies(board, move), rng,
                                                    directive=move)
                    result = self.execute(board, move, profile, request + "/clarification")
                else:
                    result = self.execute_generated(board, move, profile, request, generation)
            else:
                result = self.execute(board, move, profile, request)
            events.append(dict(step=step, directive=asdict(move), role=move.role, strategy=asdict(profile),
                               decisions=[first, second], input_feedback=input_feedback, **result))
            if record_critic:
                events[-1]["critic_state"] = critic
            if requested_move is not None:
                events[-1]["clarification_trigger"] = asdict(requested_move)
            elif generation is not None:
                events[-1]["generation"] = generation
        if board.status == "running":
            board.status, board.reason = "unresolved", "step_limit"
        if policy.fingerprint() != policy_sha:
            raise FatalRunError("Policy changed during rollout")
        if any(snapshot.fingerprint() != opponent_shas[role] for role, snapshot in opponents.items()):
            raise FatalRunError("Historical strategy changed during rollout")
        trace = dict(domain=view.domain, base_id=view.base_id, row_id=view.row_id, input_sha256=view.fingerprint(),
                     policy_sha256=policy_sha, exploration_seed=exploration_seed, request_prefix=prefix,
                     protocol_sha256=digest(["adma-central-v2", self.gateway.prompt_sha256, self.token_limit,
                                               self.max_steps, self.call_limit,
                                               {r: c.config.model for r, c in self.gateway.clients.items()}]
                                              + ([recovery_proposals] if recovery_proposals else [])
                                              + (["coordinator-assist-v1"] if board.coordinator_assist else [])
                                              + (["adaptive-arbitration-v2"] if board.adaptive_arbitration else [])
                                              + (["feedback-repair-v2"] if board.feedback_repair else [])
                                              + (["generated-only-v1", self.gateway.generated_prompt_sha256]
                                                 if enable_instructions
                                                 and hasattr(policy, "instruct") else [])),
                     token_limit=self.token_limit, requests=board.budget.used, actual_tokens=board.budget.actual_tokens,
                     charged_tokens=board.budget.committed_tokens, shared_tokens=shared_tokens,
                     status=board.status, reason=board.reason,
                     answer=board.proposals[board.current].candidate.answer if board.status == "accept" else "",
                     final=deepcopy(board.snapshot()), events=events)
        if record_critic:
            trace.update(critic_schema=CRITIC_SCHEMA, role_versions=versions, opponent_policies=opponent_shas)
        if trace_path is not None:
            immutable(trace_path, trace)
        return trace
