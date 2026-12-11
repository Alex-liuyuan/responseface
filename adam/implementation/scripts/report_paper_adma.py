"""Verify all three ADMA experiment outputs and render their measured results."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from core.ledger import file_hash, load


def audit_stage(root, stage, rows, panel, budget, diagnostics):
    found = {row["index"] for row in rows}
    if len(rows) != len(found):
        raise ValueError("Duplicate base-question result")
    for row in rows:
        index = row["index"]
        item = panel[index]
        if (row["domain"], row["base_id"]) != (item["domain"], item["base_id"]):
            raise ValueError("Outcome does not match the frozen panel")
        persisted = load(root / stage / f"{index:04}" / "RESULT.json")
        if row != persisted:
            raise ValueError("Summary differs from the original paired record")
        for arm, values in row["arms"].items():
            if values["charged"] > budget or values["permutations"] != len(item["input"]):
                raise ValueError("Base-question budget or permutation mismatch")
            paths = sorted((root / stage / f"{index:04}").glob(f"row_*/{arm}/TRACE.json"))
            if len(paths) != len(item["input"]):
                raise ValueError("Missing method trace")
            for number, path in enumerate(paths):
                trace = load(path)
                if not 0 <= trace["tokens"] <= trace["charged"] <= budget:
                    raise ValueError("Invalid token totals")
                if arm != "single" and trace["final"]["input_sha256"] != item["input"][number]:
                    raise ValueError("Method trace used a different input")
                counts = diagnostics[arm]
                counts["trajectories"] += 1
                counts["decisions"] += len(trace["events"]) + int(arm != "single")
                if trace["status"] != "accept":
                    counts[f"end:{trace['reason'] or trace['status']}"] += 1
                counts["invalid_instruction"] += sum(
                    "generation" in event and not event["generation"]["valid"] for event in trace["events"])
    return found


def audit_receipts(root):
    result = Counter()
    reused_first = load(root / "PROTOCOL.json").get("first_source") if (root / "PROTOCOL.json").is_file() else None
    for path in root.glob("**/*.intent.json"):
        directory = path.relative_to(root).parts[0]
        if directory == "challenge_evidence_audit":
            continue
        intent = load(path)
        reply = load(path.with_name(path.name.replace(".intent.", ".result.")))
        receipt = load(path.with_name(path.name.replace(".intent.", ".token_receipt.")))
        if intent["request"]["temperature"] != 0 or intent["request"]["enable_thinking"]:
            raise ValueError("Provider request varied the decoding configuration")
        if reply["fatal"]:
            raise ValueError("Provider returned a fatal request error")
        if intent["request"]["max_tokens"] != receipt["output_limit"]:
            raise ValueError("Output limit does not match the reservation")
        usage = receipt["actual_usage"]
        if usage:
            if (usage != reply["usage"] or usage["prompt_tokens"] > receipt["input_upper_bound"]
                    or usage["completion_tokens"] > receipt["output_limit"]):
                raise ValueError("Provider usage failed reconciliation")
            result["actual_tokens"] += usage["total_tokens"]
        else:
            result["unknown_reserved_tokens"] += receipt["input_upper_bound"] + receipt["output_limit"]
        if reused_first and directory == "first":
            result["reused_first_calls"] += 1
            result["reused_first_tokens"] += usage["total_tokens"] if usage else 0
        else:
            result["physical_calls"] += 1
    return result


def pct(value):
    return f"{value * 100:+.2f}"


def interval(value):
    low, high = value
    return f"[{pct(low)}, {pct(high)}]"


def paired_sign_flip(values):
    observed = abs(sum(values))
    distribution = Counter({0: 1})
    pairs = 0
    for value in values:
        if value == 0:
            continue
        updated = Counter()
        for total, count in distribution.items():
            updated[total + value] += count
            updated[total - value] += count
        distribution = updated
        pairs += 1
    return sum(count for value, count in distribution.items() if abs(value) >= observed) / (2**pairs)


def factorial_tests(rows):
    effects = {"routing": [], "guidance": []}
    for row in rows:
        fixed, guidance, routing, complete = (
            int(row["arms"][arm]["correct"]) for arm in
            ("rule_fixed", "rule_generated", "learned_fixed", "learned_generated"))
        effects["routing"].append(routing + complete - fixed - guidance)
        effects["guidance"].append(guidance + complete - fixed - routing)
    raw = {name: paired_sign_flip(values) for name, values in effects.items()}
    first, second = sorted(raw, key=raw.get)
    adjusted = {first: min(1.0, 2 * raw[first])}
    adjusted[second] = max(adjusted[first], raw[second])
    return raw, adjusted


def costs_table(rows, names, diagnostics):
    lines = ["", "| 方法 | 基础题提交数 | 每题实际 Token | 每题调用数 | 每题中位分支耗时（秒） | 每条轨迹决策步 |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for arm, name in names.items():
        samples = [row["arms"][arm] for row in rows]
        counts = diagnostics[arm]
        n = len(samples)
        steps = f"{counts['decisions'] / counts['trajectories']:.2f}" if arm != "single" else "—"
        lines.append(f"| {name} | {sum(r['submitted'] for r in samples)}/{n} | "
                     f"{sum(r['tokens'] for r in samples) / n:,.0f} | {sum(r['calls'] for r in samples) / n:.2f} | "
                     f"{median(r['elapsed_ms'] for r in samples) / 1000:.2f} | {steps} |")
    lines += ["", "四角色分支从共享首答后计时，包含本地控制器推理。调用数与 Token 包含共享首答。", "",
              "| 方法 | 排列级未提交原因及计数 | 无效的生成指令 |", "| --- | --- | ---: |"]
    for arm, name in names.items():
        counts = diagnostics[arm]
        endings = ", ".join(f"`{reason.removeprefix('end:')}` {count}" for reason, count in sorted(counts.items())
                            if reason.startswith("end:"))
        lines.append(f"| {name} | {endings or '—'} | {counts['invalid_instruction']} |")
    return lines


def render(root):
    protocol = load(root / "PROTOCOL.json")
    one = load(root / "EXPERIMENT_1.json")
    two = load(root / "EXPERIMENT_2.json")
    three = load(root / "EXPERIMENT_3.json")
    panel = protocol["panel"]
    budget = protocol["budget"]
    main_diagnostics, challenge_diagnostics = defaultdict(Counter), defaultdict(Counter)
    first = audit_stage(root, "experiment_1", one["rows"], panel, budget, main_diagnostics)
    second = audit_stage(root, "experiment_2", two["rows"], panel, budget, challenge_diagnostics)
    cross = [{"index": row["index"], "domain": row["domain"], "base_id": row["base_id"],
              "initial_correct": row["initial_correct"],
              "arms": {arm: row["arms"][arm] for arm in ("rule_generated", "learned_fixed")}}
             for row in three["rows"]]
    last = audit_stage(root, "experiment_3", cross, panel, budget, main_diagnostics)
    if first != last or first != set(range(len(panel))) or second != set(load(root / "CHALLENGE_PANEL.json")["indices"]):
        raise ValueError("An experiment has not completed its frozen panel")
    costs = audit_receipts(root)
    expected = {
        "single": "强单模型", "rule_fixed": "强规则调度与固定指令", "learned_generated": "完整学习控制",
        "rule_generated": "强规则调度与生成指令", "learned_fixed": "学习调度与固定指令",
    }
    lines = ["# ADMA 三项实验运行结果", "",
             f"运行类型为 {protocol['run_type']}。按预先固定的 {len(panel)} 道基础题评分，每组每题预算 {budget:,} Token。",
             f"共核对 {costs['physical_calls']:,} 个新调用和 "
             f"{costs['actual_tokens'] - costs['reused_first_tokens']:,} 个新增 Token。 "
             f"复用首答对应 {costs['reused_first_calls']:,} 个原始调用和 {costs['reused_first_tokens']:,} 个 Token。",
             f"未得到用量的保守预留为 {costs['unknown_reserved_tokens']:,} Token。", "",
             "## 实验一　同预算配对",
             "", "| 方法 | 正确正式提交 | 提交数 | 逻辑调用 | 实际 Token |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for arm, result in one["totals"].items():
        lines.append(f"| {expected[arm]} | {result['correct']}/{len(panel)} | {result['submitted']} | "
                     f"{result['calls']:,} | {result['tokens']:,} |")
    effect = one["learning_vs_rule"]
    lines.extend(["", f"完整学习控制减强规则为 {pct(effect['difference'])} 个百分点，95% 区间 "
                  f"{interval(effect['interval'])}，配对 {effect['wins']} 胜 {effect['losses']} 负。"
                  f"精确配对检验 p = {effect['p_exact']:.4g}。", "",
                  "| 数据集 | 基础题 | 强单模型 | 强规则四角色 | 学习控制四角色 |",
                  "| --- | ---: | ---: | ---: | ---: |"])
    for domain in sorted({row["domain"] for row in one["rows"]}):
        rows = [row for row in one["rows"] if row["domain"] == domain]
        counts = [sum(row["arms"][arm]["correct"] for row in rows)
                  for arm in ("single", "rule_fixed", "learned_generated")]
        lines.append(f"| {domain} | {len(rows)} | " + " | ".join(map(str, counts)) + " |")
    lines.extend(costs_table(one["rows"], {arm: expected[arm] for arm in one["totals"]}, main_diagnostics))
    lines.extend(["", "## 实验二　挑战指令干预",
                  "", "| 初稿层 | 题数 | 固定指令正确提交 | 生成指令正确提交 | 差值与 95% 区间 | 配对胜 / 负 | 精确 p 值 |",
                  "| --- | ---: | ---: | ---: | --- | ---: | ---: |"])
    for label, group in two["strata"].items():
        contrast = group["effect"]
        fixed = group["totals"]["fixed_challenge"]
        dynamic = group["totals"]["generated_challenge"]
        lines.append(f"| {'初稿错误' if label == 'initial_wrong' else '初稿正确'} | {group['n']} | "
                     f"{fixed['correct']} | {dynamic['correct']} | {pct(contrast['difference'])} "
                     f"{interval(contrast['interval'])} | {contrast['wins']} / {contrast['losses']} | "
                     f"{contrast['p_exact']:.4g} |")
    if protocol["run_type"].startswith(("development", "preflight")):
        lines += ["", "开发面板的分层重采样区间反映这批题目的经验分布。"
                  "每层只有一道题时，区间可以退化成一个点。"]
    reviewed = root / "challenge_evidence_audit" / "RESULTS.json"
    if reviewed.exists():
        audit = load(reviewed)
        lines.extend(["", "下表使用隐藏方法身份的模型评估，按基础题汇总有效异议和无依据异议。", "",
                      "| 初稿层 | 指令 | 至少一条有效异议 | 至少一条无依据异议 | 审核未完成 |",
                      "| --- | --- | ---: | ---: | ---: |"])
        for label, selected_arm in (("错误", "wrong"), ("正确", "correct")):
            for arm, description in (("fixed_challenge", "固定"), ("generated_challenge", "生成")):
                row = audit["totals"][f"{arm}_{selected_arm}"]
                base = row["base_questions"]
                lines.append(f"| {label} | {description} | {row['any_material']}/{base} | "
                             f"{row['any_unsupported']}/{base} | {row['incomplete']} |")
    else:
        lines.extend(["", "逐题记录保留提出的异议及其回包。有效反证及误挑战的判断需要按原始证据复核。"])
    lines.extend(costs_table(two["rows"], {"fixed_challenge": "固定挑战指令", "generated_challenge": "生成挑战指令"},
                             challenge_diagnostics))
    lines.extend(["",
                  "## 实验三　调度和指令消融", "",
                  "| 调度 | 固定指令正确提交 | 生成指令正确提交 |", "| --- | ---: | ---: |"])
    for label, left, right in (("强规则", "rule_fixed", "rule_generated"),
                               ("学习", "learned_fixed", "learned_generated")):
        lines.append(f"| {label} | {three['totals'][left]['correct']}/{len(panel)} | "
                     f"{three['totals'][right]['correct']}/{len(panel)} |")
    raw_p, adjusted_p = factorial_tests(three["rows"])
    for name, value in three["effects"].items():
        label = {"routing": "调度平均效应", "guidance": "指令平均效应", "interaction": "交互效应"}[name]
        summary = f"{label}为 {pct(value['effect'])} 个百分点，95% 区间 {interval(value['interval'])}。"
        if name in raw_p:
            summary += f"逐题符号翻转检验 p = {raw_p[name]:.4g}，Holm 校正后 p = {adjusted_p[name]:.4g}。"
        lines += ["", summary]
    lines.extend(costs_table(three["rows"], {arm: expected[arm] for arm in three["totals"]}, main_diagnostics))
    lines += ["", "汇总源文件校验值", ""]
    for path in sorted(root.glob("EXPERIMENT_*.json")):
        lines.append(f"- {path.name} `{file_hash(path)}`")
    (root / "REPORT.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    render(parser.parse_args().run_directory)
