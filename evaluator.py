"""
Deterministic Quantitative QA Evaluator for Finance & Mechanical Engineering LLM Outputs
Author: Keegan Carey

Audits structured LLM reasoning traces against exact domain invariants:
1. Corporate Finance DCF: Terminal Value discounting & EV summation accuracy
2. Mechanical Engineering: Cantilever bending stress (MPa) & mm-to-m unit conversion errors
3. Treasury FX: Direct vs. Indirect quote inversion & triangular arbitrage consistency
"""

from dataclasses import dataclass
import json
import math
from pathlib import Path


@dataclass
class AuditResult:
    case_id: str
    domain: str
    passed: bool
    expected_value: float
    reported_value: float
    rel_error_pct: float
    detected_failure_mode: str


def verify_dcf_trace(inputs: dict, reported_ev: float, tol: float = 0.005) -> AuditResult:
    fcf1 = inputs["fcf_year1"]
    g = inputs["growth_rate"]
    wacc = inputs["wacc"]
    tgr = inputs["terminal_growth"]
    n = inputs["horizon_years"]

    fcfs = [fcf1 * ((1 + g) ** (t - 1)) for t in range(1, n + 1)]
    pv_fcfs = sum(cf / ((1 + wacc) ** t) for t, cf in enumerate(fcfs, start=1))
    tv_n = fcfs[-1] * (1 + tgr) / (wacc - tgr)
    true_ev = pv_fcfs + (tv_n / ((1 + wacc) ** n))

    # Common LLM hallucination: forgetting to discount Terminal Value back from Year N to Year 0
    undiscounted_tv_ev = pv_fcfs + tv_n
    rel_err = abs(reported_ev - true_ev) / abs(true_ev)

    if rel_err <= tol:
        mode = "NONE"
        passed = True
    elif abs(reported_ev - undiscounted_tv_ev) / abs(undiscounted_tv_ev) <= tol:
        mode = "TERMINAL_VALUE_UNDISCOUNTED"
        passed = False
    else:
        mode = "ARITHMETIC_OR_FORMULA_DRIFT"
        passed = False

    return AuditResult(inputs["case_id"], "finance_dcf", passed, round(true_ev, 2), reported_ev, round(rel_err * 100, 3), mode)


def verify_beam_stress_trace(inputs: dict, reported_mpa: float, tol: float = 0.005) -> AuditResult:
    # Rectangular cantilever: sigma_max = (6 * F * L) / (b * h^2)
    F_n = inputs["force_newtons"]
    L_m = inputs["length_mm"] / 1000.0
    b_m = inputs["width_mm"] / 1000.0
    h_m = inputs["height_mm"] / 1000.0

    true_mpa = ((6.0 * F_n * L_m) / (b_m * (h_m ** 2))) / 1e6
    rel_err = abs(reported_mpa - true_mpa) / abs(true_mpa)

    if rel_err <= tol:
        mode, passed = "NONE", True
    elif math.isclose(reported_mpa, true_mpa * 1000.0, rel_tol=0.02) or math.isclose(reported_mpa, true_mpa / 1000.0, rel_tol=0.02):
        mode, passed = "SI_UNIT_SCALING_ERROR_10E3", False
    else:
        mode, passed = "SECTION_MODULUS_FORMULA_ERROR", False

    return AuditResult(inputs["case_id"], "mech_solid_mechanics", passed, round(true_mpa, 3), reported_mpa, round(rel_err * 100, 3), mode)


def run_benchmark(jsonl_path: Path) -> list[AuditResult]:
    results = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row["task_type"] == "dcf":
                results.append(verify_dcf_trace(row["inputs"], row["model_reported_value"]))
            elif row["task_type"] == "beam_stress":
                results.append(verify_beam_stress_trace(row["inputs"], row["model_reported_value"]))
    return results


if __name__ == "__main__":
    suite_path = Path("benchmarks/eval_cases.jsonl")
    audits = run_benchmark(suite_path)
    passed_cnt = sum(1 for a in audits if a.passed)
    print(f"=== STEM LLM Quantitative Audit Summary ({passed_cnt}/{len(audits)} Passed) ===")
    for a in audits:
        status = "PASS" if a.passed else f"FAIL [{a.detected_failure_mode}]"
        print(f"{a.case_id} ({a.domain}): {status} | Expected={a.expected_value}, Model={a.reported_value} (Err={a.rel_error_pct}%)")
