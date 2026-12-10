"""Изолированная оценка без .env: pytest + машинно читаемые результаты каждого случая."""
import json
import argparse
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--acceptance", action="store_true", help="Приёмка одного задания и повторного открытия результата")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = root / ("artifacts/evals/sales-agent-acceptance" if args.acceptance else "artifacts/evals/sales-agent")
    output.mkdir(parents=True, exist_ok=True)
    xml = output / "results.xml"
    suites = ["sales_agent_eval", "sales_kb_eval", "forecaster", "forecast_calibration", "forecast_exports",
              "product_jobs", "tool_contracts", "product_eval", "knowledge_base", "hybrid_retrieval", "report"]
    command = [sys.executable, str(root / "scripts/check_backend.py"),
               *(f"tests/test_{name}.py" for name in suites), "-q", "--tb=short", f"--junitxml={xml}"]
    if args.acceptance:
        command += ["-k", "release_acceptance or tool_failure_no_success or incomplete_completed_snapshot or "
                    "result_question_cannot_replace or unavailable_job_status or ru_en_identical_facts or "
                    "intent_does_not_cross_owner or report_is_owned_offline or csv_retains_snapshot or legacy_and_pending_jobs"]
    if xml.exists():
        xml.unlink()
    result = subprocess.run(command, cwd=root)
    cases = []
    if xml.exists():
        for case in ET.parse(xml).iter("testcase"):
            state = next((tag for tag in ("failure", "error", "skipped") if case.find(tag) is not None), "passed")
            cases.append({"suite": case.get("classname"), "case": case.get("name"), "status": state,
                          "seconds": float(case.get("time", 0))})
    report = {"evaluation": "isolated offline behavior + existing real forecasting engine",
              "live_llm_quality_measured": False, "before_after_quality_comparison": False,
              "exit_code": result.returncode, "total": len(cases),
              "passed": sum(case["status"] == "passed" for case in cases), "cases": cases}
    path = output / "results.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(f"Results: {path}")
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
