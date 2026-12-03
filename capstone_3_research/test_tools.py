"""Capstone 3 (Research): Test path recovery, null quarantine, custom tools, fault guards, and memory speedup."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from capstone_3_research.agent import run_agent
from capstone_3_research.tools import (
    TOOL_REGISTRY,
    compute_pareto_frontier,
    rank_integrity_and_citations,
    read_papers,
    write_report,
)


def test_research_synthesis_self_heal_and_recall(tmp_path: Path):
    shutil.copytree(Path(__file__).resolve().parent / "data", tmp_path / "data")
    goal = "Synthesize edge ECE literature benchmarks and flag production studies."
    r1 = run_agent(goal, workdir=tmp_path, mock_llm=True)
    trace1 = [json.loads(line) for line in (tmp_path / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(row["status"] == "error" for row in trace1)
    assert any(row["status"] == "recovered" for row in trace1)
    report_path = tmp_path / "out" / "research_report.md"
    assert report_path.exists()
    report_text = report_path.read_text(encoding="utf-8")
    assert "Pareto Frontier" in report_text

    r2 = run_agent(goal, workdir=tmp_path, mock_llm=True)
    assert r2["recalled"] >= 1
    assert r2["steps"] < r1["steps"]

    (tmp_path / "data" / "nan_paper.json").write_text('[{"paper_id": "P1", "latency_ms": null, "f1_score": 0.9}]', encoding="utf-8")
    res = read_papers(tmp_path, "data/nan_paper.json")
    assert res["ok"] is True and len(res["quarantined"]) == 1


def test_custom_tools_pareto_and_integrity(tmp_path: Path):
    assert len(TOOL_REGISTRY) >= 6
    shutil.copytree(Path(__file__).resolve().parent / "data", tmp_path / "data")

    pareto = compute_pareto_frontier(tmp_path, "data/paper_abstracts.json")
    assert pareto["ok"] is True
    frontier_ids = [p["paper_id"] for p in pareto["pareto_frontier"]]
    dominated_ids = [p["paper_id"] for p in pareto["dominated_qualified"]]
    # ECE-2026-201 (8.4ms, 0.92) dominates ECE-2026-207 (11.7ms, 0.91) and ECE-2025-101 (14.2ms, 0.94) is non-dominated
    assert "ECE-2026-201" in frontier_ids
    assert "ECE-2025-103" in frontier_ids
    assert "ECE-2026-207" in dominated_ids

    integrity = rank_integrity_and_citations(tmp_path, "data/paper_abstracts.json")
    assert integrity["ok"] is True
    flagged_ids = [f["paper_id"] for f in integrity["flagged_studies"]]
    assert "ECE-2026-208" in flagged_ids
    assert len(integrity["quarantined_integrity"]) >= 1


def test_fault_hardening_guards(tmp_path: Path):
    shutil.copytree(Path(__file__).resolve().parent / "data", tmp_path / "data")

    # 1. Path traversal guard
    traversal = read_papers(tmp_path, "../../.env")
    assert traversal["ok"] is False and traversal["error"] == "PermissionError"
    write_escape = write_report(tmp_path, "../escape.md", "bad")
    assert write_escape["ok"] is False and write_escape["error"] == "PermissionError"

    # 2. Malformed JSON guard
    (tmp_path / "data" / "broken.json").write_text("{not valid json", encoding="utf-8")
    bad_json = read_papers(tmp_path, "data/broken.json")
    assert bad_json["ok"] is False and bad_json["error"] == "JSONDecodeError"

    # 3. Missing file with hints
    missing = read_papers(tmp_path, "data/does_not_exist.json")
    assert missing["ok"] is False and missing["error"] == "FileNotFoundError"
    assert "data/paper_abstracts.json" in missing["hints"]
