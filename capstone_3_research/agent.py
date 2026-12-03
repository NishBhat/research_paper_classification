"""Capstone 3 (Research): ReAct loop that screens papers by latency, F1, Pareto optimality, and integrity."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
import requests
from dotenv import load_dotenv

try:
    from .ingest import ingest_domain_kb
    from .memory import EpisodicMemory
    from .tools import TOOL_REGISTRY
except ImportError:
    from ingest import ingest_domain_kb
    from memory import EpisodicMemory
    from tools import TOOL_REGISTRY

DEFAULT_GROQ_MODEL = "qwen/qwen3.8-27b"


def _llm_decide(goal: str, trace: list[dict], precedents: list[dict]) -> dict:
    load_dotenv()
    key = os.environ.get("GROQ_API_KEY", "").strip()
    if not key or key == "gsk_replace_with_your_real_key":
        raise RuntimeError("Missing GROQ_API_KEY; use --mock-llm offline.")
    model = os.environ.get("GROQ_MODEL", DEFAULT_GROQ_MODEL).strip() or DEFAULT_GROQ_MODEL
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Output ONLY a single raw JSON object starting with '{' and ending with '}'. "
                    "Never write text outside JSON. "
                    'Schema: {"thought": "...", "tool": "list_dir|read_papers|query_standards|rank_integrity_and_citations|compute_pareto_frontier|write_report|FINAL_ANSWER", "args": {...}}. '
                    "Tools: list_dir(directory), read_papers(filepath), query_standards(query_text), "
                    "rank_integrity_and_citations(filepath), compute_pareto_frontier(filepath), write_report(filepath, content), FINAL_ANSWER(). "
                    "Use relative workspace paths (e.g. 'data/paper_abstracts.json', 'out/research_report.md') and keep report under 220 words."
                ),
            },
            {"role": "user", "content": json.dumps({"goal": goal, "precedents": precedents, "trace": trace[-6:]})},
        ],
        "temperature": 0.1,
        "max_tokens": 650,
        "response_format": {"type": "json_object"},
    }
    if "qwen" in model.lower():
        payload["reasoning_effort"] = "none"
    resp = None
    for attempt in range(4):
        req_body = dict(payload)
        if attempt >= 1 and resp is not None and resp.status_code == 400:
            req_body["messages"] = payload["messages"] + [
                {"role": "user", "content": "Return ONLY a valid JSON object starting with '{'. No prose."}
            ]
            req_body["max_tokens"] = 750
        resp = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json=req_body,
            timeout=30,
        )
        if resp.status_code not in (400, 429) or attempt == 3:
            break
        wait_s = min(float(resp.headers.get("Retry-After", 4 * (attempt + 1))), 25.0) if resp.status_code == 429 else 1.0
        time.sleep(wait_s)
    resp.raise_for_status()
    raw = resp.json()["choices"][0]["message"]["content"].strip()
    start, end = raw.find("{"), raw.rfind("}")
    return json.loads(raw[start : end + 1] if start != -1 and end > start else raw)


def _mock_decide(step: int, trace: list[dict], precedents: list[dict], papers_rel: str) -> dict:
    warm = any("paper_abstracts" in p["lesson"] or "data/" in p["lesson"] for p in precedents)
    last_obs = trace[-1]["observation"] if trace else {}

    if warm and step == 1:
        return {"thought": "Recalled AAR precedent: read research JSON directly.", "tool": "read_papers", "args": {"filepath": papers_rel}}
    if not warm:
        if step == 1:
            return {"thought": "Open default root paper index.", "tool": "read_papers", "args": {"filepath": "missing_papers.json"}}
        if step == 2 and not last_obs.get("ok"):
            return {"thought": "Recover from FileNotFoundError by inspecting data/.", "tool": "list_dir", "args": {"directory": "data"}}
        if step == 3:
            entries = [e for e in last_obs.get("entries", []) if e.endswith(".json")]
            target = papers_rel if (papers_rel != "data/paper_abstracts.json") else f"data/{entries[0]}" if entries else papers_rel
            return {"thought": f"Inspect discovered literature file {target}.", "tool": "read_papers", "args": {"filepath": target}}

    used_tools = {r["tool"] for r in trace if r["observation"].get("ok")}
    paper_obs = next((r["observation"] for r in reversed(trace) if r["tool"] == "read_papers" and r["observation"].get("ok")), {})
    active_file = paper_obs.get("filepath", papers_rel)

    if "query_standards" not in used_tools:
        return {"thought": "Check target latency, F1, and integrity benchmark rules.", "tool": "query_standards", "args": {"query_text": "latency_ms f1_score plagiarism similarity threshold"}}
    if "compute_pareto_frontier" not in used_tools:
        return {"thought": "Compute Pareto-optimal latency vs F1 frontier.", "tool": "compute_pareto_frontier", "args": {"filepath": active_file}}
    if "rank_integrity_and_citations" not in used_tools:
        return {"thought": "Rank studies by similarity ceiling and citation impact.", "tool": "rank_integrity_and_citations", "args": {"filepath": active_file}}

    records = paper_obs.get("records", [])
    quarantined = paper_obs.get("quarantined", [])
    pareto_obs = next((r["observation"] for r in reversed(trace) if r["tool"] == "compute_pareto_frontier" and r["observation"].get("ok")), {})
    integrity_obs = next((r["observation"] for r in reversed(trace) if r["tool"] == "rank_integrity_and_citations" and r["observation"].get("ok")), {})

    qualified = [r["paper_id"] for r in records if float(r.get("latency_ms", 999)) <= 50.0 and float(r.get("f1_score", 0)) >= 0.85]
    pareto_ids = [p["paper_id"] for p in pareto_obs.get("pareto_frontier", [])]
    flagged_ids = [f["paper_id"] for f in integrity_obs.get("flagged_studies", [])]
    top_verified = [
        f"{s['paper_id']} (sim={s['integrity']['similarity_pct']}%, cites/yr={s['impact']['citations_per_year']}, TRL={s['quality']['trl']})"
        for s in integrity_obs.get("ranked_studies", [])[:3]
    ]

    title_map = {r["paper_id"]: r.get("title", "Untitled") for r in records}
    pareto_rows = "\n".join(
        f"| `{p['paper_id']}` | {p['title']} | {p['latency_ms']} ms | {p['f1_score']:.2f} | {p['tier']} |"
        for p in pareto_obs.get("pareto_frontier", [])
    ) or "| — | None | — | — | — |"

    verified_rows = "\n".join(
        f"| `{s['paper_id']}` | {s['title']} | {s['integrity']['similarity_pct'] if s['integrity']['similarity_pct'] is not None else 'N/A'}% | "
        f"{s['impact']['citation_count'] if s['impact']['citation_count'] is not None else 'N/A'} ({s['impact']['citations_per_year'] or 'N/A'}/yr) | "
        f"TRL-{s['quality']['trl'] or '?'} ({s['quality']['reproducibility']}) |"
        for s in integrity_obs.get("ranked_studies", [])[:5]
    ) or "| — | None | — | — | — |"

    flagged_rows = "\n".join(
        f"| `{f['paper_id']}` | {f['title']} | {f['integrity']['similarity_pct']}% | `{f['integrity']['status']}` |"
        for f in integrity_obs.get("flagged_studies", [])
    ) or "| — | None | — | — |"

    quarantined_rows = "\n".join(
        f"| `{q.get('paper_id', 'UNKNOWN')}` | `{q.get('reason', 'invalid')}` |"
        for q in quarantined
    ) or "| — | None |"

    report = (
        "# Multi-Dimensional Edge ECE Literature Benchmark Report\n\n"
        "> **Disclaimer:** Evaluated on synthetic/demo records. Similarity thresholds are illustrative screening rules requiring human review.\n\n"
        "## Executive Summary\n"
        f"- **Valid Studies Evaluated:** {len(records)} | **SLA-Qualified (`<=50 ms`, `F1 >= 0.85`):** {len(qualified)} | **Quarantined:** {len(quarantined)}\n"
        f"- **All SLA-Qualified IDs:** {', '.join(f'`{pid}`' for pid in qualified) if qualified else 'None'}\n\n"
        "## 1. Technical Performance & Pareto Frontier\n"
        "| Paper ID | Study Title | Latency | F1 Score | Deployment Tier |\n"
        "| :--- | :--- | :---: | :---: | :--- |\n"
        f"{pareto_rows}\n\n"
        "## 2. Top Verified Studies (Integrity, Impact & Quality)\n"
        "| Paper ID | Study Title | Similarity | Citations (Rate) | Readiness & Reproducibility |\n"
        "| :--- | :--- | :---: | :---: | :--- |\n"
        f"{verified_rows}\n\n"
        "## 3. Integrity Review Flags & Quarantined Records\n"
        "### Flagged for Human Integrity Review\n"
        "| Paper ID | Study Title | Similarity | Flag Reason |\n"
        "| :--- | :--- | :---: | :--- |\n"
        f"{flagged_rows}\n\n"
        "### Quarantined Data Faults\n"
        "| Paper ID | Quarantine Reason |\n"
        "| :--- | :--- |\n"
        f"{quarantined_rows}\n\n"
        "## 4. Roadmap & Future Architecture Extensions\n"
        "- **Live PDF Ingestion:** Parse downloaded IEEE/arXiv PDFs (`pypdf`/`pymupdf`) into structured JSON records.\n"
        "- **Scholarly API Enrichment:** Query Semantic Scholar / OpenAlex APIs for live citation velocity and retraction status.\n"
        "- **Advanced Quality Metrics:** Field-Weighted Citation Impact (FWCI), citation sentiment, and automated methodology scoring.\n"
    )
    return {
        "thought": "Write the synthesized multi-dimensional ECE literature benchmark report.",
        "tool": "write_report",
        "args": {"filepath": "out/research_report.md", "content": report},
    }


def run_agent(
    goal: str,
    workdir: Path | None = None,
    db_dir: Path | None = None,
    papers_rel: str = "data/paper_abstracts.json",
    max_steps: int = 12,
    mock_llm: bool = False,
) -> dict:
    workdir = workdir or Path(__file__).resolve().parent
    db_dir = db_dir or (workdir / "capstone_memory")
    ingest_domain_kb(workdir / "data", db_dir)
    mem = EpisodicMemory(db_dir)
    precedents = mem.recall(goal)

    trace: list[dict] = []
    for step in range(1, max_steps + 1):
        t0 = time.perf_counter()
        decision = _mock_decide(step, trace, precedents, papers_rel) if mock_llm else _llm_decide(goal, trace, precedents)
        tool = decision["tool"]
        args = decision.get("args", {})
        if tool == "FINAL_ANSWER":
            break
        fn = TOOL_REGISTRY.get(tool)
        if fn is None:
            obs = {"ok": False, "error": "UnknownTool"}
        else:
            try:
                obs = fn(workdir, **args)
            except Exception as exc:
                obs = {"ok": False, "error": type(exc).__name__, "detail": str(exc)}
        status = "ok" if obs.get("ok") else "error"
        if status == "ok" and any(e["status"] == "error" for e in trace):
            status = "recovered"
        trace.append({
            "step": step,
            "thought": decision.get("thought", ""),
            "tool": tool,
            "args": args,
            "status": status,
            "observation": obs,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2),
        })
        if tool == "write_report" and obs.get("ok"):
            break

    trace_path = workdir / "trace.jsonl"
    trace_path.write_text("\n".join(json.dumps(r) for r in trace) + "\n", encoding="utf-8")
    lesson = f"Inspect '{papers_rel}' in data/ directly before running Pareto and integrity benchmarks."
    mem.store_aar(goal, lesson, len(trace))
    return {"goal": goal, "steps": len(trace), "recalled": len(precedents), "trace_path": str(trace_path)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("goal", nargs="?", default="Synthesize edge ECE literature benchmarks and flag production studies.")
    ap.add_argument("--papers", default="data/paper_abstracts.json")
    ap.add_argument("--mock-llm", action="store_true")
    args = ap.parse_args()
    print(json.dumps(run_agent(args.goal, papers_rel=args.papers, mock_llm=args.mock_llm), indent=2))
