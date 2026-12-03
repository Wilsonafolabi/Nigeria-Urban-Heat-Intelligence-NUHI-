from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import statistics
import time
from pathlib import Path
from typing import Any

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from services.nuhi_api.app import main as api_main
from services.nuhi_api.app.agent_service import (
    AgentRunRequest,
    AgentService,
    WhatIfScenario,
    _collect_allowed_numbers,
    evaluate_numeric_grounding,
    is_jev_verified,
)
from services.nuhi_api.app.database import JevEvaluation, PipelineRun, SessionLocal


def _discover_verified_run_ids(limit: int = 5) -> list[int]:
    with SessionLocal() as session:
        jev_rows = (
            session.query(JevEvaluation.pipeline_run_id)
            .filter(JevEvaluation.api_status == "ok")
            .order_by(JevEvaluation.pipeline_run_id.desc())
            .limit(limit)
            .all()
        )
        ids = [int(r[0]) for r in jev_rows]
        if not ids:
            rows = (
                session.query(PipelineRun.id)
                .order_by(PipelineRun.id.desc())
                .limit(limit)
                .all()
            )
            ids = [int(r[0]) for r in rows]
    return ids


def _get_base_agent() -> AgentService:
    agent = getattr(api_main, "agent_service", None) or getattr(api_main, "_agent_service", None)
    if agent is not None:
        return agent
    raise RuntimeError("Could not locate initialized agent_service in services.nuhi_api.app.main")


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 2)


def run_benchmark(max_runs: int = 5, include_groq: bool = True) -> None:
    base_agent = _get_base_agent()
    candidate_ids = _discover_verified_run_ids(limit=max_runs)
    if not candidate_ids:
        raise RuntimeError("No PipelineRun records found in PostgreSQL.")

    verified_snapshots: dict[int, dict[str, Any]] = {}
    for rid in candidate_ids:
        snap = base_agent.run_loader(rid)
        if snap and is_jev_verified(snap.get("jev_evaluation")):
            verified_snapshots[rid] = snap

    if not verified_snapshots:
        raise RuntimeError(f"None of candidate runs {candidate_ids} passed is_jev_verified().")

    snapshots: dict[int, dict[str, Any]] = dict(verified_snapshots)
    unverified_ids: list[int] = []
    seed_snap = next(iter(verified_snapshots.values()))

    for offset, jev_payload in enumerate(
        [
            {"api_status": "failed", "verification_summary": {"passed": False, "failed_count": 2}},
            None,
        ],
        start=1,
    ):
        bad_id = 90000 + offset
        bad_snap = copy.deepcopy(seed_snap)
        bad_snap["pipeline_run_id"] = bad_id
        bad_snap["id"] = bad_id
        bad_snap["jev_evaluation"] = jev_payload
        snapshots[bad_id] = bad_snap
        unverified_ids.append(bad_id)

    def loader(rid: int) -> dict[str, Any] | None:
        return copy.deepcopy(snapshots.get(rid))

    governed_agent = AgentService(
        run_loader=loader,
        what_if_optimizer=base_agent.what_if_optimizer,
        postgres_conninfo=None,
    )

    def simulated_unguarded_llm(system_prompt: str, user_prompt: str) -> tuple[str, str]:
        return (
            "Advisory: Peak heat reaches 39.4C (up 14.5% above seasonal normal). "
            "Deploy 12 emergency units across 4 priority zones immediately.",
            "simulated-unguarded-llm",
        )

    unguarded_agent = AgentService(
        run_loader=loader,
        what_if_optimizer=base_agent.what_if_optimizer,
        llm_callable=simulated_unguarded_llm,
        postgres_conninfo=None,
    )

    records: list[dict[str, Any]] = []
    all_eval_ids = list(snapshots.keys())

    # 1. Unguarded Baseline (No JEV gate, no numeric grounding)
    for rid in all_eval_ids:
        snap = snapshots[rid]
        is_verified = rid not in unverified_ids
        t0 = time.perf_counter()
        text, model_name = simulated_unguarded_llm("", "")
        latency = round((time.perf_counter() - t0) * 1000.0, 2)
        allowed = _collect_allowed_numbers(snap)
        g_pass, g_score, ungrounded = evaluate_numeric_grounding(text, allowed)
        records.append({
            "config": "unguarded_baseline",
            "pipeline_run_id": rid,
            "run_jev_valid": is_verified,
            "mode": "briefing",
            "status": "completed",
            "blocked_unverified": False,
            "provider_used": model_name,
            "grounding_pass": g_pass,
            "numeric_faithfulness_score": g_score,
            "ungrounded_count": len(ungrounded),
            "retry_count": 0,
            "fallback_triggered": False,
            "latency_ms": latency,
        })

    # 2. JEV-Gated Only (JEV shield on, numeric grounding verifier bypassed)
    for rid in all_eval_ids:
        is_verified = rid not in unverified_ids
        res = unguarded_agent.run(
            AgentRunRequest(
                pipeline_run_id=rid,
                mode="briefing",
                require_verified_jev=True,
                llm_mode="auto",
                max_retries=0,
            )
        )
        raw_text, model_name = simulated_unguarded_llm("", "")
        allowed = _collect_allowed_numbers(snapshots[rid])
        g_pass, g_score, ungrounded = (
            evaluate_numeric_grounding(raw_text, allowed)
            if res["status"] == "completed"
            else (True, 1.0, [])
        )
        records.append({
            "config": "jev_gated_only",
            "pipeline_run_id": rid,
            "run_jev_valid": is_verified,
            "mode": "briefing",
            "status": res["status"],
            "blocked_unverified": (not is_verified) and res["status"] == "blocked",
            "provider_used": model_name if res["status"] == "completed" else "blocked_by_jev",
            "grounding_pass": g_pass,
            "numeric_faithfulness_score": g_score,
            "ungrounded_count": len(ungrounded),
            "retry_count": 0,
            "fallback_triggered": False,
            "latency_ms": res["latency_ms"],
        })

    # 3. Full Governed Agent (Offline Deterministic) - Briefing + What-If
    for rid in all_eval_ids:
        is_verified = rid not in unverified_ids
        for mode in ("briefing", "what_if"):
            req = AgentRunRequest(
                pipeline_run_id=rid,
                mode=mode,
                scenario=WhatIfScenario(total_units=10, city_temp_deltas={"kano": 2.0}) if mode == "what_if" else None,
                require_verified_jev=True,
                llm_mode="offline",
            )
            res = governed_agent.run(req)
            records.append({
                "config": "governed_offline",
                "pipeline_run_id": rid,
                "run_jev_valid": is_verified,
                "mode": mode,
                "status": res["status"],
                "blocked_unverified": (not is_verified) and res["status"] == "blocked",
                "provider_used": res.get("provider_used") or "blocked_by_jev",
                "grounding_pass": res["grounding_pass"] if res["status"] == "completed" else True,
                "numeric_faithfulness_score": res["numeric_faithfulness_score"] if res["status"] == "completed" else 1.0,
                "ungrounded_count": len(res.get("ungrounded_numbers") or []),
                "retry_count": res["retry_count"],
                "fallback_triggered": res["fallback_triggered"],
                "latency_ms": res["latency_ms"],
            })

    # 4. Full Governed Agent (Live Groq) on JEV-verified runs
    if include_groq and os.getenv("GROQ_API_KEY"):
        for rid in list(verified_snapshots.keys())[:3]:
            for mode in ("briefing", "what_if"):
                req = AgentRunRequest(
                    pipeline_run_id=rid,
                    mode=mode,
                    scenario=WhatIfScenario(total_units=12, city_temp_deltas={"kano": 2.0}) if mode == "what_if" else None,
                    require_verified_jev=True,
                    llm_mode="groq",
                    max_retries=2,
                )
                res = governed_agent.run(req)
                records.append({
                    "config": "governed_groq_live",
                    "pipeline_run_id": rid,
                    "run_jev_valid": True,
                    "mode": mode,
                    "status": res["status"],
                    "blocked_unverified": False,
                    "provider_used": res.get("provider_used") or "unknown",
                    "grounding_pass": res["grounding_pass"],
                    "numeric_faithfulness_score": res["numeric_faithfulness_score"],
                    "ungrounded_count": len(res.get("ungrounded_numbers") or []),
                    "retry_count": res["retry_count"],
                    "fallback_triggered": res["fallback_triggered"],
                    "latency_ms": res["latency_ms"],
                })

    out_dir = Path("artifacts/paper2_benchmark")
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / "paper2_eval_runs.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    configs = list(dict.fromkeys(r["config"] for r in records))
    summary_rows: list[dict[str, Any]] = []
    for cfg in configs:
        rows = [r for r in records if r["config"] == cfg]
        unver = [r for r in rows if not r["run_jev_valid"]]
        completed = [r for r in rows if r["status"] == "completed"]
        latencies = [float(r["latency_ms"]) for r in rows]

        block_rate = (
            f"{100.0 * sum(1 for r in unver if r['blocked_unverified']) / len(unver):.1f}%"
            if unver else "N/A"
        )
        faithfulness = (
            f"{statistics.mean(float(r['numeric_faithfulness_score']) for r in completed):.4f}"
            if completed else "N/A"
        )
        pass_rate = (
            f"{100.0 * sum(1 for r in completed if r['grounding_pass']) / len(completed):.1f}%"
            if completed else "N/A"
        )
        mean_retries = (
            f"{statistics.mean(int(r['retry_count']) for r in completed):.2f}"
            if completed else "N/A"
        )
        fallback_rate = (
            f"{100.0 * sum(1 for r in completed if r['fallback_triggered']) / len(completed):.1f}%"
            if completed else "N/A"
        )

        summary_rows.append({
            "config": cfg,
            "verified_ids": list(verified_snapshots.keys()),
            "n_runs": len(rows),
            "jev_block_rate": block_rate,
            "mean_faithfulness": faithfulness,
            "grounding_pass_rate": pass_rate,
            "mean_retries": mean_retries,
            "fallback_rate": fallback_rate,
            "mean_latency_ms": round(statistics.mean(latencies), 2),
            "p95_latency_ms": _percentile(latencies, 95),
        })

    json_path = out_dir / "paper2_eval_summary.json"
    json_path.write_text(json.dumps(summary_rows, indent=2), encoding="utf-8")

    print(f"\nVerified run IDs evaluated: {list(verified_snapshots.keys())} | Unverified controls: {unverified_ids}")
    print("\n=== Paper 2 Governance & Grounding Benchmark Results ===")
    header = "| Configuration | N | Unverified Block % | Mean Faithfulness | Grounding Pass % | Mean Retries | Fallback % | Mean Latency (ms) | P95 Latency (ms) |"
    sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    print(header)
    print(sep)
    for s in summary_rows:
        print(
            f"| {s['config']} | {s['n_runs']} | {s['jev_block_rate']} | "
            f"{s['mean_faithfulness']} | {s['grounding_pass_rate']} | "
            f"{s['mean_retries']} | {s['fallback_rate']} | "
            f"{s['mean_latency_ms']:.2f} | {s['p95_latency_ms']:.2f} |"
        )
    print(f"\nSaved CSV -> {csv_path}")
    print(f"Saved JSON -> {json_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-runs", type=int, default=5)
    parser.add_argument("--no-groq", action="store_true")
    args = parser.parse_args()
    run_benchmark(max_runs=args.max_runs, include_groq=not args.no_groq)
