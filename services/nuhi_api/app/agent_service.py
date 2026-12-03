from __future__ import annotations

import copy
import json
import os
import re
import time
import uuid
from typing import Any, Callable, Literal, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ConfigDict, Field


DEFAULT_GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
UNICODE_DASH_RE = re.compile(r"[\u2010\u2011\u2012\u2013\u2014\u2015\u2212]")
ISO_DATE_RE = re.compile(r"\b\d{4}[-/]\d{2}[-/]\d{2}\b")
MONTH_NAME_PATTERN = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
)
WRITTEN_DATE_RE = re.compile(
    rf"\b(?:{MONTH_NAME_PATTERN}\s+\d{{1,2}}(?:st|nd|rd|th)?(?:,?\s+\d{{4}})?|"
    rf"\d{{1,2}}(?:st|nd|rd|th)?\s+{MONTH_NAME_PATTERN}(?:,?\s+\d{{4}})?)\b",
    re.IGNORECASE,
)
LIST_PREFIX_RE = re.compile(r"(?m)^\s*\d+[.)]\s+")
NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_.])-?\d+(?:\.\d+)?(?![0-9]|\.\d)")


class WhatIfScenario(BaseModel):
    model_config = ConfigDict(extra="forbid")

    total_units: int | None = Field(
        default=None,
        ge=0,
        le=200,
        description="Optional counterfactual total mobile cooling/relief units.",
    )
    city_temp_deltas: dict[str, float] = Field(
        default_factory=dict,
        description="Optional per-city temperature shock in Celsius, e.g. {'kano': 2.0}.",
    )


class AgentRunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pipeline_run_id: int = Field(ge=1)
    user_query: str = Field(
        default="Generate an operational heat-alert and resource-allocation briefing.",
        min_length=3,
        max_length=1000,
    )
    mode: Literal["briefing", "what_if"] = "briefing"
    scenario: WhatIfScenario | None = None
    thread_id: str | None = None
    require_verified_jev: bool = True
    llm_mode: Literal["auto", "groq", "offline"] = "auto"
    max_retries: int = Field(default=2, ge=0, le=3)


class AgentState(TypedDict, total=False):
    pipeline_run_id: int
    user_query: str
    mode: Literal["briefing", "what_if"]
    scenario: dict[str, Any] | None
    require_verified_jev: bool
    llm_mode: Literal["auto", "groq", "offline"]
    max_retries: int

    run_snapshot: dict[str, Any]
    jev_verified: bool
    gate_error: str | None

    what_if_result: dict[str, Any] | None

    draft_narrative: str
    final_narrative: str
    provider_used: str
    model_used: str
    retry_count: int
    grounding_pass: bool
    numeric_faithfulness_score: float
    ungrounded_numbers: list[str]
    fallback_triggered: bool
    latency_ms: float


def is_jev_verified(jev_record: dict[str, Any] | None) -> bool:
    """Checks whether a persisted JEV evaluation passed verification."""
    if not jev_record:
        return False
    api_status = str(jev_record.get("api_status", "")).lower()
    if api_status not in {"ok", "success", "succeeded", "completed", "verified"}:
        return False

    summary = jev_record.get("verification_summary")
    if isinstance(summary, dict):
        for key in ("passed", "all_passed", "verified", "is_valid"):
            if key in summary:
                return bool(summary[key])
        failed = summary.get("failed_count", summary.get("failed", 0))
        if isinstance(failed, (int, float)) and failed > 0:
            return False
    return True


def _collect_allowed_numbers(
    run_snapshot: dict[str, Any],
    what_if_result: dict[str, Any] | None = None,
    scenario: dict[str, Any] | None = None,
) -> set[float]:
    """Collects all ground-truth numeric values permitted in the agent response."""
    allowed: set[float] = {0.0, 1.0}

    def add_num(val: Any) -> None:
        if isinstance(val, bool) or val is None:
            return
        if isinstance(val, (int, float)):
            fval = float(val)
            allowed.add(fval)
            allowed.add(abs(fval))
            allowed.add(round(fval, 1))
            allowed.add(round(fval, 2))
            allowed.add(round(fval, 3))

    add_num(run_snapshot.get("pipeline_run_id") or run_snapshot.get("id"))
    add_num(run_snapshot.get("city_count"))
    add_num(len(run_snapshot.get("forecasts", [])))
    add_num(run_snapshot.get("total_units"))

    for fc in run_snapshot.get("forecasts", []):
        add_num(fc.get("predicted_mean"))
        add_num(fc.get("predicted_max"))
        add_num(fc.get("forecast_risk"))
        add_num(fc.get("risk_threshold"))

    alloc = run_snapshot.get("allocation") or {}
    add_num(alloc.get("total_units"))
    add_num(alloc.get("high_risk_city_count"))
    add_num(alloc.get("unserved_high_risk_count"))
    add_num(alloc.get("fairness_penalty"))
    for city_alloc in alloc.get("city_allocations", []):
        add_num(city_alloc.get("allocated_units"))
        add_num(city_alloc.get("forecast_risk"))

    if scenario:
        add_num(scenario.get("total_units"))
        for delta in (scenario.get("city_temp_deltas") or {}).values():
            add_num(delta)

    if what_if_result:
        add_num(what_if_result.get("total_units"))
        add_num(what_if_result.get("high_risk_city_count"))
        add_num(what_if_result.get("unserved_high_risk_count"))
        add_num(what_if_result.get("fairness_penalty"))
        for city_row in what_if_result.get("city_deltas", []):
            add_num(city_row.get("baseline_units"))
            add_num(city_row.get("scenario_units"))
            add_num(city_row.get("delta_units"))
            add_num(city_row.get("scenario_predicted_max"))

    return allowed


def evaluate_numeric_grounding(
    text: str,
    allowed_numbers: set[float],
    tolerance: float = 0.05,
) -> tuple[bool, float, list[str]]:
    """Checks every numeric literal in text against the ground-truth set."""
    if not text or not text.strip():
        return False, 0.0, ["<empty_narrative>"]

    cleaned = UNICODE_DASH_RE.sub("-", text)
    cleaned = ISO_DATE_RE.sub(" ", cleaned)
    cleaned = WRITTEN_DATE_RE.sub(" ", cleaned)
    cleaned = LIST_PREFIX_RE.sub("", cleaned)
    matches = NUMBER_RE.findall(cleaned)
    if not matches:
        return True, 1.0, []

    ungrounded: list[str] = []
    for raw in matches:
        val = float(raw)
        is_int_literal = "." not in raw
        matched = False
        for ref in allowed_numbers:
            if is_int_literal:
                if abs(val - ref) < 1e-6:
                    matched = True
                    break
            else:
                if abs(val - ref) <= tolerance:
                    matched = True
                    break
        if not matched:
            ungrounded.append(raw)

    grounded_count = len(matches) - len(ungrounded)
    score = round(grounded_count / len(matches), 4)
    return len(ungrounded) == 0, score, ungrounded


def build_deterministic_briefing(
    run_snapshot: dict[str, Any],
    what_if_result: dict[str, Any] | None = None,
) -> str:
    """Guaranteed 100% grounded fallback briefing built directly from DB rows."""
    run_id = run_snapshot.get("pipeline_run_id") or run_snapshot.get("id")
    origin_date = run_snapshot.get("origin_date", "unknown")
    forecast_date = run_snapshot.get("forecast_date", "unknown")
    forecasts = run_snapshot.get("forecasts", [])
    alloc = run_snapshot.get("allocation") or {}
    alloc_rows = alloc.get("city_allocations", [])
    alloc_by_city = {r["city_key"]: r["allocated_units"] for r in alloc_rows}

    ranked = sorted(
        forecasts,
        key=lambda r: (float(r.get("forecast_risk", 0)), float(r.get("predicted_max", 0))),
        reverse=True,
    )
    top_cities = ranked[:5]

    lines = [
        f"Verified NUHI Operational Briefing (Run {run_id}: origin {origin_date}, forecast {forecast_date}).",
        (
            f"Total units deployed: {alloc.get('total_units', run_snapshot.get('total_units', 0))} | "
            f"High-risk cities: {alloc.get('high_risk_city_count', 0)} | "
            f"Unserved high-risk cities: {alloc.get('unserved_high_risk_count', 0)}."
        ),
        "Priority Cities:",
    ]
    for row in top_cities:
        ck = row["city_key"]
        units = alloc_by_city.get(ck, 0)
        lines.append(
            f"- {ck}: max {float(row['predicted_max']):.1f}C "
            f"(mean {float(row['predicted_mean']):.1f}C, threshold {float(row['risk_threshold']):.1f}C) "
            f"-> {units} units allocated."
        )

    if what_if_result:
        changed = [c for c in what_if_result.get("city_deltas", []) if c["delta_units"] != 0]
        lines.append(
            f"What-If Sandbox Result: total units {what_if_result.get('total_units')}, "
            f"unserved high-risk cities {what_if_result.get('unserved_high_risk_count')}."
        )
        if changed:
            for c in changed:
                lines.append(
                    f"- {c['city_key']}: {c['baseline_units']} -> {c['scenario_units']} units "
                    f"(delta {c['delta_units']:+d})."
                )
        else:
            lines.append("- No city allocation changed under this counterfactual scenario.")

    return "\n".join(lines)


class AgentService:
    """Verified multi-agent LangGraph orchestrator for NUHI briefings and what-if simulations."""

    def __init__(
        self,
        *,
        run_loader: Callable[[int], dict[str, Any] | None],
        what_if_optimizer: Callable[[list[dict[str, Any]], int | None], dict[str, Any]] | None = None,
        llm_callable: Callable[[str, str], tuple[str, str]] | None = None,
        postgres_conninfo: str | None = None,
        groq_model: str = DEFAULT_GROQ_MODEL,
    ) -> None:
        self.run_loader = run_loader
        self.what_if_optimizer = what_if_optimizer
        self.llm_callable = llm_callable
        self.groq_model = groq_model
        self._pool = None
        self._checkpointer = self._init_checkpointer(postgres_conninfo)
        self.graph = self._build_graph()

    def _init_checkpointer(self, postgres_conninfo: str | None):
        if not postgres_conninfo:
            return MemorySaver()
        from langgraph.checkpoint.postgres import PostgresSaver
        from psycopg.rows import dict_row
        from psycopg_pool import ConnectionPool

        self._pool = ConnectionPool(
            conninfo=postgres_conninfo,
            max_size=10,
            kwargs={"autocommit": True, "row_factory": dict_row},
        )
        saver = PostgresSaver(self._pool)
        saver.setup()
        return saver

    def close(self) -> None:
        if self._pool is not None:
            self._pool.close()
            self._pool = None

    def _invoke_groq(self, system_prompt: str, user_prompt: str) -> tuple[str, str]:
        from langchain_groq import ChatGroq

        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY is not set.")

        groq_kwargs: dict[str, Any] = {
            "model": self.groq_model,
            "api_key": api_key,
            "temperature": 0.0,
            "max_tokens": 2048,
            "timeout": 40.0,
        }
        if "gpt-oss" in self.groq_model.lower() and "reasoning_effort" in getattr(
            ChatGroq, "model_fields", {}
        ):
            groq_kwargs["reasoning_effort"] = "low"

        llm = ChatGroq(**groq_kwargs)
        response = llm.invoke(
            [
                ("system", system_prompt),
                ("human", user_prompt),
            ]
        )
        content = response.content if isinstance(response.content, str) else str(response.content)
        return content.strip(), self.groq_model

    def _node_verify_run_gate(self, state: AgentState) -> AgentState:
        run_id = state["pipeline_run_id"]
        snapshot = self.run_loader(run_id)
        if not snapshot:
            return {
                "jev_verified": False,
                "gate_error": f"Pipeline run {run_id} was not found.",
            }

        verified = is_jev_verified(snapshot.get("jev_evaluation"))
        if state.get("require_verified_jev", True) and not verified:
            return {
                "run_snapshot": snapshot,
                "jev_verified": False,
                "gate_error": (
                    f"Pipeline run {run_id} failed the JEV verification gate. "
                    "Agent briefing blocked until a verified JEV evaluation is persisted."
                ),
            }

        return {
            "run_snapshot": snapshot,
            "jev_verified": verified,
            "gate_error": None,
            "retry_count": 0,
            "fallback_triggered": False,
        }

    def _node_what_if_sandbox(self, state: AgentState) -> AgentState:
        if state.get("mode") != "what_if" or not state.get("scenario"):
            return {"what_if_result": None}
        if self.what_if_optimizer is None:
            return {"gate_error": "What-if optimizer callback is not configured."}

        snapshot = state["run_snapshot"]
        scenario = state["scenario"] or {}
        deltas = scenario.get("city_temp_deltas") or {}
        modified_forecasts = copy.deepcopy(snapshot.get("forecasts", []))

        for fc in modified_forecasts:
            ck = fc["city_key"]
            if ck in deltas:
                shift = float(deltas[ck])
                fc["predicted_max"] = round(float(fc["predicted_max"]) + shift, 2)
                fc["predicted_mean"] = round(float(fc["predicted_mean"]) + shift, 2)

        baseline_allocs = {
            r["city_key"]: int(r["allocated_units"])
            for r in (snapshot.get("allocation") or {}).get("city_allocations", [])
        }
        opt_result = self.what_if_optimizer(modified_forecasts, scenario.get("total_units"))

        scenario_allocs = {
            r["city_key"]: int(r["allocated_units"])
            for r in opt_result.get("city_allocations", [])
        }
        forecast_max_map = {fc["city_key"]: float(fc["predicted_max"]) for fc in modified_forecasts}

        city_deltas = []
        for ck, base_u in baseline_allocs.items():
            scen_u = scenario_allocs.get(ck, 0)
            city_deltas.append(
                {
                    "city_key": ck,
                    "baseline_units": base_u,
                    "scenario_units": scen_u,
                    "delta_units": scen_u - base_u,
                    "scenario_predicted_max": forecast_max_map.get(ck),
                }
            )

        return {
            "what_if_result": {
                "total_units": opt_result.get("total_units"),
                "high_risk_city_count": opt_result.get("high_risk_city_count"),
                "unserved_high_risk_count": opt_result.get("unserved_high_risk_count"),
                "fairness_penalty": opt_result.get("fairness_penalty"),
                "city_deltas": city_deltas,
            }
        }

    def _node_synthesize_narrative(self, state: AgentState) -> AgentState:
        snapshot = state["run_snapshot"]
        what_if = state.get("what_if_result")
        llm_mode = state.get("llm_mode", "auto")
        retry_count = state.get("retry_count", 0)
        ungrounded = state.get("ungrounded_numbers", [])

        use_offline = llm_mode == "offline" or (
            llm_mode == "auto" and not os.getenv("GROQ_API_KEY") and self.llm_callable is None
        )
        if use_offline:
            return {
                "draft_narrative": build_deterministic_briefing(snapshot, what_if),
                "provider_used": "offline_deterministic",
                "model_used": "deterministic-template-v1",
            }

        def _r(val: Any, ndigits: int) -> Any:
            return round(float(val), ndigits) if isinstance(val, (int, float)) and not isinstance(val, bool) else val

        if state.get("mode") == "what_if" and what_if:
            system_prompt = (
                "You are the NUHI (Nigeria Urban Heat Intelligence) Counterfactual Planning Agent. "
                "Write a concise (150-220 words) operational what-if reallocation summary for Nigerian emergency planners. "
                "Lead IMMEDIATELY with the counterfactual scenario parameters (new total_units and any temperature shocks) "
                "and list every city whose unit allocation changed (baseline_units -> scenario_units and delta_units), "
                "followed by high-risk and unserved city counts. "
                "STRICT RULES: "
                "1) Use ONLY exact numbers present in the verified JSON payload below. "
                "2) Format temperatures to 1 decimal place and risk/fairness scores to 3 decimal places. "
                "3) Never invent percentages or alter unit counts. "
                "4) Format dates with standard ASCII hyphens (YYYY-MM-DD)."
            )
        else:
            system_prompt = (
                "You are the NUHI (Nigeria Urban Heat Intelligence) Operational Briefing Agent. "
                "Write a concise (150-220 words), decision-ready executive heat advisory for Nigerian emergency planners. "
                "STRICT RULES: "
                "1) Use ONLY exact numbers present in the verified JSON payload below. "
                "2) Format temperatures to 1 decimal place and risk/fairness scores to 3 decimal places. "
                "3) Never estimate, invent percentages, or alter unit allocations. "
                "4) Format dates with standard ASCII hyphens (YYYY-MM-DD)."
            )

        raw_alloc = snapshot.get("allocation") or {}
        compact_alloc = {
            "total_units": raw_alloc.get("total_units"),
            "high_risk_city_count": raw_alloc.get("high_risk_city_count"),
            "unserved_high_risk_count": raw_alloc.get("unserved_high_risk_count"),
            "fairness_penalty": _r(raw_alloc.get("fairness_penalty"), 3),
            "city_allocations": [
                {
                    "city_key": ca.get("city_key"),
                    "allocated_units": ca.get("allocated_units"),
                    "forecast_risk": _r(ca.get("forecast_risk"), 3),
                }
                for ca in raw_alloc.get("city_allocations", [])
            ],
        }
        compact_run = {
            "pipeline_run_id": snapshot.get("pipeline_run_id") or snapshot.get("id"),
            "origin_date": snapshot.get("origin_date"),
            "forecast_date": snapshot.get("forecast_date"),
            "city_count": snapshot.get("city_count") or len(snapshot.get("forecasts", [])),
            "total_units": snapshot.get("total_units"),
            "allocation": compact_alloc,
            "forecasts": [
                {
                    "city_key": fc.get("city_key"),
                    "predicted_max": _r(fc.get("predicted_max"), 1),
                    "predicted_mean": _r(fc.get("predicted_mean"), 1),
                    "risk_threshold": _r(fc.get("risk_threshold"), 1),
                    "forecast_risk": _r(fc.get("forecast_risk"), 3),
                }
                for fc in snapshot.get("forecasts", [])
            ],
        }
        def _city_label(ck: str | None) -> str:
            if not ck:
                return ""
            return "Ile-Ife" if ck == "ile_ife" else " ".join(p.capitalize() for p in str(ck).split("_"))

        compact_what_if = None
        if what_if:
            all_deltas = [
                {
                    "city": _city_label(cd.get("city_key")),
                    "baseline_units": cd.get("baseline_units"),
                    "scenario_units": cd.get("scenario_units"),
                    "delta_units": cd.get("delta_units"),
                    "scenario_predicted_max": _r(cd.get("scenario_predicted_max"), 1),
                }
                for cd in what_if.get("city_deltas", [])
            ]
            compact_what_if = {
                "scenario": state.get("scenario"),
                "total_units": what_if.get("total_units"),
                "high_risk_city_count": what_if.get("high_risk_city_count"),
                "unserved_high_risk_count": what_if.get("unserved_high_risk_count"),
                "fairness_penalty": _r(what_if.get("fairness_penalty"), 3),
                "changed_cities": [c for c in all_deltas if c["delta_units"] != 0],
                "unchanged_city_count": sum(1 for c in all_deltas if c["delta_units"] == 0),
            }
        payload = {
            "user_query": state["user_query"],
            "verified_run": compact_run,
            "what_if_result": compact_what_if,
        }
        correction_note = ""
        if retry_count > 0 and ungrounded:
            if ungrounded == ["<empty_narrative>"]:
                correction_note = (
                    "\nCORRECTION REQUIRED: Your previous response was empty. "
                    "Output the concise operational briefing text directly."
                )
            else:
                correction_note = (
                    f"\nCORRECTION REQUIRED: Your previous draft contained ungrounded numbers: {ungrounded}. "
                    "Remove all invented numbers and cite ONLY exact numbers from the JSON payload."
                )
        user_prompt = f"Verified Ground-Truth Data:\n{json.dumps(payload, default=str)}{correction_note}"

        try:
            if self.llm_callable is not None:
                draft, model_name = self.llm_callable(system_prompt, user_prompt)
                provider = "custom_llm"
            else:
                draft, model_name = self._invoke_groq(system_prompt, user_prompt)
                provider = "groq"
            return {
                "draft_narrative": draft,
                "provider_used": provider,
                "model_used": model_name,
            }
        except Exception:
            return {
                "draft_narrative": build_deterministic_briefing(snapshot, what_if),
                "provider_used": "offline_fallback_circuit_breaker",
                "model_used": "deterministic-template-v1",
                "fallback_triggered": True,
            }

    def _node_verify_numeric_grounding(self, state: AgentState) -> AgentState:
        allowed = _collect_allowed_numbers(
            state["run_snapshot"],
            state.get("what_if_result"),
            state.get("scenario"),
        )
        passed, score, ungrounded = evaluate_numeric_grounding(
            state.get("draft_narrative", ""),
            allowed,
        )
        retry_count = state.get("retry_count", 0)
        max_retries = state.get("max_retries", 2)

        if passed:
            return {
                "grounding_pass": True,
                "numeric_faithfulness_score": score,
                "ungrounded_numbers": [],
                "final_narrative": state["draft_narrative"],
            }

        if retry_count < max_retries:
            return {
                "grounding_pass": False,
                "numeric_faithfulness_score": score,
                "ungrounded_numbers": ungrounded,
                "retry_count": retry_count + 1,
            }

        safe_text = build_deterministic_briefing(
            state["run_snapshot"],
            state.get("what_if_result"),
        )
        return {
            "grounding_pass": True,
            "numeric_faithfulness_score": 1.0,
            "ungrounded_numbers": ungrounded,
            "fallback_triggered": True,
            "provider_used": f"{state.get('provider_used', 'llm')}_fallback_deterministic",
            "final_narrative": safe_text,
        }

    def _route_after_gate(self, state: AgentState) -> str:
        if state.get("gate_error"):
            return "end"
        if state.get("mode") == "what_if":
            return "what_if"
        return "synthesize"

    def _route_after_what_if(self, state: AgentState) -> str:
        if state.get("gate_error"):
            return "end"
        return "synthesize"

    def _route_after_grounding(self, state: AgentState) -> str:
        if state.get("grounding_pass"):
            return "end"
        return "retry"

    def _build_graph(self):
        builder = StateGraph(AgentState)
        builder.add_node("verify_run_gate", self._node_verify_run_gate)
        builder.add_node("what_if_sandbox", self._node_what_if_sandbox)
        builder.add_node("synthesize_narrative", self._node_synthesize_narrative)
        builder.add_node("verify_numeric_grounding", self._node_verify_numeric_grounding)

        builder.add_edge(START, "verify_run_gate")
        builder.add_conditional_edges(
            "verify_run_gate",
            self._route_after_gate,
            {"end": END, "what_if": "what_if_sandbox", "synthesize": "synthesize_narrative"},
        )
        builder.add_conditional_edges(
            "what_if_sandbox",
            self._route_after_what_if,
            {"end": END, "synthesize": "synthesize_narrative"},
        )
        builder.add_edge("synthesize_narrative", "verify_numeric_grounding")
        builder.add_conditional_edges(
            "verify_numeric_grounding",
            self._route_after_grounding,
            {"end": END, "retry": "synthesize_narrative"},
        )
        return builder.compile(checkpointer=self._checkpointer)

    def run(self, request: AgentRunRequest) -> dict[str, Any]:
        started = time.perf_counter()
        thread_id = request.thread_id or f"nuhi-run-{request.pipeline_run_id}-{uuid.uuid4().hex[:8]}"
        initial_state: AgentState = {
            "pipeline_run_id": request.pipeline_run_id,
            "user_query": request.user_query,
            "mode": request.mode,
            "scenario": request.scenario.model_dump() if request.scenario else None,
            "require_verified_jev": request.require_verified_jev,
            "llm_mode": request.llm_mode,
            "max_retries": request.max_retries,
        }
        result = self.graph.invoke(
            initial_state,
            config={"configurable": {"thread_id": thread_id}},
        )
        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)

        return {
            "thread_id": thread_id,
            "pipeline_run_id": request.pipeline_run_id,
            "mode": request.mode,
            "status": "blocked" if result.get("gate_error") else "completed",
            "gate_error": result.get("gate_error"),
            "jev_verified": bool(result.get("jev_verified", False)),
            "narrative": result.get("final_narrative"),
            "what_if_result": result.get("what_if_result"),
            "grounding_pass": bool(result.get("grounding_pass", False)),
            "numeric_faithfulness_score": result.get("numeric_faithfulness_score", 0.0),
            "ungrounded_numbers": result.get("ungrounded_numbers", []),
            "retry_count": result.get("retry_count", 0),
            "fallback_triggered": bool(result.get("fallback_triggered", False)),
            "llm_mode": result.get("provider_used") or request.llm_mode,
            "provider_used": result.get("provider_used"),
            "model_used": result.get("model_used"),
            "latency_ms": latency_ms,
        }
