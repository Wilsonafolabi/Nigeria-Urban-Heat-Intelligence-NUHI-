import json
import math
import os
import re
import socket
from datetime import date, datetime, timezone
from typing import Literal
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator


JEV_ENDPOINT = "https://api.typesafe.ai/v1/systemone"
JEV_MODEL = "jev-1.14.0"
JEV_API_VERSION = "v1"
DEFAULT_TIMEOUT_SECONDS = 20.0
HTTP_ERROR_DETAIL_LIMIT = 1000


class NoulAnswer(BaseModel):
    model_config = ConfigDict(extra="allow")

    type: Literal["noul"]
    noul: float = Field(ge=0, le=1, allow_inf_nan=False)


class ChoiceAnswer(BaseModel):
    model_config = ConfigDict(extra="allow")

    type: Literal["choice"]
    choice: str
    confidence: float = Field(ge=0, le=1, allow_inf_nan=False)
    probabilities: dict[str, float]

    @model_validator(mode="after")
    def validate_distribution(self):
        if not self.probabilities or any(
            not math.isfinite(value) or value < 0 or value > 1
            for value in self.probabilities.values()
        ):
            raise ValueError("Choice probabilities must be in the range [0, 1].")
        if not math.isclose(sum(self.probabilities.values()), 1, abs_tol=0.02):
            raise ValueError("Choice probabilities must sum approximately to 1.")
        if self.choice not in self.probabilities:
            raise ValueError("Choice answer is absent from its probabilities.")
        return self


class ScoreAnswer(BaseModel):
    model_config = ConfigDict(extra="allow")

    type: Literal["score"]
    score: float = Field(ge=0, allow_inf_nan=False)
    confidence: float = Field(ge=0, le=1, allow_inf_nan=False)
    legend: dict[str, object]
    probabilities: dict[str, float]

    @model_validator(mode="after")
    def validate_distribution(self):
        if not self.legend or set(self.legend) != set(self.probabilities):
            raise ValueError("Score legend and probability levels must match.")
        if any(
            not math.isfinite(value) or value < 0 or value > 1
            for value in self.probabilities.values()
        ):
            raise ValueError("Score probabilities must be in the range [0, 1].")
        if not math.isclose(sum(self.probabilities.values()), 1, abs_tol=0.02):
            raise ValueError("Score probabilities must sum approximately to 1.")
        if self.score > len(self.legend) - 1:
            raise ValueError("Score is outside its documented rubric range.")
        return self


class Usage(BaseModel):
    model_config = ConfigDict(extra="allow")

    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)


class JevResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str = Field(min_length=1)
    answers: dict[str, NoulAnswer | ChoiceAnswer | ScoreAnswer]
    usage: Usage


def build_evaluation_state(
    *,
    forecast_date: date,
    allocation: dict,
    previous_allocation: list[int] | None,
) -> dict:
    """Build Jev's input solely from the current forecasts and PPO result."""
    allocation_rows = allocation["allocation"]
    previous_by_city = None
    if previous_allocation is not None:
        previous_by_city = {
            row["city_key"]: int(previous_allocation[index])
            for index, row in enumerate(allocation_rows)
        }

    cities = [
        {
            "city_key": row["city_key"],
            "predicted_mean_temperature": float(row["predicted_mean"]),
            "predicted_max_temperature": float(row["predicted_max"]),
            "forecast_risk": float(row["forecast_risk"]),
            "training_p90_risk_threshold": float(
                row["training_p90_threshold"]
            ),
            "high_risk": bool(row["high_risk"]),
            "ppo_allocated_units": int(row["allocated_units"]),
            "previous_allocation": (
                previous_by_city[row["city_key"]]
                if previous_by_city is not None
                else None
            ),
        }
        for row in allocation_rows
    ]
    high_risk_cities = [row for row in cities if row["high_risk"]]
    allocated_units = [row["ppo_allocated_units"] for row in cities]

    return {
        "forecast_date": forecast_date.isoformat(),
        "cities": cities,
        "total_available_budget_units": int(allocation["budget_units"]),
        "ppo_allocation_summary": {
            "total_allocated_units": int(allocation["total_units"]),
            "high_risk_city_count": int(allocation["high_risk_cities"]),
            "high_risk_cities_with_zero_units": int(
                allocation["high_risk_unserved"]
            ),
            "units_allocated_to_high_risk_cities": sum(
                row["ppo_allocated_units"] for row in high_risk_cities
            ),
            "cities_with_nonzero_units": sum(
                value > 0 for value in allocated_units
            ),
            "minimum_city_allocation": min(allocated_units),
            "maximum_city_allocation": max(allocated_units),
            "fairness_penalty_reported_by_ppo": float(
                allocation["fairness_penalty"]
            ),
        },
    }


def build_questions(state: dict) -> dict[str, dict]:
    city_rows = state["cities"]
    city_names = [row["city_key"] for row in city_rows]
    city_criteria = {
        row["city_key"]: (
            f"{row['city_key']} is the single city with the strongest supplied "
            "evidence of inadequate allocation, considering its forecast risk "
            "and PPO allocated units only."
        )
        for row in city_rows
    }
    city_criteria["none"] = (
        "No single city stands out as having evidence of inadequate allocation."
    )

    questions = {
        "risk_alignment": {
            "type": "noul",
            "instructions": (
                "Do the PPO allocated units generally reflect the relative "
                "forecast heat risks across these cities?"
            ),
            "criteria": {
                "true": (
                    "Cities with higher supplied forecast_risk generally "
                    "receive more PPO allocated units."
                ),
                "false": (
                    "The supplied PPO allocations do not generally correspond "
                    "to the relative forecast_risk values."
                ),
            },
        },
        "geographic_neglect": {
            "type": "noul",
            "instructions": (
                "Does the supplied evidence show any high-risk city being "
                "overlooked by the PPO allocation?"
            ),
            "criteria": {
                "true": (
                    "At least one city marked high_risk has zero allocated "
                    "units or is allocated less than a lower-risk city."
                ),
                "false": (
                    "No city marked high_risk has that supplied allocation "
                    "pattern."
                ),
            },
        },
        "geographic_imbalance": {
            "type": "noul",
            "instructions": (
                "Does the distribution show a concerning geographic imbalance "
                "based only on the supplied forecast and allocation evidence?"
            ),
            "criteria": {
                "true": (
                    "The supplied city-level risks and allocated units show a "
                    "concerning imbalance; do not infer population, vulnerability, "
                    "demographics, or infrastructure."
                ),
                "false": (
                    "The supplied city-level risks and allocated units do not "
                    "show a concerning imbalance."
                ),
            },
        },
        "resource_adequacy": {
            "type": "score",
            "instructions": (
                "How well does the distribution of the available monitoring "
                "units correspond to the supplied forecast heat evidence?"
            ),
            "criteria": [
                "Poor correspondence: higher-risk forecast evidence is often "
                "paired with fewer or no units.",
                "Mixed correspondence: the allocation reflects some risk "
                "differences, but notable mismatches remain.",
                "Strong correspondence: the supplied allocation is broadly "
                "proportionate to the relative forecast risk evidence.",
            ],
        },
        "most_concerning_city": {
            "type": "choice",
            "instructions": (
                "Which one city has the strongest evidence of potentially "
                "inadequate allocation, based only on forecast risk and PPO "
                "allocated units? Select none if no city stands out."
            ),
            "criteria": city_criteria,
        },
        "primary_concern_basis": {
            "type": "choice",
            "instructions": (
                "Which supplied numerical pattern best explains the potential "
                "allocation concern, if one is present?"
            ),
            "criteria": {
                "high_risk_zero_units": (
                    "A city marked high_risk receives zero PPO allocated units."
                ),
                "risk_allocation_mismatch": (
                    "A city with greater forecast_risk receives fewer units "
                    "than a city with lower forecast_risk."
                ),
                "no_clear_concern": (
                    "The supplied risks and allocations do not identify a "
                    "specific inadequate-allocation pattern."
                ),
            },
        },
    }

    for city_name in city_names:
        questions[f"potentially_inadequate_{city_name}"] = {
            "type": "noul",
            "instructions": (
                f"Does the supplied evidence support concern that {city_name} "
                "has inadequate allocation?"
            ),
            "criteria": {
                "true": (
                    f"{city_name} is marked high_risk and receives zero units, "
                    "or receives fewer units than a lower-risk city."
                ),
                "false": (
                    f"The supplied forecast risk and allocation do not show "
                    f"that inadequate-allocation pattern for {city_name}."
                ),
            },
        }

    return questions


def _validate_response(payload: object, questions: dict[str, dict]) -> dict:
    response = JevResponse.model_validate(payload)
    if response.model != JEV_MODEL:
        raise ValueError(
            f"TypeSafe returned model {response.model!r}, not pinned {JEV_MODEL!r}."
        )
    if set(response.answers) != set(questions):
        raise ValueError("TypeSafe answer IDs do not match the submitted questions.")

    for question_id, question in questions.items():
        answer = response.answers[question_id]
        if answer.type != question["type"]:
            raise ValueError(f"Type mismatch for Jev question {question_id!r}.")
        if isinstance(answer, ChoiceAnswer):
            if set(answer.probabilities) != set(question["criteria"]):
                raise ValueError(
                    f"Choice probabilities do not match {question_id!r} options."
                )
        if isinstance(answer, ScoreAnswer):
            expected_levels = {str(index) for index in range(len(question["criteria"]))}
            if set(answer.probabilities) != expected_levels:
                raise ValueError(
                    f"Score probabilities do not match {question_id!r} levels."
                )

    return response.model_dump(mode="json")


def _http_error_detail(error: HTTPError) -> str:
    fallback = f"TypeSafe returned HTTP {error.code}."
    try:
        response_body = error.read(4096).decode("utf-8", errors="replace")
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return fallback

    try:
        payload = json.loads(response_body)
    except json.JSONDecodeError:
        payload = None

    detail = None
    if isinstance(payload, dict):
        for field in ("detail", "message", "error", "reason"):
            if field in payload:
                detail = payload[field]
                break
    if detail is None:
        detail = response_body.strip() or None
    if detail is None:
        return fallback
    if not isinstance(detail, str):
        detail = json.dumps(detail, ensure_ascii=True, separators=(",", ":"))

    detail = re.sub(
        r"(?i)(authorization\s*[:=]\s*bearer\s+)[^\s,;]+",
        r"\1[redacted]",
        detail,
    )
    detail = re.sub(r"\bapikey_[A-Za-z0-9_-]+", "[redacted]", detail)
    return f"TypeSafe returned HTTP {error.code}: {detail[:HTTP_ERROR_DETAIL_LIMIT]}"


class JevService:
    def evaluate(self, state: dict) -> dict:
        request_timestamp = datetime.now(timezone.utc).isoformat()
        questions = build_questions(state)
        request_payload = {
            "model": JEV_MODEL,
            "state": state,
            "questions": questions,
        }
        result = {
            "evaluation_mode": "shadow",
            "model_id": JEV_MODEL,
            "api_version": JEV_API_VERSION,
            "request_timestamp": request_timestamp,
            "response_timestamp": None,
            "request_payload": request_payload,
            "structured_output": None,
            "per_question_judgments": None,
            "verification_summary": {
                "question_count": len(questions),
                "ppo_allocation_unchanged": True,
            },
            "api_status": None,
            "http_status": None,
            "failure_details": None,
        }

        api_key = os.getenv("TYPESAFE_API_KEY")
        if not api_key:
            result.update(
                api_status="missing_api_key",
                failure_details="TYPESAFE_API_KEY is not configured.",
            )
            return result

        try:
            timeout_seconds = float(
                os.getenv("TYPESAFE_TIMEOUT_SECONDS", DEFAULT_TIMEOUT_SECONDS)
            )
            if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
                raise ValueError("TYPESAFE_TIMEOUT_SECONDS must be positive.")
        except ValueError as exc:
            result.update(
                api_status="configuration_error",
                failure_details=str(exc),
            )
            return result

        request = Request(
            JEV_ENDPOINT,
            data=json.dumps(request_payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )

        try:
            with urlopen(request, timeout=timeout_seconds) as response:
                result["http_status"] = response.status
                response_body = response.read()
                result["response_timestamp"] = datetime.now(
                    timezone.utc
                ).isoformat()
        except HTTPError as exc:
            result.update(
                api_status="http_error",
                http_status=exc.code,
                response_timestamp=datetime.now(timezone.utc).isoformat(),
                failure_details=_http_error_detail(exc),
            )
            return result
        except (socket.timeout, TimeoutError):
            result.update(
                api_status="timeout",
                failure_details="TypeSafe request timed out.",
            )
            return result
        except URLError as exc:
            reason = exc.reason
            if isinstance(reason, (socket.timeout, TimeoutError)):
                status = "timeout"
                detail = "TypeSafe request timed out."
            else:
                status = "connection_error"
                detail = "Could not connect to TypeSafe."
            result.update(api_status=status, failure_details=detail)
            return result
        except Exception:
            result.update(
                api_status="connection_error",
                failure_details="TypeSafe request failed before a response was received.",
            )
            return result

        try:
            raw_payload = json.loads(response_body)
            validated_payload = _validate_response(raw_payload, questions)
        except (json.JSONDecodeError, ValidationError, ValueError, TypeError) as exc:
            result.update(
                api_status="invalid_response",
                structured_output=(
                    raw_payload if "raw_payload" in locals() else None
                ),
                failure_details=f"TypeSafe response validation failed: {exc}",
            )
            return result

        result.update(
            api_status="success",
            structured_output=validated_payload,
            per_question_judgments=validated_payload["answers"],
            verification_summary={
                **result["verification_summary"],
                "response_received": True,
                "returned_model_id": validated_payload["model"],
                "input_tokens": validated_payload["usage"]["input_tokens"],
                "output_tokens": validated_payload["usage"]["output_tokens"],
            },
        )
        return result


jev_service = JevService()