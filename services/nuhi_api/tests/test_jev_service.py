import io
import json
import os
import sys
import unittest
from datetime import date, datetime, timezone
from pathlib import Path
from unittest.mock import Mock, patch
from urllib.error import HTTPError

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker


API_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(API_ROOT))

from app.jev_service import (  # noqa: E402
    JEV_MODEL,
    JevService,
    _validate_response,
    build_evaluation_state,
    build_questions,
)


def sample_allocation():
    rows = []
    for index in range(14):
        rows.append({
            "city_key": f"city_{index}",
            "predicted_mean": 30.0 + index / 10,
            "predicted_max": 38.0 + index / 10,
            "training_p90_threshold": 39.0,
            "forecast_risk": 0.9 if index < 4 else 0.2,
            "previous_allocation": 0,
            "allocated_units": 1 if index < 7 else 0,
            "high_risk": index < 4,
        })
    return {
        "allocation": rows,
        "total_units": 7,
        "budget_units": 7,
        "high_risk_cities": 4,
        "high_risk_unserved": 0,
        "fairness_penalty": 0.0,
    }


def sample_state(allocation=None):
    return build_evaluation_state(
        forecast_date=date(2024, 1, 2),
        allocation=allocation or sample_allocation(),
        previous_allocation=None,
    )


def valid_response(questions):
    answers = {}
    for question_id, question in questions.items():
        if question["type"] == "noul":
            answers[question_id] = {"type": "noul", "noul": 0.8}
        elif question["type"] == "choice":
            option = next(iter(question["criteria"]))
            probability_map = {
                key: (1.0 if key == option else 0.0)
                for key in question["criteria"]
            }
            answers[question_id] = {
                "type": "choice",
                "choice": option,
                "confidence": 1.0,
                "probabilities": probability_map,
            }
        else:
            levels = {
                str(index): (1.0 if index == 2 else 0.0)
                for index in range(len(question["criteria"]))
            }
            answers[question_id] = {
                "type": "score",
                "score": 2.0,
                "confidence": 1.0,
                "legend": {
                    str(index): criterion
                    for index, criterion in enumerate(question["criteria"])
                },
                "probabilities": levels,
            }
    return {
        "model": JEV_MODEL,
        "answers": answers,
        "usage": {"input_tokens": 100, "output_tokens": 50},
    }


class JevServiceTests(unittest.TestCase):
    def setUp(self):
        self.service = JevService()
        self.state = sample_state()
        self.questions = build_questions(self.state)
        self.original_key = os.environ.get("TYPESAFE_API_KEY")
        self.original_timeout = os.environ.get("TYPESAFE_TIMEOUT_SECONDS")
        os.environ["TYPESAFE_API_KEY"] = "test-key"
        os.environ["TYPESAFE_TIMEOUT_SECONDS"] = "2"

    def tearDown(self):
        if self.original_key is None:
            os.environ.pop("TYPESAFE_API_KEY", None)
        else:
            os.environ["TYPESAFE_API_KEY"] = self.original_key
        if self.original_timeout is None:
            os.environ.pop("TYPESAFE_TIMEOUT_SECONDS", None)
        else:
            os.environ["TYPESAFE_TIMEOUT_SECONDS"] = self.original_timeout

    def mock_response(self, payload, status=200):
        response = Mock()
        response.status = status
        response.read.return_value = json.dumps(payload).encode("utf-8")
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        return response

    def test_valid_response_extracts_typed_answers_and_request(self):
        expected = valid_response(self.questions)
        with patch(
            "app.jev_service.urlopen",
            return_value=self.mock_response(expected),
        ) as urlopen:
            result = self.service.evaluate(self.state)

        self.assertEqual(result["api_status"], "success")
        self.assertEqual(result["structured_output"]["model"], JEV_MODEL)
        self.assertEqual(
            result["per_question_judgments"]["risk_alignment"]["noul"],
            0.8,
        )
        self.assertEqual(
            result["per_question_judgments"]["resource_adequacy"]["confidence"],
            1.0,
        )
        self.assertEqual(
            result["per_question_judgments"]["resource_adequacy"][
                "probabilities"
            ]["2"],
            1.0,
        )
        sent_request = urlopen.call_args.args[0]
        self.assertEqual(sent_request.full_url, "https://api.typesafe.ai/v1/systemone")
        self.assertEqual(
            json.loads(sent_request.data)["model"],
            "jev-1.14.0",
        )
        self.assertEqual(sent_request.get_header("Authorization"), "Bearer test-key")

    def test_invalid_api_response_is_not_a_judgment(self):
        with patch(
            "app.jev_service.urlopen",
            return_value=self.mock_response({"answers": {}}),
        ):
            result = self.service.evaluate(self.state)
        self.assertEqual(result["api_status"], "invalid_response")
        self.assertIsNone(result["per_question_judgments"])

    def test_missing_api_key_is_unavailable_without_request(self):
        os.environ.pop("TYPESAFE_API_KEY", None)
        with patch("app.jev_service.urlopen") as urlopen:
            result = self.service.evaluate(self.state)
        self.assertEqual(result["api_status"], "missing_api_key")
        self.assertIsNone(result["structured_output"])
        urlopen.assert_not_called()

    def test_http_error_and_timeout_are_distinguished(self):
        cases = [
            (HTTPError("https://api.typesafe.ai/v1/systemone", 503, "down", {}, None), "http_error"),
            (TimeoutError(), "timeout"),
        ]
        for error, expected_status in cases:
            with self.subTest(expected_status=expected_status):
                with patch("app.jev_service.urlopen", side_effect=error):
                    result = self.service.evaluate(self.state)
                self.assertEqual(result["api_status"], expected_status)
                self.assertIsNone(result["per_question_judgments"])

    def test_http_error_keeps_bounded_provider_detail(self):
        error = HTTPError(
            "https://api.typesafe.ai/v1/systemone",
            400,
            "Bad Request",
            {},
            io.BytesIO(b'{"detail":"Pinned model is unavailable to this account."}'),
        )
        with patch("app.jev_service.urlopen", side_effect=error):
            result = self.service.evaluate(self.state)
        self.assertEqual(result["api_status"], "http_error")
        self.assertEqual(result["http_status"], 400)
        self.assertIn("Pinned model is unavailable", result["failure_details"])

    def test_http_error_extracts_message_or_plain_text_body(self):
        bodies = [
            b'{"error":{"message":"Request rejected: malformed question."}}',
            b"Request rejected: malformed question.",
        ]
        for body in bodies:
            with self.subTest(body=body):
                error = HTTPError(
                    "https://api.typesafe.ai/v1/systemone",
                    400,
                    "Bad Request",
                    {},
                    io.BytesIO(body),
                )
                with patch("app.jev_service.urlopen", side_effect=error):
                    result = self.service.evaluate(self.state)
                self.assertIn(
                    "Request rejected: malformed question.",
                    result["failure_details"],
                )

    def test_questions_are_atomic_and_use_documented_typed_primitives(self):
        questions = build_questions(self.state)
        self.assertEqual(questions["risk_alignment"]["type"], "noul")
        self.assertEqual(questions["resource_adequacy"]["type"], "score")
        self.assertEqual(questions["most_concerning_city"]["type"], "choice")
        self.assertIn("potentially_inadequate_city_0", questions)
        self.assertEqual(len(questions["resource_adequacy"]["criteria"]), 3)
        self.assertEqual(len(questions["most_concerning_city"]["criteria"]), 15)

    def test_probability_confidence_and_schema_validation(self):
        payload = valid_response(self.questions)
        parsed = _validate_response(payload, self.questions)
        self.assertEqual(
            parsed["answers"]["resource_adequacy"]["probabilities"]["2"],
            1.0,
        )
        self.assertEqual(
            parsed["answers"]["most_concerning_city"]["confidence"],
            1.0,
        )
        payload["answers"]["risk_alignment"]["type"] = "choice"
        with self.assertRaises(ValueError):
            _validate_response(payload, self.questions)

    def test_shadow_evaluation_does_not_change_ppo_allocation(self):
        allocation = sample_allocation()
        original = json.loads(json.dumps(allocation))
        state = sample_state(allocation)
        with patch(
            "app.jev_service.urlopen",
            return_value=self.mock_response(valid_response(build_questions(state))),
        ):
            result = self.service.evaluate(state)
        self.assertEqual(result["evaluation_mode"], "shadow")
        self.assertEqual(allocation, original)
        self.assertEqual(sum(row["allocated_units"] for row in allocation["allocation"]), 7)
        self.assertEqual(len(allocation["allocation"]), 14)

    def test_state_uses_real_evidence_and_preserves_14_city_7_unit_invariants(self):
        allocation = sample_allocation()
        state = sample_state(allocation)
        self.assertEqual(len(state["cities"]), 14)
        self.assertEqual(state["total_available_budget_units"], 7)
        self.assertEqual(state["ppo_allocation_summary"]["total_allocated_units"], 7)
        self.assertEqual(state["cities"][0]["forecast_risk"], 0.9)
        self.assertIsNone(state["cities"][0]["previous_allocation"])

    def test_pipeline_returns_ppo_allocation_when_jev_raises(self):
        from app import main

        from app.allocation_service import EXPECTED_CITIES

        ppo_allocation = {
            "allocation": [
                {
                    "city_key": city,
                    "predicted_mean": 30.0,
                    "predicted_max": 38.0,
                    "training_p90_threshold": 39.0,
                    "forecast_risk": 0.6 if index < 3 else 0.2,
                    "previous_allocation": 0,
                    "allocated_units": 1 if index < 7 else 0,
                    "high_risk": index < 3,
                }
                for index, city in enumerate(EXPECTED_CITIES)
            ],
            "total_units": 7,
            "budget_units": 7,
            "high_risk_cities": 3,
            "high_risk_unserved": 0,
            "fairness_penalty": 0.0,
            "model": "ppo-test",
            "observation_size": 70,
        }
        saved_evaluation = {}
        fake_forecaster = Mock()
        fake_forecaster.ready = True
        fake_forecaster.models = {
            "mean_temperature": Mock(feature_name=Mock(return_value=["feature"])),
            "max_temperature": Mock(feature_name=Mock(return_value=["feature"])),
        }
        fake_forecaster.predict.return_value = {
            "mean_temperature": 30.0,
            "max_temperature": 38.0,
        }
        fake_features = Mock()
        fake_features.ready = True
        fake_features.build_features.return_value = {"feature": 1}
        fake_allocator = Mock()
        fake_allocator.model = object()
        fake_allocator.optimize.return_value = ppo_allocation

        with (
            patch.object(main, "forecast_service", fake_forecaster),
            patch.object(main, "feature_service", fake_features),
            patch.object(main, "allocation_service", fake_allocator),
            patch.object(main, "save_pipeline_result", return_value=42),
            patch.object(
                main.jev_service,
                "evaluate",
                side_effect=RuntimeError("simulated Jev outage"),
            ),
            patch.object(
                main,
                "save_jev_evaluation",
                side_effect=lambda **kwargs: saved_evaluation.update(kwargs) or 8,
            ),
        ):
            response = main.historical_daily_pipeline(
                main.HistoricalPipelineRequest(origin_date=date(2024, 1, 1))
            )

        self.assertEqual(response["status"], "success")
        self.assertEqual(response["allocation"], ppo_allocation)
        self.assertEqual(response["database_run_id"], 42)
        self.assertEqual(response["jev_evaluation"]["status"], "evaluation_error")
        self.assertEqual(saved_evaluation["evaluation"]["api_status"], "evaluation_error")

    def test_persisted_evaluation_is_retrievable_from_pipeline_run(self):
        from app import database, main

        sqlite_engine = create_engine("sqlite://")
        test_factory = sessionmaker(
            bind=sqlite_engine,
            autoflush=False,
            expire_on_commit=False,
        )
        database.Base.metadata.create_all(bind=sqlite_engine)
        database.JevEvaluation.__table__.drop(bind=sqlite_engine)
        timestamp = datetime.now(timezone.utc).isoformat()
        evaluation = {
            "model_id": JEV_MODEL,
            "api_version": "v1",
            "evaluation_mode": "shadow",
            "request_timestamp": timestamp,
            "response_timestamp": timestamp,
            "request_payload": {"state": {"forecast_date": "2024-01-02"}},
            "structured_output": {
                "model": JEV_MODEL,
                "answers": {"risk_alignment": {"type": "noul", "noul": 0.8}},
            },
            "per_question_judgments": {
                "risk_alignment": {"type": "noul", "noul": 0.8}
            },
            "verification_summary": {"ppo_allocation_unchanged": True},
            "api_status": "success",
            "http_status": 200,
            "failure_details": None,
        }

        try:
            with test_factory.begin() as session:
                run = database.PipelineRun(
                    pipeline_name="test",
                    origin_date=date(2024, 1, 1),
                    forecast_date=date(2024, 1, 2),
                    status="success",
                    city_count=14,
                    total_units=7,
                    model_metadata={},
                )
                session.add(run)
                session.flush()
                run_id = run.id

            with (
                patch.object(database, "engine", sqlite_engine),
                patch.object(database, "SessionLocal", test_factory),
                patch.object(main, "SessionLocal", test_factory),
            ):
                evaluation_id = database.save_jev_evaluation(
                    pipeline_run_id=run_id,
                    evaluation=evaluation,
                )
                retrieved = main.get_pipeline_run(run_id)

            self.assertEqual(retrieved["jev_evaluations"][0]["id"], evaluation_id)
            self.assertEqual(
                retrieved["jev_evaluations"][0]["api_status"],
                "success",
            )
            self.assertEqual(
                retrieved["jev_evaluations"][0]["per_question_judgments"],
                evaluation["per_question_judgments"],
            )
        finally:
            sqlite_engine.dispose()


if __name__ == "__main__":
    unittest.main()