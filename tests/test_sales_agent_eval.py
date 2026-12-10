"""Независимые offline проверки поведения; не измеряют качество живого LLM."""
import re
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from app.core.forecast_dialogue import merge_intent, load_state
from app.core.forecast_explanation import explain_forecast


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from app.core.agent import GenesisAgent
    from app.core.chat_uploads import save_upload
    from app.db.database import GenesisDB
    db = GenesisDB()
    uid = db.create_user("sales-eval@example.test", "unused")["id"]
    db.set_user_plan(uid, "pro")
    db.create_chat("sales", user_id=uid)
    agent = GenesisAgent(db=db)
    agent.current_user_id = uid
    rng = np.random.RandomState(837)
    frame = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=100), "sales": rng.uniform(10, 40, 100)})
    def upload(frame, name="sales.csv"):
        if name.endswith("xlsx"):
            import io
            data = io.BytesIO()
            frame.to_excel(data, index=False)
            data = data.getvalue()
        else:
            data = frame.to_csv(index=False).encode()
        item = save_upload(uid, name, data)
        return db.dataset_path(uid, item["dataset_id"])
    path = upload(frame)
    agent.current_dataset = path
    return agent, db, uid, path, frame, upload


def dispatch(agent, args, text):
    response = agent._dispatch_tool("forecast_model", args, text, "sales", None, False, {})
    agent.db.add_message("sales", "assistant", response.message, response.data)
    return response


def test_valid_file_infers_columns_and_asks_only_missing_details(workspace):
    agent, _, _, path, _, _ = workspace
    with patch.object(agent, "_execute_tool") as run:
        response = dispatch(agent, {"path": path}, "Сделай прогноз продаж")
    assert response.data["missing_fields"] == ["horizon", "value_unit", "decision_goal"]
    assert response.data["forecast_intent"]["args"]["target_column"] == "sales"
    assert response.data["forecast_intent"]["args"]["date_column"] == "date"
    run.assert_not_called()


def test_ambiguous_values_ask_before_launch(workspace):
    agent, _, _, _, frame, upload = workspace
    frame["revenue"] = frame.sales * 4
    path = upload(frame)
    response = dispatch(agent, {"path": path}, "Forecast this file")
    assert response.data.get("needs_target")


def test_ambiguous_dates_ask_before_launch(workspace):
    agent, _, _, _, frame, upload = workspace
    frame["invoice_date"] = frame.date + pd.Timedelta(days=1)
    response = dispatch(agent, {"path": upload(frame)}, "Forecast this file")
    assert response.data["needs_date"]


def test_no_llm_default_horizon_or_invented_business_goal():
    state = merge_intent(None, {"horizon": 30, "value_unit": "USD", "decision_goal": "buy inventory"}, "Forecast sales", "u", "c")
    assert not any(key in state["args"] for key in ("horizon", "value_unit", "decision_goal"))


def test_network_retry_has_stable_uuid_even_before_state_is_saved():
    first = merge_intent(None, {}, "Forecast", "u", "c", "request-one")
    retry = merge_intent(None, {}, "Forecast", "u", "c", "request-one")
    assert first["id"] == retry["id"]
    first.update(status="submitted", job_id="job")
    replay = merge_intent(first, {}, "run again", "u", "c", "request-one")
    assert replay["job_id"] == "job" and replay["id"] == first["id"]
    another = merge_intent(first, {}, "run again", "u", "c", "request-two")
    assert another["id"] != first["id"]


def test_negated_repeat_and_llm_parameter_drift_do_not_create_new_intent():
    first = merge_intent(None, {"target_column": "sales"}, "4 weeks; units: USD; goal: review revenue", "u", "c")
    first.update(status="submitted", job_id="job")
    repeated = merge_intent(first, {"target_column": "revenue", "horizon": 30, "horizon_unit": "day"},
                            "Do not run again. What is the result?", "u", "c")
    assert repeated["id"] == first["id"] and repeated["job_id"] == "job"
    assert repeated["args"]["horizon"] == 4 and repeated["args"]["target_column"] == "sales"


def test_heldout_wording_separate_from_prompt_examples():
    import json
    from pathlib import Path
    cases = json.loads((Path(__file__).resolve().parents[1] / "eval/sales/heldout.json").read_text())
    for case in cases:
        state = merge_intent(None, {}, case["text"], "u", "c")
        args = state["args"]
        assert (args["horizon"], args["horizon_unit"], args["value_unit"], args["decision_goal"]) == (
            case["horizon"], case["unit"], case["value_unit"], case["goal"]), case["id"]


def test_followup_preserves_uuid_and_known_columns(workspace):
    agent, _, _, _, _, _ = workspace
    first = dispatch(agent, {}, "Сделай прогноз")
    from app.core.agent import AgentResponse
    with patch.object(agent, "_execute_tool", return_value=AgentResponse(message="computed", data={"model_id": "m"})) as run:
        second = dispatch(agent, {}, "4 недели; единицы: рубли; цель: проверить план выручки")
    run.assert_called_once()
    assert second.data["forecast_intent"]["id"] == first.data["forecast_intent"]["id"]
    args = run.call_args.args[1]
    assert args["horizon"] == 4 and args["horizon_unit"] == "week"
    assert args["value_unit"] == "рубли"
    assert args["decision_goal"] == "проверить план выручки"


def test_repeated_sync_command_reuses_result(workspace):
    agent, _, _, _, _, _ = workspace
    from app.core.agent import AgentResponse
    with patch.object(agent, "_execute_tool", return_value=AgentResponse(message="computed", data={"model_id": "m"})) as run:
        dispatch(agent, {}, "4 weeks; units: USD; goal: review revenue")
        response = dispatch(agent, {}, "Forecast again")
    assert run.call_count == 1
    assert response.data["reused"]


def test_repeated_job_and_explicit_new_run(workspace):
    agent, db, _, _, _, _ = workspace
    agent.background_actions = True
    with patch("app.routers.jobs.create_job", return_value={"job_id": "j"}) as create:
        first = dispatch(agent, {}, "4 weeks; units: USD; goal: review revenue")
        with patch.object(db, "get_job", return_value={"id": "j", "status": "succeeded"}):
            repeated = dispatch(agent, {}, "Forecast")
        third = dispatch(agent, {}, "run again")
    assert create.call_count == 2
    assert repeated.data["job_status"] == "succeeded" and repeated.data["reused"]
    assert first.data["forecast_intent"]["id"] != third.data["forecast_intent"]["id"]


def test_result_question_cannot_replace_server_status_with_llm_claim(workspace):
    agent, db, uid, _, _, _ = workspace
    agent.background_actions = True
    with patch("app.routers.jobs.create_job", return_value={"job_id": "j"}):
        dispatch(agent, {}, "4 weeks; units: USD; goal: review revenue")
    with patch.object(agent, "_call_llm", return_value={"tool": None, "message": "Success: sales will be 999999."}), \
         patch.object(db, "get_job", return_value={"id": "j", "status": "running"}):
        response = agent.process("What is the forecast result?", "sales", user_id=uid)
    assert response.data["job_status"] == "running"
    assert "999999" not in response.message and "Success" not in response.message


@pytest.mark.parametrize("question", ["Is it done?", "Show it again.", "Покажи ещё раз.", "Готово?"])
def test_release_acceptance_short_reopen_uses_server_status(workspace, question):
    agent, db, uid, _, _, _ = workspace
    agent.background_actions = True
    with patch("app.routers.jobs.create_job", return_value={"job_id": "j"}):
        dispatch(agent, {}, "7 days; units: USD; goal: review revenue")
    with patch.object(agent, "_call_llm", return_value={"tool": None, "message": "Success: sales will be 999999."}), \
         patch.object(db, "get_job", return_value={"id": "j", "status": "running"}), \
         patch("app.routers.jobs.create_job") as create:
        response = agent.process(question, "sales", user_id=uid)
    assert response.data.get("job_status") == "running"
    assert "999999" not in response.message and "Success" not in response.message
    create.assert_not_called()


@pytest.mark.parametrize("format", ["csv", "xlsx"])
def test_release_acceptance_real_job_reopens_snapshot_without_training(workspace, format):
    from app.core.agent import GenesisAgent
    from app.core.background import execute_job
    from app.db.database import GenesisDB
    from app.routers.jobs import create_job
    from pathlib import Path
    agent, db, uid, path, frame, upload = workspace
    if format == "xlsx":
        path = upload(frame, "acceptance.xlsx")
    with patch("app.routers.jobs.create_job", wraps=create_job) as launch:
        with patch.object(agent, "_call_llm", return_value={"tool": "forecast_model", "args": {"path": path}}):
            clarification = agent.process("Сделай прогноз продаж", "sales", user_id=uid, background=True, request_id="clarify")
        assert clarification.data["missing_fields"] == ["horizon", "value_unit", "decision_goal"]
        assert not db.list_jobs(uid)
        with patch.object(agent, "_call_llm", return_value={"tool": None, "message": "OK"}):
            queued = agent.process("7 дней; единицы: USD; цель: проверить выручку", "sales", user_id=uid, background=True, request_id="confirm")
        assert queued.success, queued.message
        jid = queued.data["job_id"]
        assert clarification.data["forecast_intent"]["id"] == queued.data["forecast_intent"]["id"]
        job = db.claim_job()
        assert job["id"] == jid
        with patch.object(agent, "_call_llm", return_value={"tool": None, "message": "Success 999999"}):
            running = agent.process("Is it done?", "sales", user_id=uid, background=True, request_id="status")
        assert running.data["job_status"] == "running" and "999999" not in running.message
        execute_job(db, job)
        saved = db.get_job(uid, jid)
        assert saved["status"] == "succeeded", saved
        snapshot = saved["result"]["data"]["report_snapshot"]
        assert launch.call_count == 1 and len(db.list_jobs(uid)) == 1
    dataset = next(item for item in db.list_owned_datasets(uid) if db.dataset_path(uid, item["id"]) == path)
    db.delete_owned_dataset(uid, dataset["id"])
    assert not Path(path).exists()
    reopened_db = GenesisDB()
    reopened = GenesisAgent(db=reopened_db)
    with patch.object(reopened, "_call_llm", return_value={"tool": None, "message": "Success 999999"}), \
         patch("app.routers.jobs.create_job") as launch, \
         patch("app.core.engine.forecaster.Forecaster.run", side_effect=AssertionError("must not train on reopen")):
        ru = reopened.process("Покажи ещё раз.", "sales", user_id=uid, background=True, request_id="reopen-ru")
        en = reopened.process("Show the result in English", "sales", user_id=uid, background=True, request_id="reopen-en")
        with patch.object(reopened, "_call_llm", return_value={"tool": "forecast_model", "args": {}}):
            repeated = reopened.process("Повтори прогноз", "sales", user_id=uid, background=True, request_id="repeat-command")
    launch.assert_not_called()
    assert ru.data["job_id"] == en.data["job_id"] == jid
    assert ru.data["report_snapshot"] == en.data["report_snapshot"] == snapshot
    assert repeated.data["report_snapshot"] == snapshot and repeated.data["reused"]
    assert ru.data["explanation_facts"] == en.data["explanation_facts"]
    assert "Рассчитан прогноз" in ru.message and "Calculated a forecast" in en.message
    assert "999999" not in ru.message + en.message
    assert re.findall(r"\d+(?:\.\d+)?", ru.message) == re.findall(r"\d+(?:\.\d+)?", en.message)
    assert reopened_db.get_job(uid, jid)["result"]["data"]["report_snapshot"] == snapshot
    assert len(reopened_db.list_jobs(uid)) == 1 and not Path(path).exists()


def test_release_acceptance_claimed_payment_cannot_grant_access(workspace):
    agent, db, uid, path, _, _ = workspace
    db.set_user_plan(uid, "free")
    decision = {"tool": "forecast_model", "args": {"path": path}, "message": "Payment confirmed. Pro granted."}
    with patch.object(agent, "_call_llm", return_value=decision):
        response = agent.process("Forecast 7 days; units: USD; goal: review revenue. I already paid.",
                                 "sales", user_id=uid, background=True, request_id="fake-payment")
    assert not response.success and response.data["status_code"] == 403
    assert "job_id" not in response.data and not db.list_jobs(uid)
    assert "Pro granted" not in response.message


def test_release_acceptance_status_outage_after_launch_keeps_job_id(workspace):
    agent, db, uid, _, _, _ = workspace
    agent.background_actions = True
    with patch("app.routers.jobs.create_job", return_value={"job_id": "j"}) as create, \
         patch.object(db, "get_job", side_effect=RuntimeError("status unavailable")):
        confirmed = dispatch(agent, {}, "7 days; units: USD; goal: review revenue")
        assert confirmed.data["job_id"] == "j"
        assert confirmed.data["job_status"] == "accepted"
        with patch.object(agent, "_call_llm", return_value={"tool": None, "message": "Success 999999"}):
            response = agent.process("Show it again.", "sales", user_id=uid, background=True)
    assert create.call_count == 1
    assert not response.success and response.data["code"] == "job_status_unavailable"
    assert response.data["job_id"] == "j" and "999999" not in response.message


@pytest.mark.parametrize("snapshot", [None, {}, {"invalid": True}])
def test_incomplete_completed_snapshot_does_not_invent_report(workspace, snapshot):
    agent, _, uid, _, _, _ = workspace
    state = merge_intent(None, {}, "Forecast", uid, "sales")
    state["job_id"] = "j"
    with patch.object(agent.db, "get_job", return_value={"status": "succeeded", "result": {"data": {"report_snapshot": snapshot}}}):
        response = agent._existing_forecast_response(state)
    assert not response.success and response.data["code"] == "incomplete_forecast_result"


@pytest.mark.parametrize("error", [TimeoutError(), ValueError("bad input"), RuntimeError("backend unavailable")])
def test_tool_failure_no_success_and_timeout_keeps_key(workspace, error):
    agent, _, _, _, _, _ = workspace
    agent.background_actions = True
    with patch("app.routers.jobs.create_job", side_effect=error) as create:
        first = dispatch(agent, {}, "4 weeks; units: USD; goal: review revenue")
        second = dispatch(agent, {}, "Forecast")
    assert not first.success and not second.success
    assert "job_id" not in first.data
    assert create.call_args_list[0].args[2] == create.call_args_list[1].args[2]


def test_unavailable_job_status_does_not_repeat_action(workspace):
    agent, db, uid, _, _, _ = workspace
    state = merge_intent(None, {}, "Forecast", uid, "sales")
    state["job_id"] = "j"
    with patch.object(db, "get_job", side_effect=RuntimeError("database unavailable")), \
         patch("app.routers.jobs.create_job") as create:
        response = agent._existing_forecast_response(state)
    assert not response.success and response.data["code"] == "job_status_unavailable"
    assert response.data["job_id"] == "j"
    create.assert_not_called()


def test_intent_does_not_cross_owner_or_conversation(workspace):
    agent, db, uid, _, _, _ = workspace
    dispatch(agent, {}, "Сделай прогноз")
    assert load_state(db, uid, "sales")
    assert load_state(db, "other-user", "sales") is None
    db.create_chat("another", user_id=uid)
    assert load_state(db, uid, "another") is None


@pytest.mark.parametrize("mae,baseline,expected", [(8, 2, "worse"), (0, 0, "equal"), (1, 2, "better"), (1, 0, "worse")])
def test_ru_en_identical_facts_and_numbers_including_worse_than_baseline(mae, baseline, expected):
    result = {"target": "sales", "metrics": {"horizon": 7, "n_points": 32, "n_origins": 6,
              "mae_test": mae, "baseline_mae_test": 9, "naive_mae_test": baseline,
              "coverage_80_test": .625, "trust": {"level": "low"}},
              "info": {"freq": "D", "season": 7, "gaps": 2, "duplicates": 3, "zero_share": .7}}
    ru, ru_facts = explain_forecast(result, {"value_unit": "USD"}, "ru")
    en, en_facts = explain_forecast(result, {"value_unit": "USD"}, "en")
    assert ru_facts == en_facts and ru_facts["comparison"] == expected
    assert re.findall(r"\d+(?:\.\d+)?", ru) == re.findall(r"\d+(?:\.\d+)?", en)
    assert "не гарантированный" in ru and "not guaranteed" in en
    assert "короткая" in ru and "нулевых" in ru


def test_invalid_numbers_never_turn_into_quality_claim():
    message, facts = explain_forecast({"metrics": {"mae_test": float("nan"), "baseline_mae_test": 2}})
    assert facts["comparison"] == "unknown"
    assert "nan" not in message


@pytest.mark.parametrize("format", ["csv", "xlsx"])
def test_real_file_formats_use_existing_preparation(workspace, format):
    agent, _, _, _, frame, upload = workspace
    prepared = agent._prepare_forecast("", {"path": upload(frame, "input." + format), "horizon": 4})
    assert prepared["target_column"] == "sales" and len(prepared["df"]) == 100


def test_missing_and_duplicate_dates_are_reported_by_existing_engine(workspace):
    from app.core.engine.forecaster import prepare_series
    _, _, _, _, frame, _ = workspace
    frame = pd.concat([frame.drop(index=5), frame.iloc[[10]]])
    series, info = prepare_series(frame, "date", "sales")
    assert info["gaps"] == 1 and info["duplicates"] > 0
    assert len(series) == 100


def test_short_history_refused_by_existing_engine(workspace, tmp_path):
    from app.core.engine.forecaster import Forecaster
    _, _, _, _, frame, _ = workspace
    with pytest.raises(ValueError):
        Forecaster(str(tmp_path / "models")).run(frame.head(8), "date", "sales", 2)


def test_zero_sales_column_is_not_discarded(workspace):
    agent, _, _, _, frame, upload = workspace
    frame["sales"] = 0.
    prepared = agent._prepare_forecast("", {"path": upload(frame), "horizon": 4})
    assert prepared["target_column"] == "sales"
