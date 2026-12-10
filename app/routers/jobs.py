from typing import Literal, Optional
from fastapi import APIRouter, Depends, Header, HTTPException
from pydantic import BaseModel, ConfigDict, Field, model_validator
from app.core.auth import get_current_user_id
from app.db.database import GenesisDB

router = APIRouter()


class JobRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["model_build","retrain","improve","train","forecast","code_generate","model_create"]
    payload: dict = Field(default_factory=dict)
    report_quote_id: str | None = Field(default=None,min_length=1,max_length=200)

    @model_validator(mode="after")
    def validate_payload(self):
        if self.report_quote_id and self.kind != "forecast":
            raise ValueError("Report quotes can only start a forecast")
        from app.api.contracts import DatasetBuildRequest, RetrainRequest
        from app.core.tool_contracts import TrainArgs, ForecastArgs, CodeArgs, CreateModelArgs
        if self.kind == "model_build":
            data = DatasetBuildRequest.model_validate(self.payload).model_dump(exclude_none=True)
        elif self.kind in {"retrain", "improve"}:
            model_id = self.payload.get("model_id")
            if not isinstance(model_id, str) or not 0 < len(model_id) <= 200:
                raise ValueError("model_id is required")
            data = RetrainRequest.model_validate({k: v for k, v in self.payload.items() if k != "model_id"}).model_dump(exclude_none=True)
            data["model_id"] = model_id
        elif self.kind == "code_generate":
            data = CodeArgs.model_validate({k: v for k, v in self.payload.items() if k != "path"}).model_dump(exclude_none=True)
            data["path"] = self.payload.get("path")
        else:
            contract = CreateModelArgs if self.kind == "model_create" else TrainArgs if self.kind == "train" else ForecastArgs
            payload = dict(self.payload)
            dataset_id = payload.pop("dataset_id", None) if self.kind in {"train", "forecast"} else None
            data = contract.model_validate(payload).model_dump(exclude_none=True)
            if dataset_id is not None:
                import re
                if not isinstance(dataset_id, str) or not re.fullmatch(r"[a-f0-9]{32}", dataset_id):
                    raise ValueError("Invalid dataset_id")
                data["dataset_id"] = dataset_id
        path = data.get("dataset_path") if self.kind in {"model_build", "retrain", "improve"} else data.get("path")
        if not data.get("dataset_id") and (not isinstance(path, str) or not 0 < len(path) <= 4096):
            raise ValueError("A dataset path or owned dataset_id is required")
        self.payload = data
        return self


class ForecastPreview(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dataset_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    date_column: str = Field(min_length=1, max_length=200)
    target_column: str = Field(min_length=1, max_length=200)
    horizon: int = Field(default=14, ge=1, le=365, strict=True)
    agg: Literal["sum", "mean"] = "sum"

    @model_validator(mode="after")
    def different_columns(self):
        if self.date_column == self.target_column:
            raise ValueError("Choose different date and metric columns")
        return self


def _owned_table(db, user_id, dataset_id):
    from pathlib import Path
    from app.core.paths import is_owned_path
    from app.core.engine.verification import load_table
    path = db.dataset_path(user_id, dataset_id)
    if not path or not is_owned_path(path, user_id) or not db.restore_artifact(path) or not Path(path).is_file():
        raise HTTPException(status_code=404, detail="Dataset not found")
    try:
        return load_table(path)
    except (ValueError, OSError):
        raise HTTPException(status_code=422, detail="Could not read the uploaded table") from None


@router.post("/api/forecasts/preview")
def preview_forecast(body: ForecastPreview, user_id: str = Depends(get_current_user_id)):
    from app.core.engine.forecaster import prepare_series
    from app.core import plans
    db = GenesisDB()
    frame = _owned_table(db, user_id, body.dataset_id)
    try:
        from app.core.forecast_validation import inspect_forecast
        validation = inspect_forecast(frame,body.date_column,body.target_column,body.horizon,body.agg)
        series, info = prepare_series(frame, body.date_column, body.target_column, body.agg)
    except ValueError as error:
        if "finite numeric" in str(error):
            raise HTTPException(status_code=422, detail="The metric needs numeric values. For decimal-comma CSV, save as XLSX or export with decimal points.") from None
        raise HTTPException(status_code=422, detail="Choose a readable date column and a numeric metric") from None
    except (KeyError, TypeError):
        raise HTTPException(status_code=422, detail="Choose a readable date column and a numeric metric") from None
    need = max(24, 2 * max(info["season"], 3) + body.horizon)
    horizon_limit = max(1, len(series) // 4)
    warnings = list(info.get("notes", []))
    zero_share = float((series == 0).mean())
    if zero_share >= 0.4:
        warnings.append("Many periods have zero values. Sparse sales require special care; do not use this as an inventory purchase plan.")
    from app.core.report_quotes import ReportQuotes
    quotes = [q for q in ReportQuotes(db,user_id).list() if q['status'] == 'paid' and not q.get('job_id')]
    reason = plans.gate_message(db,user_id,'server_training') or plans.gate_message(db,user_id,'model')
    can_run = reason is None or bool(quotes)
    return {"contract_version":1,"points":len(series),"frequency":info['freq'],"gaps":info.get('gaps',0),
            "duplicates":info.get('duplicates',0),"warnings":warnings,"eligible":validation['eligible'],
            "minimum_points":need,"maximum_horizon":horizon_limit,"can_run":can_run,
            "validation":{k:v for k,v in validation.items() if k not in ('info','points')},
            "parameters":body.model_dump(),"report_quotes":quotes,
            "access":{"can_run":can_run,"reason_code":None if can_run else 'report_access_required',
                      "message":None if can_run else 'An agreed paid one-off report or existing server-training access is required. No subscription is bought here.'},
            "note":"Preview does not train a model or charge a fee."}



@router.post("/api/jobs", status_code=202)
def create_job(body: JobRequest, user_id: str = Depends(get_current_user_id),
               idempotency_key: Optional[str] = Header(None, alias="Idempotency-Key")):
    from app.core.usage import operation_key, fingerprint
    from app.core import plans
    db = GenesisDB()
    requested_id = operation_key(user_id,"job",idempotency_key)
    request_hash = fingerprint(body.model_dump(exclude_none=True))
    if requested_id:
        saved = db.read_document('job-request:'+requested_id,{})
        actual_id = saved.get('job_id',requested_id)
        previous = db.get_job(user_id,actual_id)
        if previous and saved:
            if saved['hash'] != request_hash:
                raise HTTPException(status_code=409,detail="Idempotency key was used with a different request")
            return {"job_id":actual_id,"status_url":f"/api/jobs/{actual_id}","contract_version":1}
    if body.report_quote_id and not db.is_email_verified(user_id):
        raise HTTPException(status_code=403,detail={"code":"email_unverified","message":"Verify your email before starting a paid report."})
    reason = None if body.report_quote_id else (plans.gate_message(db,user_id,"server_training") or (plans.gate_message(db,user_id,"model") if body.kind == "forecast" else None))
    if reason:
        raise HTTPException(status_code=403,detail=reason)
    from app.core.paths import is_owned_path
    data = dict(body.payload)
    path_key = "dataset_path" if body.kind in {"model_build", "retrain", "improve"} else "path"
    if data.get("dataset_id"):
        data[path_key] = db.dataset_path(user_id, data.pop("dataset_id"))
    path = data.get(path_key)
    if not path or not is_owned_path(path, user_id):
        raise HTTPException(status_code=404, detail="Dataset not found")
    from pathlib import Path
    if not db.restore_artifact(path) or not Path(path).is_file():
        raise HTTPException(status_code=404, detail="Dataset not found")
    if body.kind == "forecast":
        from app.core.forecast_validation import inspect_forecast
        from app.core.agent import GenesisAgent, AgentResponse
        agent = GenesisAgent(db=db)
        agent.current_user_id = user_id
        prepared = agent._prepare_forecast("", data)
        if isinstance(prepared, AgentResponse):
            raise HTTPException(status_code=422, detail={"message": prepared.message, **(prepared.data or {})})
        try:
            validation = inspect_forecast(prepared['df'],prepared['date_column'],prepared['target_column'],prepared.get('horizon'),prepared['agg'])
        except (ValueError,TypeError) as error:
            raise HTTPException(status_code=422,detail={"code":"invalid_series","message":str(error)}) from None
        if not validation['eligible']:
            issue=validation['issues'][0]
            raise HTTPException(status_code=422,detail={"code":issue['code'],"message":issue['message'],"validation":validation})
        display = {k:data[k] for k in ("value_unit","decision_goal","language","metric_name") if k in data}
        data = {k: v for k, v in prepared.items() if k != "df" and v is not None}
        data.update(display)
    if body.kind in {"retrain", "improve"}:
        from app.core.engine.registry import ModelRegistry
        try:
            record = ModelRegistry().get_record(data["model_id"])
        except KeyError:
            raise HTTPException(status_code=404, detail="Model not found")
        if (record.get("metadata") or {}).get("author") != user_id:
            raise HTTPException(status_code=404, detail="Model not found")
    try:
        if body.report_quote_id:
            data['_report_quote_id'] = body.report_quote_id
        jid = db.enqueue_job(user_id,body.kind,data,requested_id,request_hash=request_hash,report_quote_id=body.report_quote_id)
    except KeyError:
        raise HTTPException(status_code=404,detail="Quote not found") from None
    except ValueError as error:
        raise HTTPException(status_code=409,detail=str(error)) from error
    return {"job_id":jid,"status_url":f"/api/jobs/{jid}","contract_version":1}


@router.get("/api/jobs")
def list_jobs(user_id: str = Depends(get_current_user_id)):
    return {"jobs": GenesisDB().list_jobs(user_id)}


@router.get("/api/jobs/{job_id}")
def get_job(job_id: str,user_id: str = Depends(get_current_user_id)):
    job = GenesisDB().get_job(user_id,job_id)
    if not job:
        raise HTTPException(status_code=404,detail="Job not found")
    from app.api.forecast_contract import job_contract
    return job_contract(job,GenesisDB(),user_id)


@router.delete("/api/jobs/{job_id}")
def cancel_job(job_id: str,user_id: str = Depends(get_current_user_id)):
    db = GenesisDB()
    if not db.get_job(user_id,job_id):
        raise HTTPException(status_code=404,detail="Job not found")
    if not db.cancel_job(user_id,job_id):
        raise HTTPException(status_code=409,detail="Job not found or already finished")
    return {"status":"cancelled"}


@router.get("/api/jobs/{job_id}/report")
def job_report(job_id: str, lang: Literal["en", "ru"] = "en", format: Literal["html", "csv"] = "html",
               user_id: str = Depends(get_current_user_id)):
    db = GenesisDB()
    job = db.get_job(user_id, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if job["kind"] != "forecast" or job["status"] != "succeeded":
        raise HTTPException(status_code=409, detail="A completed forecast is required")
    from app.api.forecast_contract import check_report_access
    check_report_access(db,user_id,job_id)
    from app.core.forecast_reports import job_snapshot
    snapshot = job_snapshot(job)
    if not snapshot:
        raise HTTPException(status_code=409, detail="This older forecast has no report snapshot. Create a new forecast to export it.")
    from app.api.forecast_download import forecast_download
    return forecast_download(snapshot, lang, format)
