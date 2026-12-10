"""Регрессии клиентского пути; без провайдера оплаты и отправки внешних писем."""
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
import pytest
import app.main
from app.db.database import GenesisDB


def test_worker_retry_counts_one_monthly_job(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    from tests.pro_user import make_pro_user
    from app.core import plans
    from app.core.job_context import job_scope
    db=GenesisDB();make_pro_user(db,'ordinary')
    with job_scope('stable-job','ordinary'):
        assert plans.start_server_job(db,'ordinary') is None
    with job_scope('stable-job','ordinary'):
        assert plans.start_server_job(GenesisDB(),'ordinary') is None
    assert db.count_feature_use_this_month('ordinary','server_job')==1


def test_horizon_is_rejected_instead_of_silently_reduced(tmp_path):
    import pandas as pd,numpy as np
    from app.core.engine.forecaster import Forecaster
    frame=pd.DataFrame({'date':pd.date_range('2026-01-01',periods=100),'sales':100+np.sin(np.arange(100))})
    with pytest.raises(ValueError,match='horizon|Horizon'):
        Forecaster(tmp_path).run(frame,'date','sales',40)


def test_cancel_foreign_job_does_not_reveal_its_status(tmp_path,monkeypatch):
    from fastapi.testclient import TestClient
    from app.core.auth import create_token
    monkeypatch.chdir(tmp_path);db=GenesisDB()
    owner=db.create_user('owner@sample.test','unused')['id'];other=db.create_user('other@sample.test','unused')['id']
    job=db.enqueue_job(owner,'forecast',{'path':'owned.csv'})
    c=TestClient(app.main.app);headers={'Authorization':'Bearer '+create_token(other)}
    assert c.delete('/api/jobs/'+job,headers=headers).status_code==404
    assert c.delete('/api/jobs/missing',headers=headers).status_code==404


def test_missing_history_never_uses_future_values():
    import pandas as pd,numpy as np
    from app.core.engine.forecaster import prepare_series
    frame=pd.DataFrame({'date':pd.date_range('2026-01-01',periods=60),'sales':100+np.sin(np.arange(60))})
    frame.loc[30,'sales']=np.nan
    changed=frame.copy();changed.loc[31,'sales']=99999
    one,_=prepare_series(frame,'date','sales');two,_=prepare_series(changed,'date','sales')
    assert one.iloc[30]==two.iloc[30]==one.iloc[29]


def test_production_registration_refuses_missing_mail_configuration(tmp_path,monkeypatch):
    from fastapi.testclient import TestClient
    from app.config import settings
    monkeypatch.chdir(tmp_path);monkeypatch.setattr(settings,'debug',False)
    monkeypatch.setattr(settings,'genesis_pilot_enabled',False)
    with patch('app.core.email_sender.send_verification_email') as send:
        response=TestClient(app.main.app).post('/api/auth/register',json={'email':'normal@sample.test','password':'Strong-123','name':'Normal'})
    assert response.status_code==503 and 'Email verification' in response.json()['detail']
    assert GenesisDB().get_user_by_email('normal@sample.test') is None
    send.assert_not_called()


def test_zero_error_baseline_does_not_invent_improvement_percentage(tmp_path):
    import pandas as pd
    from app.core.engine.forecaster import Forecaster
    frame=pd.DataFrame({'date':pd.date_range('2026-01-01',periods=100),'sales':[0.]*100})
    result=Forecaster(tmp_path).run(frame,'date','sales',7)
    assert result['metrics']['improvement_vs_best_simple_pct'] is None
    assert result['metrics']['comparison_vs_best_simple']=='equal'
