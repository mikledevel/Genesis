"""Обычный клиент: HTTP, настоящий worker/model и локально перехваченное письмо.

Оплата — подготовленная тестовая запись, не проверка платёжного провайдера.
"""
import io
import re
import time
from pathlib import Path
from unittest.mock import Mock,patch
import numpy as np
import pandas as pd
import pytest
import app.main
from fastapi.testclient import TestClient
from app.config import settings
from app.db.database import GenesisDB
from app.core.auth import create_token
from app.core.report_quotes import ReportQuotes


@pytest.mark.parametrize('extension',['csv','xlsx'])
def test_ordinary_free_customer_report_lifecycle(tmp_path,monkeypatch,extension):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(settings,'genesis_pilot_enabled',False)
    monkeypatch.setattr(settings,'stripe_report_payments_enabled',False)
    from app.core import email_sender
    emails=[]
    monkeypatch.setattr(email_sender,'_dispatch',lambda *args:emails.append(args))
    with TestClient(app.main.app) as client:
        registration=client.post('/api/auth/register',json={'email':'client@ordinary.test','password':'Strong-Report-123','name':'Client'})
        assert registration.status_code==200,registration.text
        uid=registration.json()['user']['id'];assert len(emails)==1
        token=re.search(r'verify_email=([A-Za-z0-9_-]+)',emails[0][2]).group(1)
        verified=client.post('/api/auth/verify-email/confirm',json={'token':token})
        assert verified.status_code==200
        login=client.post('/api/auth/login',json={'email':'client@ordinary.test','password':'Strong-Report-123'})
        assert login.status_code==200
        client.headers['Authorization']='Bearer '+login.json()['token']
        me=client.get('/api/auth/me').json()['user'];assert not me['is_admin'] and me['plan']=='free' and me['email_verified']
        frame=pd.DataFrame({'date':pd.date_range('2026-01-01',periods=160),'sales':100+10*np.sin(np.arange(160)*2*np.pi/7)})
        if extension=='csv':raw=frame.to_csv(index=False).encode()
        else:
            output=io.BytesIO();frame.to_excel(output,index=False);raw=output.getvalue()
        upload=client.post('/api/agent/upload',files={'file':('sales.'+extension,raw)})
        assert upload.status_code==200,upload.text
        dataset_id=upload.json()['dataset_id']
        payload={'dataset_id':dataset_id,'date_column':'date','target_column':'sales','horizon':7,'agg':'sum'}
        preview=client.post('/api/forecasts/preview',json=payload)
        assert preview.status_code==200 and preview.json()['eligible'] and not preview.json()['can_run']
        db=GenesisDB();store=ReportQuotes(db,uid);q=store.issue('test-operator','Test fixture: one report',9900,'usd')
        assert client.post('/api/report-quotes/'+q['id']+'/checkout',json={}).status_code==503
        provider=Mock();provider.v1.checkout.sessions.create.return_value={'id':'cs_fixture','url':'https://checkout.stripe.com/c/pay/fixture'}
        with patch('app.core.report_quotes.stripe_client',return_value=provider):
            store.checkout(q['id'],'https://example.test')
        session={'id':'cs_fixture','mode':'payment','payment_status':'paid','amount_total':9900,'currency':'usd','client_reference_id':uid,'payment_intent':'pi_fixture',
                 'metadata':{'purchase_type':'report','genesis_user_id':uid,'quote_id':q['id'],'attempt_id':store.get(q['id'])['checkout_attempt']}}
        assert store.mark_paid(q['id'],session)['status']=='paid'
        preview=client.post('/api/forecasts/preview',json=payload);assert preview.json()['can_run'] and preview.json()['report_quotes'][0]['id']==q['id']
        body={'kind':'forecast','payload':payload,'report_quote_id':q['id']}
        headers={'Idempotency-Key':'confirmed-customer-intent'}
        launched=client.post('/api/jobs',json=body,headers=headers)
        assert launched.status_code==202,launched.text
        jid=launched.json()['job_id']
        assert client.post('/api/jobs',json=body,headers=headers).json()['job_id']==jid
        changed=client.post('/api/jobs',json={**body,'payload':{**payload,'horizon':8}},headers=headers)
        assert changed.status_code==409
        alias_headers={'Idempotency-Key':'second-confirmation-same-report'}
        assert client.post('/api/jobs',json=body,headers=alias_headers).json()['job_id']==jid
        assert client.delete('/api/datasets/'+dataset_id).status_code==409
        deadline=time.monotonic()+80
        while time.monotonic()<deadline:
            job=client.get('/api/jobs/'+jid).json()
            if job['status'] in ('succeeded','failed'):break
            time.sleep(.25)
        assert job['status']=='succeeded',job
        assert job['exports']['ru_html'] and job['result']['data']['report_snapshot']['parameters']['horizon']==7
        assert GenesisDB().get_user_plan(uid)=='free' and db.count_feature_use_this_month(uid,'server_job')==0
        saved_exports={}
        for language,output_format in [('ru','html'),('en','html'),('en','csv')]:
            options=f'?lang={language}&format={output_format}'
            response=client.get('/api/jobs/'+jid+'/report'+options)
            assert response.status_code==200
            saved_exports[options]=response.content
        other=db.create_user('other@ordinary.test','unused')['id'];foreign={'Authorization':'Bearer '+create_token(other)}
        for path in ['/api/jobs/'+jid,'/api/jobs/'+jid+'/report','/api/registry/models/'+job['result']['data']['model_id'],'/api/report-quotes/'+q['id']+'/report']:
            assert client.get(path,headers=foreign).status_code==404,path
        assert client.post('/api/forecasts/preview',json=payload,headers=foreign).status_code==404
        assert client.delete('/api/datasets/'+dataset_id,headers=foreign).status_code==404
        source_path=db.dataset_path(uid,dataset_id)
        assert client.delete('/api/datasets/'+dataset_id).status_code==200
        assert client.get('/api/datasets').json()['datasets']==[]
        for options,content in saved_exports.items():
            assert client.get('/api/jobs/'+jid+'/report'+options).content==content
        assert client.post('/api/jobs',json=body,headers=headers).json()['job_id']==jid
        assert client.post('/api/jobs',json=body,headers=alias_headers).json()['job_id']==jid
        assert client.post('/api/jobs',json={'kind':'forecast','payload':payload},headers={'Idempotency-Key':'new-intent'}).status_code in (403,404)
        assert not Path(source_path).exists() and not db.restore_artifact(source_path)
    with TestClient(app.main.app) as restarted:
        restarted.headers['Authorization']='Bearer '+login.json()['token']
        with patch('app.core.engine.forecaster.Forecaster.run',side_effect=AssertionError('export must not train')):
            for options,content in saved_exports.items():
                assert restarted.get('/api/jobs/'+jid+'/report'+options).content==content
                assert restarted.get('/api/report-quotes/'+q['id']+'/report'+options).content==content
            assert restarted.get('/api/jobs/'+jid).json()['status']=='succeeded'
