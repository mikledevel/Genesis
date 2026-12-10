"""Совместимое представление задания: фактические статусы и владельческие ссылки."""
from fastapi import HTTPException


def check_report_access(db,user_id,job_id):
    binding=db.read_document('job-quote:'+job_id,{})
    if binding:
        from app.core.report_quotes import ReportQuotes
        store=ReportQuotes(db,user_id)
        store.reconcile_delivery(binding['quote_id'])
        if store.get(binding['quote_id'])['status'] != 'ready':
            raise HTTPException(status_code=409,detail='The paid report is not ready or its payment is being refunded.')


def job_contract(job,db,user_id):
    value={**job,'contract_version':1,'error_detail':None,'exports':{}}
    if job['status']=='failed':
        result=job.get('result')
        data=result.get('data') if isinstance(result,dict) else {}
        data=data if isinstance(data,dict) else {}
        value['error_detail']={'code':data.get('error_code') or data.get('code') or 'job_failed',
                               'message':job.get('error') or 'The job failed. Review the data before starting a new job.',
                               'retryable':False}
    from app.core.forecast_reports import job_snapshot
    snapshot=job_snapshot(job)
    if job['kind']=='forecast' and job['status']=='succeeded' and snapshot:
        from app.core.forecast_reports import Snapshot
        try:
            Snapshot.model_validate(snapshot)
            check_report_access(db,user_id,job['id'])
        except (ValueError,TypeError,HTTPException,KeyError):
            return value
        base='/api/jobs/'+job['id']+'/report?'
        value['exports']={'ru_html':base+'lang=ru&format=html','en_html':base+'lang=en&format=html','csv':base+'lang=en&format=csv'}
    return value
