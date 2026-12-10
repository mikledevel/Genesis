"""Контекст только подтверждённого сервером задания; не аргументы LLM."""
from contextlib import contextmanager
from contextvars import ContextVar

current_job = ContextVar('current_job',default=None)


@contextmanager
def job_scope(job_id,user_id,report_quote_id=None):
    token=current_job.set({'id':job_id,'user_id':user_id,'report_quote_id':report_quote_id})
    try:
        yield
    finally:
        current_job.reset(token)


def report_access(db,user_id):
    context=current_job.get()
    if not context or context['user_id']!=user_id or not context.get('report_quote_id'):
        return False
    from app.core.report_quotes import ReportQuotes
    try:
        quote=ReportQuotes(db,user_id).get(context['report_quote_id'])
    except KeyError:
        return False
    return quote.get('job_id')==context['id'] and quote['status'] in ('paid','ready')
