"""Единая проверка явных параметров прогнозного отчёта."""
def inspect_forecast(frame,date_column,target_column,horizon,aggregation):
    from app.core.engine.forecaster import prepare_series
    from app.core.engine.transformers import looks_like_id
    import pandas as pd
    issues=[]
    if date_column==target_column or date_column not in frame or target_column not in frame:
        return {'eligible':False,'minimum_points':24,'maximum_horizon':0,'issues':[{'code':'invalid_columns','message':'Choose different existing date and metric columns.','severity':'error'}]}
    if not pd.api.types.is_numeric_dtype(frame[target_column]) or looks_like_id(frame[target_column],target_column):
        issues.append({'code':'invalid_metric','message':'The metric needs numeric values and must not be an identifier.','severity':'error'})
    series,info=prepare_series(frame,date_column,target_column,aggregation)
    if horizon is None:
        horizon = min(info["season"] if info["season"] > 1 else 12,max(1,len(series)//4))
    minimum=max(24,2*max(info['season'],3)+horizon)
    maximum=max(1,len(series)//4)
    if len(series)<minimum or not 1<=horizon<=maximum:
        issues.append({'code':'insufficient_history','message':f'Requested horizon needs at least {minimum} periods; maximum horizon is {maximum}.','severity':'error'})
    return {'eligible':not issues,'minimum_points':minimum,'maximum_horizon':maximum,'issues':issues,'info':info,'points':len(series)}
