# Forecast API: согласование LLM / Backend

Согласовано сообщениями в чатах LLM Engineer и Backend 7 декабря 2026; проверка реализации продолжается 8 декабря. Этот файл фиксирует договор, а не утверждает, что все серверные изменения уже поставлены.

## Ответственность

LLM Engineer: app/core/agent.py, tool_contracts.py, forecast_dialogue.py, forecast_explanation.py, свои eval/tests. Backend: routers/jobs.py, auth.py, db/jobs/reliability/artifacts, core/background.py, job_runner.py, forecast_validation.py, job_context.py, forecast_reports.py, static/jobs.js и reports.js. Численный движок уже существует: app/core/engine/forecaster.py. Второй движок не создаётся.

## Совместимые поля

ForecastArgs сохраняет path/target/target_column/date_column/horizon/horizon_unit/agg и старые training поля. Добавлены optional value_unit (строка 1–80), decision_goal (1–500), metric_name (1–200), language (ru/en). Это только контекст отображения; он не разрешает доступ, оплату, квоту и не задаёт метрики. Контекст необходимо сохранить в очереди и snapshot.display_context; create_snapshot(..., display_context=None) — согласованное расширение Backend. Старые snapshots читаются без контекста.

Диалог требует метрику, дату/значение, единицу, горизонт и решение. Если в файле ровно одна подходящая дата и числовой столбец, они определяются существующей проверкой. Метрика по умолчанию называется именем столбца. Неоднозначные поля уточняются. Прямой серверный API остаётся совместимым: диалоговая полнота не меняет права серверных клиентов.

## Preview / launch / result

Предложение Backend принято: contract_version=1 (не путать со snapshot.schema_version); preview.validation {eligible,minimum_points,maximum_horizon,issues:[{code,message,severity}]}, access {can_run,reason_code,message}, parameters {dataset_id,date_column,target_column,horizon,agg}; legacy warnings сохраняются.

POST /api/jobs: kind=forecast, payload с проверяемыми параметрами, Idempotency-Key UUID одного подтверждённого намерения. Один UUID сохраняется при уточнениях, сетевых повторах и неизвестном исходе. Изменённый payload с тем же ключом -> 409. Тот же ключ -> прежнее задание, даже если изменились тариф/исходник. Сознательное новое «повторить расчёт / run again» создаёт новый UUID. Нельзя считать новую реплику новым согласием на тот же дорогой расчёт. Agent вызывает единый create_job; не делает самостоятельный тарифный gate перед replay. Ownership/quotas/дедупликация атомарны на сервере.

report_quote_id — только верхний JobRequest, только из проверенного серверного выбора клиента. Не включать в LLM tools и не извлекать из текста. Оплаченный собственный счёт атомарно связан с одним job, не меняет весь тариф.

GET job: status — источник истины; error_detail {code,message,retryable}, exports {ru_html,en_html,csv} только для пригодного snapshot. Pending/running не означают готовый результат. На timeout нет заявления об успехе. Агент получает финальные метрики/snapshot из сохранённого результата, не придумывает числа и не запускает двигатель ради экспорта/перевода.

## Ошибки, необходимые LLM

invalid_tool_arguments; forecast_needs_details с missing_fields; ambiguous_date/ambiguous_target с вариантами; insufficient_history с minimum_points/actual_points; unsupported_horizon с maximum_horizon; invalid_dates/non_numeric_target; forbidden/not_found без раскрытия чужих объектов; quota_exceeded/payment_required; idempotency_conflict; tool_timeout/operation_status_unknown/tool_unavailable/job_status_unavailable; worker_failed с безопасным сообщением и retryable. Конкретное сопоставление кодов существующим HTTP-ошибкам — ответственность Backend, не подменять код произвольным текстом LLM.

## Вычисления и ограничения

mae_test сравнивается с минимумом baseline_mae_test (сезонный), naive_mae_test, ma_mae_test, mean_mae_test на той же проверке. Нулевой baseline сравнивается напрямую без деления. Отрицательный выигрыш не скрывается. RU/EN используют один explanation_facts; LLM не переводит числовые результаты. Интервалы — оценка с наблюдённым coverage, не гарантия.

Подтверждённые риски исходного engine: тихое ограничение горизонта; двусторонняя интерполяция до разделения; неодинаковые ограничения preview/run; заполнение пропусков и объединение дублей. Backend сообщил, что исправляет общий eligibility, отказ вместо clamp, causal fill и маску наблюдаемых целей в backtest. До отдельных выполненных тестов эти исправления не считаются проверенными LLM Engineer.

Остаются одна метрика, приблизительный перевод календарных единиц в шаги, неизвестные акции и будущие изменения, отсутствие многотоварного/закупочного планирования. Реальные live LLM оценки и измерение бизнес-результата пользователя отделяются от offline replay проверок.

## Итог LLM Engineer — 10 декабря 2026

Стабильные изменения LLM: app/core/agent.py; app/core/tool_contracts.py; новые app/core/forecast_dialogue.py и app/core/forecast_explanation.py. По дополнительному согласованию Backend также presentation app/core/report.py и tests/test_report.py. Backend-owned routers/jobs, db, background, job_runner, forecast_reports и численный engine не редактировал.

Проверки: tests/test_sales_agent_eval.py, tests/test_sales_kb_eval.py, совместимые обновления tests/test_forecaster.py, отдельные формулировки eval/sales/heldout.json, воспроизводимый runner scripts/check_sales_agent.py. Финальный выбранный набор 159 passed /29.03s, 12 ResourceWarning тестовых SQLite; exit_code=0. В нём 34 параметризованные agent/KB проверки. Подробные фактические результаты: artifacts/evals/sales-agent/results.json, JUnit results.xml. Аудит и границы измерения: docs/LLM_AGENT_AUDIT_2026-12-10.md. Это не сравнение качества живой модели до/после.

В текущем коде snapshot сохраняет display_context и передаёт его в render_forecast_result; _do_forecast передаёт context в create_snapshot. Worker вызывает _do_forecast напрямую и не повторяет сбор контекста. Прямой legacy _queue_tool продолжает разрешать названия столбцов/горизонт из message без самостоятельного тарифного gate; разговорный UUID-путь подготовлен раньше dispatch. Structured HTTP error detail возвращается пользователю через message/data/code/validation.

HTML теперь использует общий объяснитель, прямо сравнивает MAE, условно описывает forward_fill для новых рядов и linear interpolation для старых snapshots без признака. При обновлении renderer старые HTML меняют текст; численные snapshots сохраняются. Побайтное равенство повторного экспорта действует в одной версии renderer.

Что остаётся Backend: общий интеграционный full suite; стабильное документирование кодов eligibility/error; атомарные права/квоты/idempotency и связка разового оплаченного отчёта только через доверенный server context. Для нулевого best_simple процент улучшения математически не определён. После согласования Backend заменил прежний 0.0 на null и добавил comparison_vs_best_simple; presentation сравнивает сами вычисленные MAE и не трактует null как равенство качества.

Разговорная дедупликация действует в owner+chat по сохранённому intent и одинаковому request_id, включая сетевой retry до сохранения состояния. Отдельная серверная атомарная идентификация двух одновременных новых подтверждений с разными request_id пока не добавлена. LLM не объявляет это глобальной гарантией дедупликации.

Общая проверка Backend завершилась 10 декабря: clean-copy 1190 passed, 8 skipped, 210 warnings, 8 subtests passed /179.89s. Последние две защиты LLM от неизвестной ошибки запуска/чтения job новее этой копии; они дополнительно проверены актуальным scoped run 159 passed. Эта граница snapshot зафиксирована в итоговом аудите; общего успеха на невыполненном прогоне не заявляем.
