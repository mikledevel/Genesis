"""Короткое объяснение вычисленного результата без вызова LLM и пересчёта прогноза."""
import math
import re


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value if math.isfinite(value) else None


def explanation_facts(result, context=None):
    context = context or {}
    metrics, info = result.get("metrics", {}), result.get("info", {})
    simple = [_number(metrics.get(key)) for key in (
        "baseline_mae_test", "naive_mae_test", "ma_mae_test", "mean_mae_test")]
    simple = [value for value in simple if value is not None and value >= 0]
    error = _number(metrics.get("mae_test"))
    error = error if error is not None and error >= 0 else None
    baseline = min(simple) if simple else None
    comparison = "unknown" if error is None or baseline is None else (
        "better" if error < baseline else "worse" if error > baseline else "equal")
    return {
        "metric": context.get("metric_name") or result.get("target") or "?",
        "value_unit": context.get("value_unit") or "",
        "decision_goal": context.get("decision_goal") or "",
        "horizon": metrics.get("horizon", result.get("horizon")),
        "frequency": metrics.get("frequency", info.get("freq", "?")),
        "mae": error, "best_simple_mae": baseline, "comparison": comparison,
        "n_origins": metrics.get("n_origins"), "n_points": metrics.get("n_points", info.get("n")),
        "coverage": _number(metrics.get("coverage_80_test")),
        "trust": (metrics.get("trust") or {}).get("level", "unknown"),
        "gaps": info.get("gaps", 0), "duplicates": info.get("duplicates", 0),
        "many_zeros": info.get("zero_share", 0) >= .4,
        "short_history": (metrics.get("n_points", info.get("n", 0)) or 0) < max(50, 4 * (info.get("season", 1) or 1)),
    }


def explain_forecast(result, context=None, language="en"):
    facts = explanation_facts(result, context)
    ru = language == "ru"
    def num(value):
        return "—" if value is None else format(value, ".6g")
    unit = " " + facts["value_unit"] if facts["value_unit"] else ""
    frequency = re.match(r"(\d*)([a-zA-Z]+)", str(facts["frequency"]))
    count, name = (int(frequency[1] or 1), frequency[2].upper()) if frequency else (None, "")
    labels = [("MIN", "мин.", "minutes"), ("H", "ч.", "hours"), ("D", "дн.", "days"), ("W", "нед.", "weeks"),
              ("M", "мес.", "months"), ("Q", "кв.", "quarters"), ("Y", "г.", "years")]
    period = next((f"{count} {r if ru else e}" for prefix, r, e in labels if name.startswith(prefix)),
                  "шаг ряда" if ru else "series step")
    if frequency and frequency[2] in {"ms", "us", "ns"}:
        period = f"{count} {frequency[2]}"
    lines = [
        (f"Рассчитан прогноз «{facts['metric']}» на {facts['horizon']} периодов данных (один период: {period})." if ru else
         f"Calculated a forecast of “{facts['metric']}” for {facts['horizon']} data periods (one period: {period})."),
        (f"Проверка на прошлых периодах: {facts['n_origins']} прогнозов; средний размер ошибки {num(facts['mae'])}{unit}. Лучший проверенный простой метод: ошибка {num(facts['best_simple_mae'])}{unit}." if ru else
         f"Check on past periods: {facts['n_origins']} forecasts; average error size {num(facts['mae'])}{unit}. Best tested simple method: error {num(facts['best_simple_mae'])}{unit}."),
    ]
    comparisons = {
        "better": ("Ошибка меньше, чем у проверенных простых методов.", "The error is lower than for the tested simple methods."),
        "worse": ("Результат хуже простого метода. Преимущество модели не подтверждено.", "The result is worse than a simple method. A model advantage is not demonstrated."),
        "equal": ("Преимущества перед простым методом нет.", "There is no advantage over the simple method."),
        "unknown": ("Данных для сравнения качества недостаточно.", "There is insufficient evidence to compare quality."),
    }
    lines.append(comparisons[facts["comparison"]][0 if ru else 1])
    if facts["trust"] in {"low", "unknown"}:
        lines.append("Надёжность низкая или не подтверждена; применять результат автоматически рискованно." if ru else
                     "Reliability is low or unverified; automatic use is risky.")
    elif facts["trust"] == "medium":
        lines.append("Надёжность ограничена; перед решением проверьте оговорки ниже." if ru else
                     "Reliability is limited; review the caveats below before deciding.")
    if facts["short_history"]:
        lines.append("История короткая: проверка не охватывает достаточно разных ситуаций." if ru else
                     "The history is short: the check covers too few different situations.")
    if facts["many_zeros"]:
        lines.append("Много нулевых продаж: отсутствие продаж может означать отсутствие товара, а не спроса." if ru else
                     "Many sales values are zero: this may reflect unavailable stock rather than absent demand.")
    if facts["gaps"] or facts["duplicates"]:
        lines.append((f"Подготовка данных: заполнено пропущенных периодов {facts['gaps']}; объединено повторов дат {facts['duplicates']}. Проверьте эти преобразования." if ru else
                      f"Data preparation: filled missing periods {facts['gaps']}; combined duplicate dates {facts['duplicates']}. Review these changes."))
    if facts["coverage"] is not None:
        lines.append((f"Показанный диапазон 80% содержал фактическое значение в {num(facts['coverage'] * 100)}% проверенных случаев; это не гарантия для будущего." if ru else
                      f"The displayed 80% range contained the actual value in {num(facts['coverage'] * 100)}% of checked cases; this is no guarantee for the future."))
    lines.append("Не учтены неизвестные акции и будущие изменения. Это оценка одной метрики, а не гарантированный спрос или план закупок." if ru else
                 "Unknown promotions and future changes are not included. This estimates one metric; it is not guaranteed demand or a purchasing plan.")
    lines.append("Следующее действие: проверьте ошибки и даты в отчёте, затем сопоставьте оценку с вашим решением" + (f" «{facts['decision_goal']}»." if facts['decision_goal'] else ".") if ru else
                 "Next: review the errors and dates in the report, then compare the estimate with your decision" + (f" “{facts['decision_goal']}”." if facts['decision_goal'] else "."))
    return "\n\n".join(lines), facts
