"""Состояние одного намерения: уточнения не являются разрешением сервера на запуск."""
import re
from uuid import NAMESPACE_URL, uuid4, uuid5

FIELDS = ("path", "date_column", "target_column", "target", "horizon", "horizon_unit", "agg",
          "value_unit", "decision_goal", "metric_name", "language")
RESTART = re.compile(r"^(?:(?:please|пожалуйста|да)[,\s]+)?(?:run again|new run|repeat calculation|повторить расч[её]т|новый расч[её]т|пересчитай)\b", re.I)
CANCEL = re.compile(r"^(?:cancel|stop|отмена|отмени|стоп)\b", re.I)


def language(text):
    return "ru" if re.search(r"[а-яё]", text, re.I) else "en"


def result_language(text, fallback):
    if re.search(r"\b(?:in english|english please|по[- ]английски|на английском)\b", text, re.I):
        return "en"
    if re.search(r"\b(?:in russian|russian please|по[- ]русски|на русском)\b", text, re.I):
        return "ru"
    return fallback


def references_result(text):
    # Короткое продолжение относится к сохранённому результату, а не к новому расчёту.
    return bool(re.search(r"результ|статус|готов|что получилось|result|status|ready|forecast|прогноз|"
                          r"\b(?:is it done|is it finished|show (?:it|that|the report) again|open (?:it|the report) again)\b|"
                          r"(?:покажи|открой|показать|открыть)\s+(?:(?:его|это|отч[её]т)\s+)?(?:ещ[её]|снова)|"
                          r"\b(?:in english|english please|по[- ]английски|на английском|in russian|russian please|по[- ]русски|на русском)\b",
                          text, re.I))


def load_state(db, owner, cid):
    # Не используем глобальную память пользователя или историю другого чата.
    if db.get_chat_owner(cid) != owner:
        return None
    for msg in reversed(db.get_messages(cid, limit=100, newest=True)):
        state = (msg.get("data") or {}).get("forecast_intent")
        if msg.get("role") == "assistant" and isinstance(state, dict):
            if state.get("owner") == owner and state.get("conversation") == cid:
                return state
    return None


def merge_intent(previous, args, text, owner, cid, request_id=None):
    if request_id and previous and previous.get("request_id") == request_id and previous.get("status") in {"submitted", "completed"}:
        return dict(previous)
    restart = bool(RESTART.search(text.strip()))
    previous = previous if previous and previous.get("status") != "cancelled" else None
    known = dict((previous or {}).get("args") or {})
    known.setdefault("agg", "sum")
    evidence = ((previous or {}).get("evidence", "") + "\n" + text)[-12000:]
    for key in FIELDS:
        if args.get(key) is not None:
            # Смысловые единицы и цель должны быть словами пользователя, а не догадкой LLM.
            if key in {"value_unit", "decision_goal"} and str(args[key]).casefold() not in evidence.casefold():
                continue
            if key == "horizon" and not re.search(rf"(?:горизонт|horizon)\s*[:=]?\s*{args[key]}\b", text, re.I):
                # Число и единицу из обычной фразы ниже извлекаем вместе.
                continue
            if key == "horizon_unit":
                continue
            if (previous and previous.get("status") in {"submitted", "completed"}
                    and key in {"path", "date_column", "target_column", "target", "agg"}
                    and str(args[key]).casefold() not in text.casefold()):
                continue
            known[key] = args[key]
    if known.get("target"):
        known["target_column"] = known.pop("target")
    horizon = re.search(r"(?<!\d)(\d+)\s*(дн\w*|ден\w*|day\w*|нед\w*|week\w*|мес\w*|month\w*|год\w*|лет|year\w*|период\w*|period\w*|steps?)\b", text, re.I)
    if horizon:
        amount, unit = horizon.groups()
        known["horizon"] = int(amount)
        unit = unit.lower()
        known["horizon_unit"] = next((v for prefixes, v in [(("дн", "ден", "day"), "day"), (("нед", "week"), "week"),
            (("мес", "month"), "month"), (("год", "лет", "year"), "year")] if unit.startswith(prefixes)), "step")
    unit = re.search(r"(?:единиц\w*|units?)\s*[:=]\s*([^;\n]+)", text, re.I)
    if not unit:
        unit = re.search(r"\b(рубли|рублях|руб\.?|RUB|USD|EUR|dollars|euros|штук[аи]?|шт\.?|pieces|units)\b", text, re.I)
    if unit:
        known["value_unit"] = unit.group(1).strip()[:80]
    goal = re.search(r"(?:цель|решение|goal|decision)\s*[:=]\s*([^\n;]+)", text, re.I)
    if goal:
        known["decision_goal"] = goal.group(1).strip()[:500]
    known["language"] = args.get("language") or (previous or {}).get("args", {}).get("language") or language(text)
    if known.get("horizon_unit"):
        known["horizon_unit"] = known["horizon_unit"].rstrip("s")
    calculation_fields = ("path", "date_column", "target_column", "horizon", "horizon_unit", "agg")
    changed = previous and any(known.get(k) != previous.get("args", {}).get(k) for k in calculation_fields)
    new_id = str(uuid5(NAMESPACE_URL, f"genesis:forecast:{owner}:{cid}:{request_id}")) if request_id else str(uuid4())
    return {"id": new_id if not previous or restart or (changed and previous.get("status") in {"submitted", "completed"}) else previous["id"],
            "request_id": request_id,
            "owner": owner, "conversation": cid, "args": known, "evidence": evidence,
            "status": previous["status"] if previous and (previous.get("job_id") or previous.get("completed_response")) and not restart and not changed else "clarifying",
            **({"job_id": previous["job_id"]} if previous and previous.get("job_id") and not restart and not changed else {}),
            **({"completed_response": previous["completed_response"]} if previous and previous.get("completed_response") and not restart and not changed else {})}


def missing_details(args):
    return [key for key in ("horizon", "value_unit", "decision_goal")
            if not args.get(key) or (key == "horizon" and not args.get("horizon_unit"))]


def clarification(args):
    ru = args.get("language") == "ru"
    questions = {
        "horizon": ("На сколько ближайших дней, недель или месяцев нужен прогноз?", "How many upcoming days, weeks or months should be forecast?"),
        "value_unit": ("В каких единицах значение: рубли, штуки или другое?", "What unit is the value in: currency, pieces or something else?"),
        "decision_goal": ("Какое решение хотите принять? Например: «цель: проверить план выручки».", "What decision will you make? For example: “goal: review the revenue target”."),
    }
    return "\n".join(questions[key][0 if ru else 1] for key in missing_details(args))
