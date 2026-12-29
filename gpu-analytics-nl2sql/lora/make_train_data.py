"""
Training pairs for a LoRA fine-tune: question -> SQL for this warehouse.

Why fine-tune at all: the real-model evaluation (eval/) showed most failures are wrong
*meaning*, not broken SQL - "lapsed" taken as an old signup date instead of the `lapsed`
segment, a percentage where a share was asked, a list of users where a count was asked.
Those are this warehouse's conventions. A company would fine-tune on its own logged
question/SQL pairs; here they are generated from templates and every one is checked by
running it.

Rules that keep the evaluation honest:
  * No evaluation question and no evaluation gold SQL appears here (checked below).
  * Concepts do overlap on purpose (segments, shares, day windows), as they would with real
    query logs. The evaluation measures whether the model applies them to new wording.
  * The prompt for each pair is built exactly as the pipeline builds it at inference
    (BUILDER_PROMPT + retrieved schema, admin role, 2 tables). Pairs whose SQL needs a table
    the retriever did not return are dropped, so training never teaches the model to use
    tables it was not shown.

Run:  python lora/make_train_data.py --out lora/data/train.jsonl
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nl2sql.pipeline import BUILDER_PROMPT, Pipeline  # noqa: E402
from nl2sql.llm import ScriptedLLM  # noqa: E402
from nl2sql.rbac import ADMIN  # noqa: E402
from nl2sql.warehouse import execute, with_data  # noqa: E402

REGIONS = ["northeast", "southeast", "midwest", "southwest", "west"]
DEVICES = {"ctv": "connected TV", "mobile": "mobile", "desktop": "desktop", "tablet": "tablet"}
CATS = ["sports", "news", "auto", "travel", "finance", "entertainment", "food"]
SEGS = {"high_value": "high-value", "engaged_viewer": "engaged viewer", "lapsed": "lapsed", "casual": "casual"}
EVENTS = {"click": "clicks", "video_view": "video views", "impression": "impressions", "conversion": "conversions"}
DAYS = [7, 14, 30, 60]


def templates(rng: random.Random):
    """Yield (question, sql). Each template is sampled with several parameter values."""
    for seg, name in SEGS.items():
        yield (f"How many {name} users are there?",
               f"SELECT COUNT(*) FROM segments WHERE segment = '{seg}'")
        yield (f"Count the {name} audience",
               f"SELECT COUNT(*) FROM segments WHERE segment = '{seg}'")
        yield (f"List the user IDs in the {name} segment with 90-day spend above 500",
               f"SELECT user_id FROM segments WHERE segment = '{seg}' AND spend_90d > 500")
        yield (f"Median 30-day video views for {name} users",
               f"SELECT MEDIAN(views_30d) FROM segments WHERE segment = '{seg}'")
        yield (f"Total 90-day spend from {name} users",
               f"SELECT SUM(spend_90d) FROM segments WHERE segment = '{seg}'")
        for reg in REGIONS:
            sql_r = (f"SELECT COUNT(*) FROM segments s JOIN users u USING (user_id) "
                     f"WHERE s.segment = '{seg}' AND u.region = '{reg}'")
            yield (rng.choice([f"How many {name} users live in the {reg}?",
                               f"Count of {name} users in the {reg} region",
                               f"{name.capitalize()} user count for the {reg}"]), sql_r)
        for dev, dname in DEVICES.items():
            yield (f"Number of {name} users whose main device is {dname}",
                   f"SELECT COUNT(*) FROM segments s JOIN users u USING (user_id) "
                   f"WHERE s.segment = '{seg}' AND u.device = '{dev}'")
        yield (f"{name.capitalize()} users by region",
               f"SELECT u.region, COUNT(*) FROM segments s JOIN users u USING (user_id) "
               f"WHERE s.segment = '{seg}' GROUP BY u.region")
        yield (f"Average 90-day spend of {name} users by region",
               f"SELECT u.region, AVG(s.spend_90d) FROM segments s JOIN users u USING (user_id) "
               f"WHERE s.segment = '{seg}' GROUP BY u.region")
        yield (f"Which users are {name}? List their IDs",
               f"SELECT user_id FROM segments WHERE segment = '{seg}'")
        yield (f"Average 30-day views for the {name} segment",
               f"SELECT AVG(views_30d) FROM segments WHERE segment = '{seg}'")
        yield (f"{name.capitalize()} users per device",
               f"SELECT u.device, COUNT(*) FROM segments s JOIN users u USING (user_id) "
               f"WHERE s.segment = '{seg}' GROUP BY u.device")

    for ev, ename in EVENTS.items():
        for d in DAYS:
            yield (f"How many {ename} happened in the past {d} days?",
                   f"SELECT COUNT(*) FROM events WHERE event_type = '{ev}' AND days_ago < {d}")
            yield (f"Daily {ename} for the last {d} days",
                   f"SELECT days_ago, COUNT(*) FROM events WHERE event_type = '{ev}' AND days_ago < {d} "
                   f"GROUP BY days_ago")
        yield (f"What proportion of events are {ename}?",
               f"SELECT AVG(CASE WHEN event_type = '{ev}' THEN 1.0 ELSE 0 END) FROM events")
        yield (f"{ename.capitalize()} as a share of all events in the last 30 days",
               f"SELECT AVG(CASE WHEN event_type = '{ev}' THEN 1.0 ELSE 0 END) FROM events WHERE days_ago < 30")
        yield (f"{ename.capitalize()} per content category",
               f"SELECT category, COUNT(*) FROM events WHERE event_type = '{ev}' GROUP BY category")
        yield (f"{ename.capitalize()} per device",
               f"SELECT u.device, COUNT(*) FROM events e JOIN users u USING (user_id) "
               f"WHERE e.event_type = '{ev}' GROUP BY u.device")
        yield (f"What fraction of all events are {ename}?",
               f"SELECT AVG(CASE WHEN event_type = '{ev}' THEN 1.0 ELSE 0 END) FROM events")
        yield (f"Share of {ename} in each content category",
               f"SELECT category, AVG(CASE WHEN event_type = '{ev}' THEN 1.0 ELSE 0 END) FROM events "
               f"GROUP BY category")
        yield (f"Which content category has the fewest {ename}?",
               f"SELECT category FROM events WHERE event_type = '{ev}' GROUP BY category "
               f"ORDER BY COUNT(*) ASC LIMIT 1")
        yield (f"{ename.capitalize()} by region",
               f"SELECT u.region, COUNT(*) FROM events e JOIN users u USING (user_id) "
               f"WHERE e.event_type = '{ev}' GROUP BY u.region")

    for cat in CATS:
        yield (f"Click-through rate for {cat} content",
               "SELECT SUM(CASE WHEN event_type = 'click' THEN 1 ELSE 0 END) * 1.0 / "
               "NULLIF(SUM(CASE WHEN event_type = 'impression' THEN 1 ELSE 0 END), 0) "
               f"FROM events WHERE category = '{cat}'")
        yield (f"Conversion spend on {cat} content in the last 14 days",
               f"SELECT SUM(spend_usd) FROM events WHERE event_type = 'conversion' AND category = '{cat}' "
               "AND days_ago <= 14")
        yield (f"How many distinct users converted on {cat} content?",
               f"SELECT COUNT(DISTINCT user_id) FROM events WHERE event_type = 'conversion' "
               f"AND category = '{cat}'")
    yield ("Click-through rate per content category",
           "SELECT category, SUM(CASE WHEN event_type = 'click' THEN 1 ELSE 0 END) * 1.0 / "
           "NULLIF(SUM(CASE WHEN event_type = 'impression' THEN 1 ELSE 0 END), 0) FROM events GROUP BY category")
    yield ("Click-through rate by region",
           "SELECT u.region, SUM(CASE WHEN e.event_type = 'click' THEN 1 ELSE 0 END) * 1.0 / "
           "NULLIF(SUM(CASE WHEN e.event_type = 'impression' THEN 1 ELSE 0 END), 0) "
           "FROM events e JOIN users u USING (user_id) GROUP BY u.region")

    for reg in REGIONS:
        for d in DAYS:
            yield (f"Conversion revenue from the {reg} in the past {d} days",
                   "SELECT SUM(e.spend_usd) FROM events e JOIN users u USING (user_id) "
                   f"WHERE e.event_type = 'conversion' AND u.region = '{reg}' AND e.days_ago <= {d}")
        yield (f"How many users in the {reg} signed up in the last 60 days?",
               f"SELECT COUNT(*) FROM users WHERE region = '{reg}' AND signup_days_ago <= 60")
    for n in (3, 10):
        yield (f"Top {n} users by conversion spend",
               "SELECT user_id, SUM(spend_usd) AS s FROM events WHERE event_type = 'conversion' "
               f"GROUP BY user_id ORDER BY s DESC LIMIT {n}")
        yield (f"The {n} users with the most video views in the past 30 days",
               "SELECT user_id, COUNT(*) AS v FROM events WHERE event_type = 'video_view' AND days_ago < 30 "
               f"GROUP BY user_id ORDER BY v DESC LIMIT {n}")
    for d in (14, 60):
        yield (f"How many users who joined in the last {d} days have made a purchase?",
               "SELECT COUNT(DISTINCT u.user_id) FROM users u JOIN events e USING (user_id) "
               f"WHERE u.signup_days_ago <= {d} AND e.event_type = 'conversion'")
    yield ("Users by device", "SELECT device, COUNT(*) FROM users GROUP BY device")
    yield ("Average days since signup per region",
           "SELECT region, AVG(signup_days_ago) FROM users GROUP BY region")
    yield ("Segment sizes in the west",
           "SELECT s.segment, COUNT(*) FROM segments s JOIN users u USING (user_id) "
           "WHERE u.region = 'west' GROUP BY s.segment")
    yield ("How many engaged viewers had more than 20 video views in the last 30 days?",
           "SELECT COUNT(*) FROM segments WHERE segment = 'engaged_viewer' AND views_30d > 20")


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower().rstrip(";?"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "lora" / "data" / "train.jsonl"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    evalset = json.loads((ROOT / "eval" / "questions.json").read_text())
    eval_q = {norm(q["question"]) for q in evalset}
    eval_sql = {norm(q["gold"]) for q in evalset}
    data = with_data(ROOT / "data" / "generated")
    pipe = Pipeline.for_role(ScriptedLLM([]), ADMIN)

    kept, dropped = [], {"in_eval": 0, "no_rows": 0, "table_not_retrieved": 0}
    seen = set()
    for question, sql in templates(random.Random(args.seed)):
        if norm(question) in seen:
            continue
        seen.add(norm(question))
        if norm(question) in eval_q or norm(sql) in eval_sql:
            dropped["in_eval"] += 1
            continue
        _, rows = execute(data, sql)
        if not rows or all(v is None for r in rows for v in r):
            dropped["no_rows"] += 1
            continue
        schema = pipe.schema_for(question)
        needed = {t for t in ("users", "events", "segments") if re.search(rf"\b{t}\b", sql)}
        if not all(f"TABLE {t}(" in schema for t in needed):
            dropped["table_not_retrieved"] += 1
            continue
        prompt = BUILDER_PROMPT.format(schema=schema, question=question, feedback="")
        kept.append({"question": question, "sql": sql, "prompt": prompt,
                     "completion": f"```sql\n{sql}\n```"})

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(k) + "\n" for k in kept))
    print(json.dumps({"kept": len(kept), "dropped": dropped, "out": str(out)}))


if __name__ == "__main__":
    main()
