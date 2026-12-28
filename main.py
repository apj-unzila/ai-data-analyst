import logging
import os
import re
import sqlite3
import time

import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from openai import OpenAI
from pydantic import BaseModel, Field

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("analyst")

app = FastAPI(title="AI Data Analyst")
data = {}  # the last uploaded table (one user at a time, fine for a demo)


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=500)


def ask_llm(prompt):
    client = OpenAI(api_key=os.getenv("LLM_API_KEY"),
                    base_url=os.getenv("LLM_BASE_URL") or None, timeout=30)
    reply = client.chat.completions.create(
        model=os.getenv("LLM_MODEL"), messages=[{"role": "user", "content": prompt}])
    return reply.choices[0].message.content


def read_only(action, *_):
    allowed = (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION)
    return sqlite3.SQLITE_OK if action in allowed else sqlite3.SQLITE_DENY


@app.get("/")
def page():
    return FileResponse("index.html")


@app.post("/upload")
def upload(file: UploadFile):
    try:
        table = pd.read_csv(file.file)
    except Exception:
        raise HTTPException(400, "That file could not be read as a CSV")
    table.columns = [re.sub(r"\W+", "_", c.strip().lower()) for c in table.columns]
    for column in table.columns:
        if "date" in column:
            dates = pd.to_datetime(table[column], errors="coerce")
            if dates.notna().all():
                table[column] = dates.dt.strftime("%Y-%m-%d")
    data["table"] = table
    log.info("uploaded %s rows", len(table))
    return {"rows": len(table), "columns": list(table.columns)}


@app.post("/ask")
def ask(q: Question):
    if "table" not in data:
        raise HTTPException(400, "Upload a CSV first")
    table = data["table"]
    start = time.time()
    prompt = (f"SQLite table 'data' has columns {list(table.columns)}. "
              f"Sample rows: {table.head(3).to_dict('records')}. "
              f"Write one SELECT query answering: {q.question}\nInclude the counts or values that support the answer. Reply with SQL only.")
    try:
        sql = re.sub(r"```(sql)?", "", ask_llm(prompt)).strip()
    except Exception as error:
        log.error("LLM call failed: %s", error)
        raise HTTPException(502, "The AI call failed. Check the terminal.")
    db = sqlite3.connect(":memory:")
    try:
        table.to_sql("data", db, index=False)
        db.set_authorizer(read_only)
        cursor = db.execute(sql)
        columns = [d[0] for d in cursor.description]
        rows = cursor.fetchmany(50)
    except Exception as error:
        log.error("bad SQL %r: %s", sql, error)
        raise HTTPException(422, "The AI wrote a query that did not run. Try rewording.")
    finally:
        db.close()
    log.info("answered in %.2fs: %s", time.time() - start, sql)
    return {"sql": sql, "columns": columns, "rows": rows}
