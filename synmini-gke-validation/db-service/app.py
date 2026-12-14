import json
import os
import sqlite3
from pathlib import Path
from fastapi import FastAPI, Query

DB_NAME = os.getenv("DB_NAME", "sales_db")
DATA_DIR = Path("/data")
DB_PATH = DATA_DIR / f"{DB_NAME}.sqlite3"

SEEDS = {
    "sales_db": [
        {"id": "S001", "customer_id": "C001", "customer": "顧客A", "period": "2025-Q1", "sales": 120000, "units": 12, "description": "業務機器"},
        {"id": "S002", "customer_id": "C001", "customer": "顧客A", "period": "2025-Q2", "sales": 150000, "units": 15, "description": "業務機器"},
        {"id": "S003", "customer_id": "C001", "customer": "顧客A", "period": "2025-Q3", "sales": 135000, "units": 13, "description": "業務機器"},
        {"id": "S004", "customer_id": "C001", "customer": "顧客A", "period": "2025-Q4", "sales": 180000, "units": 18, "description": "業務機器"},
        {"id": "S005", "customer_id": "C002", "customer": "顧客B", "period": "2025-Q4", "sales": 95000, "units": 9, "description": "周辺機器"}
    ],
    "customer_db": [
        {"id": "C001", "name": "顧客A", "segment": "法人", "region": "東京", "status": "active"},
        {"id": "C002", "name": "顧客B", "segment": "法人", "region": "大阪", "status": "active"},
        {"id": "C003", "name": "顧客C", "segment": "個人", "region": "愛知", "status": "inactive"}
    ],
    "documents_db": [
        {"id": "D001", "title": "販売管理規程", "category": "規程", "text": "売上計上は出荷・検収条件に従い記録する。"},
        {"id": "D002", "title": "2025年度営業報告", "category": "報告書", "text": "法人向け業務機器の需要が第4四半期に増加した。"},
        {"id": "D003", "title": "顧客対応マニュアル", "category": "マニュアル", "text": "顧客情報の照会は業務上必要な範囲で行う。"}
    ]
}

app = FastAPI(title=f"SynMini Demo DB: {DB_NAME}")

def connect():
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    return con

@app.on_event("startup")
def initialize():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with connect() as con:
        con.execute("CREATE TABLE IF NOT EXISTS records (id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
        count = con.execute("SELECT COUNT(*) FROM records").fetchone()[0]
        if count == 0:
            for row in SEEDS.get(DB_NAME, []):
                con.execute("INSERT OR REPLACE INTO records(id,payload) VALUES(?,?)",
                            (row["id"], json.dumps(row, ensure_ascii=False)))

@app.get("/health")
def health():
    return {"status": "ok", "database": DB_NAME}

@app.get("/query")
def query(q: str = Query(default=""), limit: int = Query(default=20, ge=1, le=100)):
    terms = [x.lower() for x in q.split() if x]
    with connect() as con:
        rows = con.execute("SELECT payload FROM records LIMIT ?", (limit,)).fetchall()
    items = [json.loads(r["payload"]) for r in rows]
    if terms:
        filtered = []
        for item in items:
            haystack = json.dumps(item, ensure_ascii=False).lower()
            if any(term in haystack for term in terms):
                filtered.append(item)
        if filtered:
            items = filtered
    return {"database": DB_NAME, "query": q, "count": len(items), "records": items}
