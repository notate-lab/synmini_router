import os
from collections import defaultdict
from typing import Any
from fastapi import FastAPI
from pydantic import BaseModel

AGENT_NAME = os.getenv("AGENT_NAME", "sales_agent")
app = FastAPI(title=f"SynMini Mock Agent: {AGENT_NAME}")

class ExecuteRequest(BaseModel):
    text: str
    database_result: dict[str, Any]

@app.get("/health")
def health():
    return {"status": "ok", "agent": AGENT_NAME}

@app.post("/execute")
def execute(req: ExecuteRequest):
    records = req.database_result.get("records", [])
    if AGENT_NAME == "sales_agent":
        total = sum(float(x.get("sales", 0)) for x in records)
        units = sum(int(x.get("units", 0)) for x in records)
        by_period = defaultdict(float)
        for row in records:
            if row.get("period"):
                by_period[row["period"]] += float(row.get("sales", 0))
        result = {
            "agent": AGENT_NAME,
            "task": "sales_aggregation",
            "record_count": len(records),
            "total_sales": total,
            "total_units": units,
            "sales_by_period": dict(by_period),
            "observation": "これは固定ロジックによる集計であり、LLMによる推論ではありません。"
        }
    elif AGENT_NAME == "customer_agent":
        result = {
            "agent": AGENT_NAME,
            "task": "customer_profile_lookup",
            "record_count": len(records),
            "customers": records,
            "observation": "顧客レコードを整形して返す擬似Agentです。"
        }
    else:
        result = {
            "agent": AGENT_NAME,
            "task": "document_retrieval",
            "record_count": len(records),
            "documents": records,
            "observation": "文書メタデータと本文を返す擬似Agentです。"
        }
    return {"status": "completed", "input_text": req.text, "result": result}
