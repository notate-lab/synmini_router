from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel
import uuid
from router_engine import YamlKVCacheRouter

app = FastAPI(title="SynMini-CLM v6 Router")
router = YamlKVCacheRouter("model_bundle.json", "routing_config.yaml", "clm_kv_router.db")

class RouteReq(BaseModel):
    doc_id: str | None = None
    text: str

@app.get("/")
def serve_ui():
    return FileResponse("index.html")

@app.post("/route")
def route_text(req: RouteReq):
    did = req.doc_id or f"req_{uuid.uuid4().hex[:8]}"
    return router.route(did, req.text)

@app.post("/reload")
def reload_config():
    router.reload_yaml()
    return {"status": "reloaded", "targets_count": len(router.targets)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
