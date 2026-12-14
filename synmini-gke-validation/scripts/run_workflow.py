import argparse
import json
import requests

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--router", required=True)
    p.add_argument("--sales-db", required=True)
    p.add_argument("--customer-db", required=True)
    p.add_argument("--documents-db", required=True)
    p.add_argument("--sales-agent", required=True)
    p.add_argument("--customer-agent", required=True)
    p.add_argument("--documents-agent", required=True)
    p.add_argument("--text", required=True)
    a = p.parse_args()

    route = requests.post(a.router.rstrip("/") + "/route",
                          json={"text": a.text}, timeout=180)
    route.raise_for_status()
    route_data = route.json()
    decision = route_data["routing_decision"]

    db_map = {
        "sales_db": a.sales_db,
        "customer_db": a.customer_db,
        "documents_db": a.documents_db,
    }
    agent_map = {
        "sales_agent": a.sales_agent,
        "customer_agent": a.customer_agent,
        "documents_agent": a.documents_agent,
    }
    db_name = decision["target_db"]
    agent_name = decision["agent_name"]
    if db_name not in db_map or agent_name not in agent_map:
        raise RuntimeError(f"Unknown route target: db={db_name}, agent={agent_name}")

    db_response = requests.get(db_map[db_name].rstrip("/") + "/query",
                               params={"q": a.text}, timeout=30)
    db_response.raise_for_status()
    db_data = db_response.json()

    agent_response = requests.post(
        agent_map[agent_name].rstrip("/") + "/execute",
        json={"text": a.text, "database_result": db_data},
        timeout=30
    )
    agent_response.raise_for_status()

    print(json.dumps({
        "routing_decision": decision,
        "context_features": route_data.get("context_features"),
        "database_result": db_data,
        "agent_result": agent_response.json()
    }, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
