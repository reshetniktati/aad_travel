"""
Моніторинг виконання мультиагентної системи.

Збирає локальні метрики та забезпечує опціональну
інтеграцію з LangSmith.

До LangSmith передаються лише метадані виконання
без конфіденційних даних, текстів запитів та API-ключів.
"""
from collections import defaultdict
from datetime import datetime, timezone, timedelta
from pathlib import Path
from uuid import uuid4
import argparse
import json
import os
from dotenv import load_dotenv

def summarize(path="trajectory.json"):
    steps=json.loads(Path(path).read_text(encoding="utf-8"))
    agents=defaultdict(lambda:{"nodes":0,"tool_calls":0,"tool_duration_ms":0.0,"blocked":0,"errors":0})
    for step in steps:
        row=agents[step["agent_name"]]; row["nodes"]+=1
        if step["node_name"]=="tool_dispatch":
            row["tool_calls"]+=1; row["tool_duration_ms"]+=step["duration_ms"]
            status=step["output"].get("status")
            row["blocked"]+=status=="blocked"; row["errors"]+=status=="error"
    return {"nodes_total":len(steps),"sessions":len({s["thread_id"] for s in steps}),
            "per_agent":dict(agents),"note":"Node durations overlap for nested graphs; tool duration is not end-to-end latency."}

def publish_summary(summary, thread_id=None, path="trajectory.json"):
    """Явно публікує один реальний запис виконання як metadata-only trace.
    Не передає тексти запитів, відповіді, tool arguments або PII."""
    load_dotenv()
    if not os.getenv("LANGSMITH_API_KEY"):
        raise RuntimeError("LANGSMITH_API_KEY відсутній")
    from langsmith import Client
    from langsmith.run_trees import RunTree
    project=os.getenv("LANGSMITH_PROJECT","travel-mas-hw3")
    client=Client(auto_batch_tracing=False)
    steps=json.loads(Path(path).read_text(encoding="utf-8"))
    chosen=thread_id or steps[-1]["thread_id"]
    selected=[step for step in steps if step["thread_id"]==chosen]
    if not selected:
        raise ValueError("thread_id not found in trajectory")
    starts=[datetime.fromisoformat(step["timestamp"]) for step in selected]
    ends=[t+timedelta(milliseconds=step["duration_ms"]) for t,step in zip(starts,selected)]
    root=RunTree(name="travel_mas_observability",run_type="chain",session_name=project,
                 ls_client=client,inputs={"mode":"sanitized_metadata","nodes":len(selected)},
                 start_time=min(starts))
    root.post()
    for step,started,ended in zip(selected,starts,ends):
        child=root.create_child(name=f"{step['agent_name']}/{step['node_name']}",
                                run_type="tool" if step["node_name"]=="tool_dispatch" else "chain",
                                inputs={"agent":step["agent_name"],"node":step["node_name"]},
                                start_time=started)
        status=step["output"].get("status","ok")
        child.end(outputs={"status":status,"duration_ms":step["duration_ms"],
                           "tool_names":[call["name"] for call in step["tool_calls"] if "name" in call]},
                  end_time=ended)
        child.post()
    root.end(outputs={"node_count":len(selected),"global_summary":summary},end_time=max(ends))
    root.patch()
    return root.get_url()

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--publish",action="store_true"); p.add_argument("--thread-id")
    args=p.parse_args()
    result=summarize()
    if args.publish: result["langsmith_trace_url"]=publish_summary(result,args.thread_id)
    else: result["langsmith_trace_url"]=None
    Path("observability_summary.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False,indent=2))
