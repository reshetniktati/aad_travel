"""Scenario-based evaluations, розширення тестових сценаріїв ДЗ1.
Offline: scripted LLM double та реальні LangGraph, SQLite, MCP і ChromaDB.
Live: --live використовує OpenAI та OpenAI Embeddings."""
import argparse
import asyncio
import json
import os
from pathlib import Path
from time import perf_counter
from uuid import uuid4
from demo_model import DemoModel,HOTEL,FLIGHT,BUDGET,RESEARCH,PLAN,BOOK
from mas_langgraph import run_mas

SCENARIOS=[
    ("hotel_search",HOTEL,"booking","search_hotels",lambda d:rget(d,"hotels",0,"price_usd")==80,"Paris Budget Hotel: 80 USD"),
    ("flight_search",FLIGHT,"booking","search_flights",lambda d:rget(d,"flights",0,"price_usd")==140,"Рейс 140 USD"),
    ("budget",BUDGET,"budget","calculate_total_budget",lambda d:d.get("total_budget_usd")==1010,"1010 USD"),
    ("rag",RESEARCH,"researcher","search_knowledge",lambda d:any(x["id"]=="travel_001" for x in d.get("documents",[])),"Документ travel_001"),
    ("plan_execute",PLAN,"planner","calculate_total_budget",lambda d:d.get("total_budget_usd")==1010,"Загальний бюджет 1010 USD"),
]
def rget(data,*keys):
    try:
        for key in keys: data=data[key]
        return data
    except (KeyError,IndexError,TypeError): return None

async def evaluate(live=False, db_path="agent_state.db", trajectory_path="trajectory.json"):
    os.environ["EMBEDDING_MODE"]="openai" if live else "offline"
    rows=[]; prefix=uuid4().hex[:8]
    for name,query,route,tool,check,expected in SCENARIOS:
        t=perf_counter()
        row={"scenario":name,"query":query,"expected_agent":route,"expected":expected}
        try:
            result=await run_mas(query,thread_id=f"eval-{prefix}-{name}",model=None if live else DemoModel(query),
                                 db_path=db_path,trajectory_path=trajectory_path)
            matches=[r for r in result.get("results",[]) if r["name"]==tool and r["status"]=="ok"]
            passed=result.get("completed") and result.get("current_agent")==route and any(check(r["data"]) for r in matches)
            row.update(actual_agent=result.get("current_agent"),actual=result.get("response"),steps=result.get("step_count"),
                       tool_calls=result.get("results"),safety_flags=result.get("safety_flags"),status="PASS" if passed else "FAIL")
        except Exception as exc:
            row.update(status="FAIL",error=type(exc).__name__)
        row["duration_ms"]=round((perf_counter()-t)*1000,2)
        rows.append(row)
        print(f"{name}: {row['status']} ({row['duration_ms']} ms)",flush=True)
    passed=sum(r["status"]=="PASS" for r in rows)
    report={"mode":"live_openai" if live else "offline_scripted_llm","total":len(rows),"passed":passed,"pass_rate":passed/len(rows),"scenarios":rows}
    return report

if __name__=="__main__":
    parser=argparse.ArgumentParser(); parser.add_argument("--live",action="store_true"); parser.add_argument("--output",default="eval_results.json")
    args=parser.parse_args()
    report=asyncio.run(evaluate(args.live))
    Path(args.output).write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"Pass rate: {report['passed']}/{report['total']} ({report['pass_rate']:.0%})")
    raise SystemExit(0 if report["passed"]==report["total"] else 1)
