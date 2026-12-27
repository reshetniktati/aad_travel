"""Єдина контрольована межа виконання local/MCP tools."""
import json
import asyncio
from typing import Any
from langchain_core.tools import StructuredTool
from tools_legacy import (TOOLS, DestinationInput, HotelSearchInput, FlightSearchInput,
    TotalPriceInput, BookHotelInput)
from knowledge import SearchKnowledgeInput
from guardrails import (GuardrailError, tool_guardrail, input_guardrail,
    rate_limit_guardrail, sanitize)
from approval import sign
from trajectory_logger import log_node

SCHEMAS = dict(zip(
    ["get_destination_info", "search_hotels", "search_flights", "calculate_total_budget", "search_knowledge", "book_hotel"],
    [DestinationInput, HotelSearchInput, FlightSearchInput, TotalPriceInput, SearchKnowledgeInput, BookHotelInput]))
LOCAL = {t.name:t for t in TOOLS}
MCP_READ = {"get_destination_info", "search_hotels", "search_flights", "calculate_total_budget"}

def parse_mcp_result(result: Any) -> dict:
    # Adapter повертає content blocks; дані походять з MCP-виклику, не з LLM.
    if isinstance(result, dict):
        return result
    if isinstance(result, list):
        for block in result:
            if isinstance(block,dict) and block.get("type") == "text":
                parsed = json.loads(block["text"])
                if isinstance(parsed,dict):
                    return parsed
    raise ValueError("unexpected_mcp_result")

def _booking_proposal(city: str, hotel_name: str, nights: int):
    """Запропонувати навчальне бронювання готелю; фактичний виклик лише після HITL."""
    raise RuntimeError("Route through approval gate")

BOOKING_PROPOSAL = StructuredTool.from_function(_booking_proposal, name="book_hotel",
                                                  args_schema=BookHotelInput)

class Executor:
    def __init__(self, mcp_tools, secret, limiter, session, tool_timeout=30):
        self.mcp = mcp_tools
        self.secret = secret
        self.limiter = limiter
        self.session = session
        self.tool_timeout = tool_timeout

    def tools_for(self, agent):
        from guardrails import ALLOWLIST
        return [BOOKING_PROPOSAL if name == "book_hotel" else
                self.mcp[name] if name in MCP_READ and agent in {"booking","budget"} else LOCAL[name]
                for name in sorted(ALLOWLIST[agent])]

    def validate(self, agent, name, args):
        tool_guardrail(agent,name)
        validated = SCHEMAS[name].model_validate(args).model_dump()
        # Вкладені значення також недовірені; заблокувати очевидну injection/PII.
        for key, value in validated.items():
            if isinstance(value,str):
                validated[key] = input_guardrail(value)
        return validated

    async def call(self, agent, name, args, *, approved=False):
        # Окремий trace фактичного виклику: токен ніколи не записується.
        @log_node("tool_dispatch", agent)
        async def dispatch(state):
            transport = "mcp" if (name == "book_hotel" or (agent in {"booking","budget"} and name in MCP_READ)) else "local"
            try:
                validated = self.validate(agent, name, args)
                if name == "book_hotel" and not approved:
                    raise GuardrailError("human_approval_required")
                rate_limit_guardrail(self.limiter, self.session, "tool")
                if transport == "mcp":
                    payload = dict(validated)
                    if name == "book_hotel":
                        payload["approval_token"] = sign(self.secret, validated)
                    raw = await asyncio.wait_for(self.mcp[name].ainvoke(payload), self.tool_timeout)
                    data = parse_mcp_result(raw)
                else:
                    data = await asyncio.wait_for(LOCAL[name].ainvoke(validated), self.tool_timeout)
                return {"name":name,"transport":transport,"status":"ok","data":sanitize(data)}
            except GuardrailError as exc:
                return {"name":name,"transport":transport,"status":"blocked","error":str(exc)}
            except asyncio.TimeoutError:
                return {"name":name,"transport":transport,"status":"blocked","error":"timeout"}
            except Exception as exc:
                return {"name":name,"transport":transport,"status":"error","error":type(exc).__name__}
        return await dispatch({"name":name,"args":sanitize(args)})
