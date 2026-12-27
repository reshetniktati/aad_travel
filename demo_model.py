"""Відтворювані сценарії тестування БЕЗ API: scripted LLM double.
Не є справжнім LLM, не підтримує довільні запити. Інструменти та граф реальні."""
import json
from uuid import uuid4
from langchain_core.messages import AIMessage, ToolMessage
from schemas import AgentResponse, Plan, ReplanDecision

HOTEL = "Знайди готелі в Парижі до 100 USD за ніч."
FLIGHT = "Знайди рейси зі Стамбула до Парижа до 200 USD."
BUDGET = "Розрахуй бюджет: 4 ночі по 80 USD, 5 днів по 80 USD, переліт 290 USD."
RESEARCH = "Що відомо про громадський транспорт у Парижі?"
PLAN = "Сплануй подорож зі Стамбула до Парижа на 5 днів і 4 ночі, переліт в обидва боки."
BOOK = "Забронюй Rome Inn у Римі на 3 ночі."
SCENARIOS = {
    HOTEL:("booking",[("search_hotels",{"city":"paris","max_price_usd":100})]),
    FLIGHT:("booking",[("search_flights",{"origin":"istanbul","destination":"paris","max_price_usd":200})]),
    BUDGET:("budget",[("calculate_total_budget",{"nights":4,"days":5,"hotel_price_usd":80,"flight_price_usd":290,"daily_expenses_usd":80})]),
    RESEARCH:("researcher",[("search_knowledge",{"query":"Громадський транспорт у Парижі метро автобуси RER"})]),
    PLAN:("planner",[
        ("search_flights",{"origin":"istanbul","destination":"paris","max_price_usd":200}),
        ("search_flights",{"origin":"paris","destination":"istanbul","max_price_usd":200}),
        ("search_hotels",{"city":"paris","max_price_usd":100}),
        ("get_destination_info",{"city":"paris"}),
        ("calculate_total_budget",{"nights":4,"days":5,"hotel_price_usd":80,"flight_price_usd":290,"daily_expenses_usd":80})]),
    BOOK:("booking",[("book_hotel",{"city":"rome","hotel_name":"Rome Inn","nights":3})]),
}

class DemoModel:
    """Імітує лише інтерфейси bind_tools/with_structured_output/ainvoke."""
    def __init__(self,query="",route=None,calls=None):
        self.query=query
        self.route,self.calls=SCENARIOS.get(query,("researcher",[]))
        if route is not None: self.route=route
        if calls is not None: self.calls=calls
        self.index=0

    def bind_tools(self,tools,**kwargs):
        parent=self
        class Bound:
            async def ainvoke(self,messages):
                if parent.index >= len(parent.calls):
                    return AIMessage(content="Отримано результати.")
                name,args=parent.calls[parent.index]
                parent.index+=1
                return AIMessage(content="",tool_calls=[{"name":name,"args":args,"id":str(uuid4()),"type":"tool_call"}])
        return Bound()

    def with_structured_output(self,schema,**kwargs):
        parent=self
        class Structured:
            async def ainvoke(self,messages):
                if schema.__name__=="RouteDecision":
                    if parent.query not in SCENARIOS and not parent.calls:
                        raise ValueError("Offline режим підтримує лише demo_model.SCENARIOS")
                    return schema(action=parent.route,reasoning="Детермінований тестовий маршрут")
                if schema is Plan:
                    return Plan(goal=parent.query,steps=[f"{name}: {args}" for name,args in parent.calls])
                if schema is ReplanDecision:
                    return ReplanDecision(action="finish" if parent.index>=len(parent.calls) else "continue",reasoning="Scripted demo")
                if schema is AgentResponse:
                    results=[json.loads(m.content) for m in messages if isinstance(m,ToolMessage)]
                    sources=[r.get("data",{}).get("source") for r in results if r["status"]=="ok"]
                    return AgentResponse(answer="Навчальні дані: "+json.dumps(results,ensure_ascii=False),confidence=0.0,sources=[s for s in sources if s])
                raise ValueError("unknown schema")
        return Structured()

    async def ainvoke(self,messages):
        return AIMessage(content="Навчальні результати планування: "+messages[-1].content)
