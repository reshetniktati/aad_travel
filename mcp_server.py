"""MCP stdio server: п'ять tools, два resources і один prompt. Усі дані навчальні."""
import json
import os
from mcp.server.fastmcp import FastMCP
import tools_legacy as legacy
from approval import verify
from knowledge import load_documents

mcp = FastMCP("travel-assistant")

@mcp.tool()
def get_destination_info(city: str) -> dict:
    """Повертає країну, валюту та щоденні витрати в USD для відомого міста.
    Використовуй для планування бюджету; приклад: city='Paris'. Дані mock."""
    return legacy.get_destination_info.invoke({"city":city})

@mcp.tool()
def search_hotels(city: str, max_price_usd: float | None = None) -> dict:
    """Шукає mock-готелі у місті, ціна за ніч у USD; без max_price_usd повертає всі.
    Наприклад city='Rome', max_price_usd=100. Сортує за ціною; нічого не бронює."""
    return legacy.search_hotels.invoke({"city":city,"max_price_usd":max_price_usd})

@mcp.tool()
def search_flights(origin: str, destination: str, max_price_usd: float | None = None) -> dict:
    """Шукає mock-рейси в один бік між різними містами; максимум ціни у USD.
    Наприклад origin='Istanbul', destination='Paris', max_price_usd=200."""
    return legacy.search_flights.invoke({"origin":origin,"destination":destination,"max_price_usd":max_price_usd})

@mcp.tool()
def calculate_total_budget(nights: int, days: int, hotel_price_usd: float,
                           flight_price_usd: float, daily_expenses_usd: float) -> dict:
    """Рахує проживання + сумарний переліт + щоденні витрати. Усі суми USD.
    flight_price_usd має включати обидва напрямки, якщо потрібна подорож туди й назад."""
    return legacy.calculate_total_budget.invoke(locals())

@mcp.tool()
def book_hotel(city: str, hotel_name: str, nights: int, approval_token: str) -> dict:
    """Симулює бронювання відомого готелю на 1–30 ночей, без реальних платежів.
    Виклик дозволений тільки довіреному executor після HITL. approval_token —
    внутрішній підпис погоджених параметрів, не генерується LLM."""
    args = legacy.BookHotelInput(city=city,hotel_name=hotel_name,nights=nights).model_dump()
    if not verify(os.getenv("MCP_APPROVAL_SECRET",""),args,approval_token):
        raise ValueError("human_approval_required")
    return legacy.book_hotel.invoke(args)

@mcp.resource("travel://destinations")
def destinations() -> str:
    """Read-only каталог підтримуваних напрямків, валют та mock-витрат."""
    return json.dumps(legacy.DESTINATIONS, ensure_ascii=False)

@mcp.resource("travel://knowledge")
def travel_knowledge() -> str:
    """Read-only навчальні документи про транспорт, пам'ятки, бюджет та правила."""
    return json.dumps(load_documents(), ensure_ascii=False)

@mcp.prompt()
def travel_reply(city: str, topic: str) -> str:
    """Шаблон відповіді про місто: тема, джерела, валюта та застереження про mock."""
    return f"Підготуй відповідь про {city} на тему {topic}. Наведи лише підтверджені джерела, ціни у USD; поясни обмеження навчальних даних."

if __name__ == "__main__":
    mcp.run(transport="stdio")
