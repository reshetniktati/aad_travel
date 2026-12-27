"""Асинхронні тести реального MCP protocol через stdio, не прямі Python-функції."""
import sys
import json
from contextlib import asynccontextmanager
import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp_client import SERVER
from approval import sign

SECRET="test-only-secret-not-production"
@asynccontextmanager
async def session():
    params=StdioServerParameters(command=sys.executable,args=[str(SERVER)],env={"MCP_APPROVAL_SECRET":SECRET,"PYTHONUTF8":"1"})
    async with stdio_client(params) as (read,write):
        async with ClientSession(read,write) as client:
            await client.initialize()
            yield client

def result_data(result):
    assert not result.isError, result.content
    return result.structuredContent or json.loads(result.content[0].text)

@pytest.mark.asyncio
async def test_mcp_tools_discovery():
    async with session() as mcp:
        result=await mcp.list_tools()
        assert {t.name for t in result.tools}=={"get_destination_info","search_hotels","search_flights","calculate_total_budget","book_hotel"}
        assert all(t.description for t in result.tools)

@pytest.mark.asyncio
async def test_mcp_destination():
    async with session() as mcp:
        result=result_data(await mcp.call_tool("get_destination_info",{"city":" Париж "}))
        assert result["city"]=="Paris" and result["daily_expenses_usd"]==80

@pytest.mark.asyncio
async def test_mcp_hotels():
    async with session() as mcp:
        result=result_data(await mcp.call_tool("search_hotels",{"city":"paris","max_price_usd":100}))
        assert result["total_found"]==1 and result["hotels"][0]["price_usd"]==80

@pytest.mark.asyncio
async def test_mcp_invalid_route_and_price():
    async with session() as mcp:
        assert (await mcp.call_tool("search_flights",{"origin":"paris","destination":"paris"})).isError
        assert (await mcp.call_tool("search_hotels",{"city":"paris","max_price_usd":-4})).isError

@pytest.mark.asyncio
async def test_mcp_flights():
    async with session() as mcp:
        result=result_data(await mcp.call_tool("search_flights",{"origin":"istanbul","destination":"paris","max_price_usd":200}))
        assert result["flights"][0]["price_usd"]==140

@pytest.mark.asyncio
async def test_mcp_budget():
    async with session() as mcp:
        args={"nights":4,"days":5,"hotel_price_usd":80,"flight_price_usd":290,"daily_expenses_usd":80}
        result=result_data(await mcp.call_tool("calculate_total_budget",args))
        assert result["total_budget_usd"]==1010

@pytest.mark.asyncio
async def test_mcp_resources():
    async with session() as mcp:
        resources=await mcp.list_resources()
        assert {str(r.uri) for r in resources.resources}=={"travel://destinations","travel://knowledge"}
        result=await mcp.read_resource("travel://destinations")
        assert "paris" in json.loads(result.contents[0].text)
        docs=await mcp.read_resource("travel://knowledge")
        assert len(json.loads(docs.contents[0].text))==12

@pytest.mark.asyncio
async def test_mcp_prompts():
    async with session() as mcp:
        prompts=await mcp.list_prompts()
        assert {p.name for p in prompts.prompts}=={"travel_reply"}
        prompt=await mcp.get_prompt("travel_reply",{"city":"Paris","topic":"transport"})
        assert "Paris" in prompt.messages[0].content.text

@pytest.mark.asyncio
async def test_mcp_booking_requires_signed_approval():
    async with session() as mcp:
        args={"city":"rome","hotel_name":"Rome Inn","nights":3}
        denied=await mcp.call_tool("book_hotel",args|{"approval_token":"fake"})
        assert denied.isError
        forged=await mcp.call_tool("book_hotel",args|{"nights":5,"approval_token":sign(SECRET,args)})
        assert forged.isError
        approved=result_data(await mcp.call_tool("book_hotel",args|{"approval_token":sign(SECRET,args)}))
        assert approved["status"]=="confirmed" and approved["simulated"] and approved["total_price_usd"]==210
