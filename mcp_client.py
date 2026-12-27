"""Виявлення MCP tools через офіційний LangChain adapter."""
import os
import secrets
import sys
from pathlib import Path
from langchain_mcp_adapters.client import MultiServerMCPClient

SERVER = Path(__file__).with_name("mcp_server.py").resolve()

def connection(secret: str) -> dict:
    # Не передаємо OPENAI_API_KEY чи LANGSMITH_API_KEY серверу.
    return {"transport":"stdio", "command":sys.executable, "args":[str(SERVER)],
            "env":{"MCP_APPROVAL_SECRET":secret, "PYTHONUTF8":"1", "ANONYMIZED_TELEMETRY":"False"}}

async def load_mcp_tools(secret: str | None = None):
    secret = secret or secrets.token_hex(32)
    client = MultiServerMCPClient({"travel":connection(secret)})
    tools = await client.get_tools()
    return {tool.name: tool for tool in tools}, secret
