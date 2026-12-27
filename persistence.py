"""ДЗ2 SqliteSaver: асинхронний варіант для MCP та LangGraph."""
from contextlib import asynccontextmanager
from pathlib import Path
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
DB_PATH=Path(__file__).with_name("agent_state.db")
@asynccontextmanager
async def persistent_saver(db_path=DB_PATH):
    async with AsyncSqliteSaver.from_conn_string(str(db_path)) as saver:
        await saver.setup()
        yield saver
