import asyncio
import json

from typing import Any, Awaitable, TypeVar

from schemas import AgentState


MAX_STEPS = 10
MAX_REPEATS = 3
TIMEOUT_SECONDS = 60

T = TypeVar("T")

def create_tool_signature(
    tool_call: dict[str, Any],
) -> str:
    """Створює сигнатуру виклику інструменту."""

    return json.dumps(
        {
            "name": tool_call["name"],
            "args": tool_call["args"],
        },
        sort_keys=True,
        ensure_ascii=False,
    )


def check_max_steps(state: AgentState) -> bool:
    """Перевіряє досягнення ліміту ітерацій."""

    return state["step_count"] >= state["max_steps"]


def check_repeated_tool_call(
    state: AgentState,
    tool_call: dict[str, Any],
    max_repeats: int = MAX_REPEATS,
) -> dict:
    """Виявляє послідовні однакові виклики інструментів."""

    signature = create_tool_signature(tool_call)

    if signature == state["last_tool_signature"]:
        repeats = state["repeated_tool_calls"] + 1
    else:
        repeats = 1

    updates = {
        "last_tool_signature": signature,
        "repeated_tool_calls": repeats,
    }

    if repeats >= max_repeats:
        updates.update(
            create_safety_stop(
                state,
                "repeated_tool_calls",
            )
        )

    return updates


def create_safety_stop(
    state: AgentState,
    reason: str,
) -> dict:
    """Формує оновлення стану для безпечної зупинки."""

    return {
        "stop_reason": reason,
        "safety_flags": [
            *state["safety_flags"],
            reason,
        ],
    }


async def run_with_timeout(
    operation: Awaitable[T],
    timeout_seconds: float = TIMEOUT_SECONDS,
) -> T:
    """Обмежує загальний час виконання операції."""

    return await asyncio.wait_for(
        operation,
        timeout=timeout_seconds,
    )