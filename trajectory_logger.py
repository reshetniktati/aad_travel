import asyncio
import json

from contextvars import ContextVar
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path
from time import perf_counter
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage
from pydantic import BaseModel
from langgraph.errors import GraphInterrupt

from schemas import TrajectoryStep
from guardrails import sanitize


trajectory_context: ContextVar[
    list[TrajectoryStep] | None
] = ContextVar(
    "trajectory",
    default=None,
)


def serialize(value: Any) -> Any:
    """Перетворює об'єкти у JSON-сумісний формат."""

    if isinstance(value, BaseModel):
        return serialize(value.model_dump(mode="json"))

    if isinstance(value, dict):
        return {
            key: serialize(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [
            serialize(item)
            for item in value
        ]

    return value


def extract_tool_calls(
    messages: list[BaseMessage],
) -> list[dict]:
    """Отримує tool calls з останнього повідомлення."""

    if not messages:
        return []

    last_message = messages[-1]

    if isinstance(last_message, AIMessage):
        return serialize(last_message.tool_calls)

    return []


agent_context = ContextVar("agent_name", default="system")
thread_context = ContextVar("thread_id", default="")

def log_node(node_name: str, agent_name: str | None = None):
    """Декоратор для логування виконання вузлів графа."""

    def decorator(func):

        @wraps(func)
        async def wrapper(state, *args, **kwargs):
            trajectory = trajectory_context.get()

            if trajectory is None:
                return await func(state, *args, **kwargs)

            timestamp = datetime.now(
                timezone.utc
            ).isoformat()

            start_time = perf_counter()

            input_data = serialize({
                key: value
                for key, value in state.items()
                if key != "trajectory"
            })

            output_data = {}
            tool_calls = []

            if node_name == "tools" and state.get("messages"):
                tool_calls = extract_tool_calls(
                    state["messages"]
                )

            if node_name == "tool_dispatch":
                tool_calls = [{"name":state["name"], "args":state["args"]}]

            try:
                result = await func(
                    state,
                    *args,
                    **kwargs,
                )

                output_data = serialize({
                    key: value
                    for key, value in result.items()
                    if key != "trajectory"
                })

                if node_name == "agent":
                    tool_calls = extract_tool_calls(
                        result.get("messages", [])
                    )

                return result

            except GraphInterrupt:
                output_data = {"status":"interrupted","reason":"human_approval"}
                raise

            except asyncio.CancelledError:
                output_data = {
                    "status": "cancelled",
                    "reason": "execution_cancelled",
                }

                raise

            except Exception as error:
                output_data = {
                    "status": "error",
                    "error": str(error),
                }

                raise

            finally:
                duration_ms = (
                    perf_counter() - start_time
                ) * 1000

                step = TrajectoryStep(
                    step_number=len(trajectory) + 1,
                    node_name=node_name,
                    agent_name=agent_name or agent_context.get(),
                    thread_id=thread_context.get(),
                    input=sanitize(input_data),
                    output=sanitize(output_data),
                    tool_calls=sanitize(tool_calls),
                    timestamp=timestamp,
                    duration_ms=round(duration_ms, 2),
                )

                trajectory.append(step)

        return wrapper

    return decorator


def save_trajectory(
    trajectory: list[TrajectoryStep],
    file_path: str = "trajectory.json",
    append: bool = False,
) -> None:
    """Зберігає траєкторію агента у JSON-файл."""

    path = Path(file_path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    data = [
        step.model_dump(mode="json")
        for step in trajectory
    ]

    if append and path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        data = previous + data
    with path.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=2,
        )
