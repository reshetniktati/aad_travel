
import json

import pytest

from langchain_core.messages import AIMessage, HumanMessage

from trajectory_logger import (
    serialize,
    extract_tool_calls,
    log_node,
    trajectory_context,
    save_trajectory,
)
from schemas import AgentResponse, TrajectoryStep


def test_serialize_pydantic_model():
    response = AgentResponse(
        answer="Test answer",
        confidence=0.9,
        sources=["mock_data"],
    )

    result = serialize(response)

    assert result == {
        "answer": "Test answer",
        "confidence": 0.9,
        "sources": ["mock_data"],
    }


def test_serialize_nested_data():
    data = {
        "messages": [
            HumanMessage(content="Hello"),
        ],
    }

    result = serialize(data)

    assert result["messages"][0]["content"] == "Hello"


def test_extract_empty_tool_calls():
    assert extract_tool_calls([]) == []


def test_extract_tool_calls():
    message = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "search_hotels",
                "args": {
                    "city": "paris",
                    "max_price_usd": 150,
                },
                "id": "call_1",
            },
        ],
    )

    result = extract_tool_calls([message])

    assert len(result) == 1
    assert result[0]["name"] == "search_hotels"
    assert result[0]["args"]["city"] == "paris"


def test_extract_tool_calls_from_human_message():
    messages = [
        HumanMessage(content="Hello"),
    ]

    assert extract_tool_calls(messages) == []


@pytest.mark.asyncio
async def test_log_node():
    trajectory = []

    token = trajectory_context.set(trajectory)

    @log_node("test_node")
    async def test_node(state):
        return {
            "result": "success",
        }

    try:
        result = await test_node({
            "query": "test",
        })

        assert result["result"] == "success"
        assert len(trajectory) == 1

        step = trajectory[0]

        assert step.step_number == 1
        assert step.node_name == "test_node"
        assert step.input == {"query": "test"}
        assert step.output == {"result": "success"}
        assert step.duration_ms >= 0
        assert step.timestamp

    finally:
        trajectory_context.reset(token)


@pytest.mark.asyncio
async def test_log_node_error():
    trajectory = []

    token = trajectory_context.set(trajectory)

    @log_node("error_node")
    async def error_node(state):
        raise ValueError("Test error")

    try:

        with pytest.raises(ValueError):
            await error_node({})

        assert len(trajectory) == 1
        assert trajectory[0].output["status"] == "error"
        assert trajectory[0].output["error"] == "Test error"

    finally:
        trajectory_context.reset(token)


@pytest.mark.asyncio
async def test_log_multiple_nodes():
    trajectory = []

    token = trajectory_context.set(trajectory)

    @log_node("first")
    async def first_node(state):
        return {"value": 1}

    @log_node("second")
    async def second_node(state):
        return {"value": 2}

    try:
        await first_node({})
        await second_node({})

        assert len(trajectory) == 2
        assert trajectory[0].step_number == 1
        assert trajectory[1].step_number == 2

    finally:
        trajectory_context.reset(token)


def test_save_trajectory(tmp_path):
    file_path = tmp_path / "trajectory.json"

    trajectory = [
        TrajectoryStep(
            step_number=1,
            node_name="agent",
            input={"query": "Test"},
            output={"result": "success"},
            tool_calls=[],
            timestamp="2026-12-15T12:00:00+00:00",
            duration_ms=100.0,
        ),
    ]

    save_trajectory(
        trajectory,
        str(file_path),
    )

    assert file_path.exists()

    with file_path.open(encoding="utf-8") as file:
        data = json.load(file)

    assert len(data) == 1
    assert data[0]["node_name"] == "agent"
    assert data[0]["duration_ms"] == 100.0
