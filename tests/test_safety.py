
import asyncio

import pytest

from safety import (
    create_tool_signature,
    check_max_steps,
    check_repeated_tool_call,
    create_safety_stop,
    run_with_timeout,
)


@pytest.fixture
def state():
    return {
        "messages": [],
        "step_count": 0,
        "max_steps": 10,
        "last_tool_signature": None,
        "repeated_tool_calls": 0,
        "response": None,
        "trajectory": [],
        "stop_reason": None,
        "safety_flags": [],
    }


@pytest.fixture
def tool_call():
    return {
        "name": "search_flights",
        "args": {
            "origin": "istanbul",
            "destination": "paris",
            "max_price": 200,
        },
    }


def test_max_steps_not_reached(state):
    state["step_count"] = 5

    assert check_max_steps(state) is False


def test_max_steps_reached(state):
    state["step_count"] = 10

    assert check_max_steps(state) is True


def test_max_steps_exceeded(state):
    state["step_count"] = 11

    assert check_max_steps(state) is True


def test_tool_signature(tool_call):
    signature = create_tool_signature(tool_call)

    assert isinstance(signature, str)
    assert "search_flights" in signature


def test_signature_argument_order():
    first = {
        "name": "search_flights",
        "args": {
            "origin": "istanbul",
            "destination": "paris",
        },
    }

    second = {
        "name": "search_flights",
        "args": {
            "destination": "paris",
            "origin": "istanbul",
        },
    }

    assert (
        create_tool_signature(first)
        == create_tool_signature(second)
    )


def test_first_tool_call(state, tool_call):
    updates = check_repeated_tool_call(
        state,
        tool_call,
    )

    assert updates["repeated_tool_calls"] == 1
    assert "stop_reason" not in updates


def test_second_tool_call(state, tool_call):
    state.update(
        check_repeated_tool_call(state, tool_call)
    )

    updates = check_repeated_tool_call(
        state,
        tool_call,
    )

    assert updates["repeated_tool_calls"] == 2
    assert "stop_reason" not in updates


def test_third_tool_call_stops_agent(state, tool_call):

    for _ in range(3):
        state.update(
            check_repeated_tool_call(state, tool_call)
        )

    assert state["repeated_tool_calls"] == 3
    assert state["stop_reason"] == "repeated_tool_calls"
    assert "repeated_tool_calls" in state["safety_flags"]


def test_different_arguments_reset_counter(
    state,
    tool_call,
):
    state.update(
        check_repeated_tool_call(state, tool_call)
    )

    state.update(
        check_repeated_tool_call(state, tool_call)
    )

    different_call = {
        **tool_call,
        "args": {
            **tool_call["args"],
            "max_price": 300,
        },
    }

    updates = check_repeated_tool_call(
        state,
        different_call,
    )

    assert updates["repeated_tool_calls"] == 1
    assert "stop_reason" not in updates


def test_create_safety_stop(state):
    result = create_safety_stop(
        state,
        "max_steps",
    )

    assert result["stop_reason"] == "max_steps"
    assert result["safety_flags"] == ["max_steps"]


def test_safety_flags_preserved(state):
    state["safety_flags"] = ["existing_flag"]

    result = create_safety_stop(
        state,
        "timeout",
    )

    assert result["safety_flags"] == [
        "existing_flag",
        "timeout",
    ]


@pytest.mark.asyncio
async def test_timeout_success():
    result = await run_with_timeout(
        asyncio.sleep(0, result="success"),
        timeout_seconds=1,
    )

    assert result == "success"


@pytest.mark.asyncio
async def test_timeout_exceeded():

    with pytest.raises(asyncio.TimeoutError):
        await run_with_timeout(
            asyncio.sleep(1),
            timeout_seconds=0.01,
        )
