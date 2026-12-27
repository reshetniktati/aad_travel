from typing import Annotated, TypedDict, Literal

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field, model_validator, ConfigDict
from typing import Any


class PendingToolCall(TypedDict):
    """Інструмент, який очікує підтвердження."""

    name: str
    args: dict[str, Any]


class Plan(BaseModel):
    """План виконання задачі."""

    goal: str = Field(
        description="Головна ціль користувача"
    )

    steps: list[str] = Field(
        min_length=1,
        description="Послідовність конкретних кроків виконання задачі"
    )


class ReplanDecision(BaseModel):
    """Рішення щодо подальшого виконання плану."""

    action: Literal["continue", "replan", "finish"] = Field(
        description=(
            "continue — продовжити виконання, "
            "replan — змінити залишкові кроки, "
            "finish — завершити виконання"
        )
    )

    updated_steps: list[str] | None = Field(
        default=None,
        description="Нові кроки, якщо action дорівнює replan"
    )

    reasoning: str = Field(
        description="Коротке пояснення прийнятого рішення"
    )

    @model_validator(mode="after")
    def validate_decision(self) -> "ReplanDecision":

        if self.action == "replan" and not self.updated_steps:
            raise ValueError(
                "Для replan необхідно надати оновлені кроки"
            )

        return self


class PlanExecuteState(TypedDict):
    """Спільний стан Plan-and-Execute агента."""

    messages: Annotated[list[BaseMessage], add_messages]

    goal: str
    plan: list[str]
    current_step: int
    results: list[str]
    completed: bool

    iteration_count: int
    max_iterations: int
    replan_count: int

    final_answer: str | None
    stop_reason: str | None

    rag_call_count: int
    pending_tool_call: PendingToolCall | None
    booking_completed: bool
    approved_booking_args: dict[str, Any] | None
    tool_results: list[dict]
    last_tool_signature: str | None
    repeated_tool_calls: int
    safety_flags: list[str]
    step_count: int
    max_steps: int


class HumanDecision(BaseModel):
    """Рішення користувача щодо ризикованої операції."""

    model_config = ConfigDict(extra="forbid")
    action: Literal["approve", "reject", "edit"]

    edited_args: dict[str, Any] | None = Field(
        default=None,
        description="Оновлені параметри інструмента"
    )

    @model_validator(mode="after")
    def validate_decision(self) -> "HumanDecision":

        if self.action == "edit" and not self.edited_args:
            raise ValueError(
                "Для edit необхідно надати нові параметри"
            )

        return self

class AgentResponse(BaseModel):
    """Фінальна відповідь агента"""

    answer: str = Field(
        description="Фінальна відповідь на запит користувача"
    )
    confidence: float = Field(
        ge=0,
        le=1,
        description="Рівень впевненості агента від 0 до 1"
    )
    sources: list[str] = Field(
        default_factory=list,
        description="Джерела інформації, використані агентом"
    )


class TrajectoryStep(BaseModel):
    """Інформація про один крок виконання агента."""

    step_number: int = Field(ge=1)
    node_name: str
    agent_name: str = "legacy"
    thread_id: str = ""
    input: dict[str, Any]
    output: dict[str, Any]
    tool_calls: list[dict[str, Any]] = Field(
        default_factory=list
    )
    timestamp: str
    duration_ms: float = Field(ge=0)


class AgentState(TypedDict):
    """Спільний стан ReAct-агента."""

    messages: Annotated[list[BaseMessage], add_messages]
    step_count: int
    max_steps: int
    last_tool_signature: str | None
    repeated_tool_calls: int
    response: AgentResponse | None
    trajectory: list[TrajectoryStep]
    stop_reason: str | None
    safety_flags: list[str]
    results: list[dict]
    pending_tool_call: PendingToolCall | None
    current_agent: str
