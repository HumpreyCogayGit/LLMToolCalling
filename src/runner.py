"""Agent runner abstractions and normalized I/O schemas.

This module is the testing-interface layer between input sources (CLI, API,
fixtures, or automated harnesses) and the LangGraph agent implementation.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Mapping

from pydantic import BaseModel, ConfigDict, Field, field_validator

try:
    from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
except ModuleNotFoundError:  # pragma: no cover - keeps schema tests light in minimal envs
    class BaseMessage:  # type: ignore[no-redef]
        """Fallback base message used only when LangChain is unavailable."""

        def __init__(self, content: str = ""):
            self.content = content

    class AIMessage(BaseMessage):  # type: ignore[no-redef]
        """Fallback AI message used only when LangChain is unavailable."""

    class HumanMessage(BaseMessage):  # type: ignore[no-redef]
        """Fallback human message used only when LangChain is unavailable."""

try:
    from langgraph.errors import GraphRecursionError
except ModuleNotFoundError:  # pragma: no cover - keeps tests runnable without LangGraph
    class GraphRecursionError(Exception):  # type: ignore[no-redef]
        """Fallback recursion error used when LangGraph is unavailable."""

try:
    from .agent import DEFAULT_RECURSION_LIMIT
except ModuleNotFoundError:  # pragma: no cover - keeps schemas importable in minimal envs
    DEFAULT_RECURSION_LIMIT = 20


class InputSchema(BaseModel):
    """Normalized input for one agent turn.

    The ``prompt`` is the only required field. Input sources can attach prior
    LangChain messages, a conversation id, and source-specific metadata without
    changing the agent execution contract.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    prompt: str = Field(..., description="User prompt for this turn.")
    messages: list[Any] = Field(default_factory=list, description="Prior conversation messages.")
    conversation_id: str | None = Field(default=None, description="Optional external conversation id.")
    source: str = Field(default="unknown", description="Input source such as cli, api, or test.")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Source-specific request metadata.")

    @field_validator("prompt")
    @classmethod
    def normalize_prompt(cls, value: str) -> str:
        """Trim and reject empty prompts so every runner sees usable input."""
        normalized = value.strip()
        if not normalized:
            raise ValueError("prompt must not be empty")
        return normalized

    @field_validator("messages", mode="before")
    @classmethod
    def normalize_messages(cls, value: Any) -> list[Any]:
        """Accept tuples/other sequences while avoiding shared mutable history."""
        if value is None:
            return []
        if isinstance(value, list):
            return list(value)
        return list(value)


class OutputSchema(BaseModel):
    """Normalized output for one agent turn."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    response: str = Field(default="", description="Final assistant response text for this turn.")
    messages: list[Any] = Field(default_factory=list, description="Updated conversation messages.")
    conversation_id: str | None = Field(default=None, description="Conversation id echoed from the input.")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Runner-specific response metadata.")


class AgentRunner(ABC):
    """Abstract execution interface for CLI, API, and automated test harnesses."""

    def run(self, input_data: InputSchema | Mapping[str, Any] | str) -> OutputSchema:
        """Normalize one request, execute it, and normalize the response."""
        normalized_input = self.normalize_input(input_data)
        return self.run_turn(normalized_input)

    @staticmethod
    def normalize_input(input_data: InputSchema | Mapping[str, Any] | str) -> InputSchema:
        """Convert common input forms into an ``InputSchema`` instance."""
        if isinstance(input_data, InputSchema):
            return input_data
        if isinstance(input_data, str):
            return InputSchema(prompt=input_data)
        return InputSchema.model_validate(input_data)

    @abstractmethod
    def run_turn(self, input_data: InputSchema) -> OutputSchema:
        """Execute one normalized agent turn."""


def append_user_message(messages: list[Any], prompt: str) -> list[Any]:
    """Return a copied history with the current user prompt appended."""
    return [*messages, HumanMessage(content=prompt)]


def extract_final_response(messages: list[Any]) -> str:
    """Return the last assistant-like message content from a message history."""
    for message in reversed(messages):
        if isinstance(message, AIMessage) or message.__class__.__name__ == "AIMessage":
            return str(getattr(message, "content", "") or "")
    return ""


class LangGraphAgentRunner(AgentRunner):
    """Default non-interactive runner for APIs and automated harnesses."""

    def __init__(self, agent: Any, recursion_limit: int = DEFAULT_RECURSION_LIMIT):
        """Store the compiled graph and per-turn recursion limit."""
        self.agent = agent
        self.recursion_limit = recursion_limit

    def run_turn(self, input_data: InputSchema) -> OutputSchema:
        """Invoke the graph once and return normalized output."""
        messages = append_user_message(input_data.messages, input_data.prompt)
        metadata: dict[str, Any] = {"recursion_limit": self.recursion_limit}

        try:
            final_state = self.agent.invoke(
                {"messages": messages},
                config={"recursion_limit": self.recursion_limit},
            )
            final_messages = list(final_state.get("messages", messages)) if isinstance(final_state, dict) else messages
        except GraphRecursionError:
            response = (
                f"Max tool iterations reached after {self.recursion_limit} graph steps. "
                "I stopped this turn to prevent an infinite tool loop."
            )
            final_messages = [*messages, AIMessage(content=response)]
            metadata["recursion_error"] = True

        return OutputSchema(
            response=extract_final_response(final_messages),
            messages=final_messages,
            conversation_id=input_data.conversation_id,
            metadata=metadata,
        )