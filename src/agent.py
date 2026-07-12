"""LangGraph agent assembly for local Ollama chat and Markdown file tools."""

import inspect
import re
import os
from uuid import uuid4
from dataclasses import dataclass
from typing import Annotated, Sequence, TypedDict, Optional
from langchain_ollama import ChatOllama
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage
from langchain_core.tools import BaseTool
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition


class AgentState(TypedDict):
    """Conversation state carried between LangGraph nodes."""
    messages: Annotated[Sequence[BaseMessage], add_messages]


THINKING_BLOCK_RE = re.compile(r"<think(?:ing)?>(.*?)</think(?:ing)?>", re.DOTALL | re.IGNORECASE)


DEFAULT_MODEL = "mdq100/qwen3.5-coder:35b"
DEFAULT_TEMPERATURE = 0.1
# LangGraph counts super-steps; one chat_bot/tools cycle consumes about two.
DEFAULT_RECURSION_LIMIT = 20


@dataclass(frozen=True)
class AgentConfig:
    """Runtime configuration for the local Ollama-backed agent."""

    model: str = DEFAULT_MODEL
    temperature: float = DEFAULT_TEMPERATURE
    base_url: Optional[str] = None
    reasoning: bool = True
    recursion_limit: int = DEFAULT_RECURSION_LIMIT


def _parse_bool(value: Optional[str], default: bool) -> bool:
    """Parse common environment boolean values."""
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def get_agent_config() -> AgentConfig:
    """Build agent configuration from environment variables.

    Supported variables are ``TOOLBLOCK_OLLAMA_MODEL``,
    ``TOOLBLOCK_OLLAMA_BASE_URL``, ``TOOLBLOCK_TEMPERATURE``,
    ``TOOLBLOCK_REASONING``, and ``TOOLBLOCK_RECURSION_LIMIT``.
    """
    temperature_value = os.getenv("TOOLBLOCK_TEMPERATURE")
    try:
        temperature = float(temperature_value) if temperature_value else DEFAULT_TEMPERATURE
    except ValueError:
        temperature = DEFAULT_TEMPERATURE

    recursion_limit_value = os.getenv("TOOLBLOCK_RECURSION_LIMIT")
    try:
        recursion_limit = int(recursion_limit_value) if recursion_limit_value else DEFAULT_RECURSION_LIMIT
    except ValueError:
        recursion_limit = DEFAULT_RECURSION_LIMIT

    return AgentConfig(
        model=os.getenv("TOOLBLOCK_OLLAMA_MODEL", DEFAULT_MODEL),
        temperature=temperature,
        base_url=os.getenv("TOOLBLOCK_OLLAMA_BASE_URL") or None,
        reasoning=_parse_bool(os.getenv("TOOLBLOCK_REASONING"), True),
        recursion_limit=max(2, recursion_limit),
    )


def _supports_chat_ollama_reasoning(chat_ollama_cls: type = ChatOllama) -> bool:
    """Return whether the installed ChatOllama exposes a reasoning field.

    ``reasoning`` support is version-specific in ``langchain_ollama``. Avoid
    passing it blindly so older installed versions covered by requirements.txt
    do not fail with an unexpected constructor argument.
    """
    model_fields = getattr(chat_ollama_cls, "model_fields", None)
    if isinstance(model_fields, dict):
        return "reasoning" in model_fields

    legacy_fields = getattr(chat_ollama_cls, "__fields__", None)
    if isinstance(legacy_fields, dict):
        return "reasoning" in legacy_fields

    try:
        parameters = inspect.signature(chat_ollama_cls).parameters
    except (TypeError, ValueError):
        return False

    return "reasoning" in parameters


SYSTEM_PROMPT_HEADER = """You are a helpful chat assistant powered by local Ollama. You can read and write Markdown files in the Asset folder.

Available tools:
{tool_list}

When asked about Markdown files, use these tools instead of giving generic instructions.
For general questions (like asking what model you are), answer directly without using tools.
Be concise and helpful in your responses.

If your model/runtime provides a reasoning stream, keep the final answer separate from that reasoning.
Do not wrap final answers in <thinking> tags. Tool calls should be emitted through the tool-calling API, not as text."""


def _build_system_prompt(tools: Sequence[BaseTool]) -> str:
    """Render the system prompt with a tool list generated from the bound tools.

    Tool metadata keeps the prompt synchronized when tools are renamed or
    replaced without maintaining a separate numbered list.
    """
    tool_lines = [f"{i}. {tool.name}({_tool_signature(tool)}) - {tool.description}" for i, tool in enumerate(tools, start=1)]
    return SYSTEM_PROMPT_HEADER.format(tool_list="\n".join(tool_lines))


def _tool_signature(tool: BaseTool) -> str:
    """Best-effort human-readable arg signature from a tool's args schema."""
    schema = getattr(tool, "args", None) or {}
    if not isinstance(schema, dict):
        return ""
    return ", ".join(f"{name}: {info.get('type', 'any')}" for name, info in schema.items())


def _extract_text_content(content) -> str:
    """Return plain text from LangChain message content shapes."""
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        text_parts = []
        for block in content:
            if isinstance(block, str):
                text_parts.append(block)
            elif isinstance(block, dict):
                block_text = block.get("text") or block.get("content")
                if block_text:
                    text_parts.append(str(block_text))
        return "".join(text_parts)

    return str(content or "")


def _clean_thinking_from_response(message: AIMessage) -> str:
    """Return answer content with literal reasoning tags removed.

    The console streamer is responsible for displaying live reasoning content.
    Agent state only needs sanitized assistant text so hidden reasoning is not
    persisted into future conversation turns.
    """
    raw_content = _extract_text_content(message.content)
    clean_response = THINKING_BLOCK_RE.sub("", raw_content).strip()
    return clean_response


def _tool_call_id() -> str:
    """Generate a unique fallback id for provider tool calls that omit one."""
    return f"generated_tool_call_{uuid4()}"


def _normalize_tool_call_ids(tool_calls: Sequence[dict]) -> list[dict]:
    """Return tool calls with stable, unique ids for tool-result pairing.

    ToolNode (langgraph.prebuilt) requires every tool call to have an id to
    pair it with the resulting ToolMessage. Some Ollama tool-calling parses
    omit ids entirely, so this guarantees one exists before the graph routes
    to the tools node.
    """
    normalized = []
    for tool_call in tool_calls:
        if not isinstance(tool_call, dict):
            normalized.append(tool_call)
            continue
        normalized_call = dict(tool_call)
        normalized_call["id"] = normalized_call.get("id") or _tool_call_id()
        normalized.append(normalized_call)
    return normalized


def create_agent(config: Optional[AgentConfig] = None) -> CompiledStateGraph:
    """Create the compiled LangGraph workflow for one chat agent instance."""
    from .tools import read_md_file, write_md_file, list_md_files
    config = config or get_agent_config()

    llm_kwargs = {
        "model": config.model,
        "temperature": config.temperature,
    }
    if _supports_chat_ollama_reasoning():
        llm_kwargs["reasoning"] = config.reasoning
    if config.base_url:
        llm_kwargs["base_url"] = config.base_url
    llm = ChatOllama(**llm_kwargs)

    tools = [read_md_file, write_md_file, list_md_files]
    system_prompt = _build_system_prompt(tools)
    llm_with_tools = llm.bind_tools(tools)

    def chat_bot(state: AgentState) -> dict:
        """Invoke the LLM and normalize its response for LangGraph routing.

        LangGraph can stream this node with stream_mode="messages" for token-level
        LLM chunks and stream_mode="updates" for node/tool state updates.
        """
        messages = state["messages"]

        if not any(isinstance(m, SystemMessage) for m in messages):
            messages = [SystemMessage(content=system_prompt)] + list(messages)

        response: AIMessage = llm_with_tools.invoke(messages, config={"tags": ["tool_calling"]})
        clean_response = _clean_thinking_from_response(response)
        tool_calls = _normalize_tool_call_ids(getattr(response, "tool_calls", None) or [])

        # Tool calls must remain attached so tools_condition can route the graph.
        clean_message = AIMessage(
            content=clean_response,
            tool_calls=tool_calls,
            additional_kwargs=response.additional_kwargs,
            response_metadata=response.response_metadata,
            id=response.id,
            usage_metadata=getattr(response, "usage_metadata", None),
        )

        return {"messages": [clean_message]}

    # ToolNode preserves tool_call ids and converts tool failures into messages.
    tool_node = ToolNode(tools, handle_tool_errors=True)

    workflow = StateGraph(AgentState)

    workflow.add_node("chat_bot", chat_bot)
    workflow.add_node("tools", tool_node)

    workflow.add_edge(START, "chat_bot")
    workflow.add_conditional_edges("chat_bot", tools_condition, {"tools": "tools", END: END})
    workflow.add_edge("tools", "chat_bot")

    app = workflow.compile()
    return app
