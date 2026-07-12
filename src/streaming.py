"""Console rendering helpers for streamed LangGraph agent events."""

from __future__ import annotations

import json
import sys

# Separate styles make interleaved graph events readable in a single terminal.
ANSI = {
    "reset": "\033[0m",
    "separator": "\033[90m",            # Bright black / gray
    "system_header": "\033[1;97;40m",   # Bold bright white on black
    "system_text": "\033[36m",          # Cyan
    "user_prompt": "\033[1;33m",        # Bold yellow
    "thinking_header": "\033[1;35m",    # Bold magenta
    "thinking_content": "\033[2;35m",   # Dim magenta
    "thinking_footer": "\033[35m",      # Magenta
    "agent_header": "\033[1;32m",       # Bold green
    "agent_response": "\033[32m",       # Green
    "tool_call_header": "\033[1;34m",   # Bold blue
    "tool_call_content": "\033[34m",    # Blue
    "tool_chunk_header": "\033[1;36m",  # Bold cyan
    "tool_chunk_content": "\033[36m",   # Cyan
    "tool_result_header": "\033[1;95m", # Bold bright magenta
    "tool_result_content": "\033[95m",  # Bright magenta
    "error": "\033[1;31m",              # Bold red
    "success": "\033[1;32m",            # Bold green
}

THINKING_OPEN = "<thinking>"
THINKING_CLOSE = "</thinking>"
THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"


def colorize(style: str, text: str) -> str:
    """Wrap text in an ANSI style and reset afterwards."""
    return f"{ANSI[style]}{text}{ANSI['reset']}"


try:
    from langchain_core.messages import AIMessage, HumanMessage
except ModuleNotFoundError:  # pragma: no cover - exercised only in minimal test environments
    class AIMessage:  # type: ignore[no-redef]
        """Small fallback so console streaming helpers remain unit-testable without LangChain."""

        def __init__(self, content=""):
            self.content = content

    class HumanMessage:  # type: ignore[no-redef]
        """Small fallback so console streaming helpers remain unit-testable without LangChain."""

        def __init__(self, content=""):
            self.content = content

try:
    from langgraph.errors import GraphRecursionError
except ModuleNotFoundError:  # pragma: no cover - exercised only in minimal test environments
    class GraphRecursionError(Exception):  # type: ignore[no-redef]
        """Fallback used by streaming unit tests when LangGraph is not installed."""

try:
    from .agent import DEFAULT_RECURSION_LIMIT
except ImportError:  # pragma: no cover - exercised only in minimal test environments
    DEFAULT_RECURSION_LIMIT = 20

from .runner import AgentRunner, InputSchema, OutputSchema, append_user_message, extract_final_response


def _is_tool_message(message) -> bool:
    """Return True for LangChain ToolMessage instances without requiring callers to import them."""
    return message.__class__.__name__ == "ToolMessage"


def _tool_result_key(message) -> str:
    """Build a stable de-duplication key for streamed tool results."""
    tool_call_id = getattr(message, "tool_call_id", None)
    if tool_call_id:
        return f"tool_call_id:{tool_call_id}"
    return f"content:{_extract_text_content(getattr(message, 'content', ''))}"


def _stable_json(value) -> str:
    """Return deterministic JSON for de-duplication keys, falling back to repr."""
    try:
        return json.dumps(value, sort_keys=True, default=str)
    except TypeError:
        return repr(value)


def _tool_call_key(tool_call: dict) -> str:
    """Build a stable de-duplication key for fully resolved tool calls."""
    tool_call_id = tool_call.get("id")
    if tool_call_id:
        return f"tool_call_id:{tool_call_id}"

    name = tool_call.get("name") or "unknown_tool"
    args = tool_call.get("args") or {}
    return f"name:{name}|args:{_stable_json(args)}"


def _partial_tool_call_key(tool_call_chunk: dict, fallback_index: int) -> str:
    """Build a stable key for a streaming partial tool-call progress notice."""
    tool_call_id = tool_call_chunk.get("id")
    if tool_call_id:
        return f"tool_call_id:{tool_call_id}"

    chunk_index = tool_call_chunk.get("index")
    if chunk_index is not None:
        return f"index:{chunk_index}"

    name = tool_call_chunk.get("name") or "unknown_tool"
    return f"fallback:{fallback_index}:{name}"


def _extract_text_content(content) -> str:
    """Return printable text from LangChain content strings or content blocks."""
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                block_text = block.get("text") or block.get("content")
                if block_text:
                    parts.append(str(block_text))
        return "".join(parts)

    return str(content or "")


def _extract_stream_text_blocks(content) -> tuple[str, str]:
    """Split LangChain content blocks into visible text and reasoning text.

    Streaming providers may emit reasoning as native metadata, literal
    ``<thinking>`` tags, or typed content blocks. Keeping these channels
    separate prevents chain-of-thought text from being rendered as the final
    assistant reply.
    """
    if not isinstance(content, list):
        return _extract_text_content(content), ""

    visible_parts = []
    reasoning_parts = []
    for block in content:
        if isinstance(block, str):
            visible_parts.append(block)
            continue

        if not isinstance(block, dict):
            visible_parts.append(str(block or ""))
            continue

        block_type = str(block.get("type") or "").lower()
        block_text = block.get("text") or block.get("content") or ""
        if not block_text:
            continue

        if block_type in {"reasoning", "thinking", "reasoning_content"}:
            reasoning_parts.append(str(block_text))
        else:
            visible_parts.append(str(block_text))

    return "".join(visible_parts), "".join(reasoning_parts)


def _extract_reasoning_chunk(message_chunk) -> str:
    """Best-effort extraction of provider-native reasoning/thinking stream fields."""
    parts = []
    _visible_text, content_block_reasoning = _extract_stream_text_blocks(getattr(message_chunk, "content", ""))
    if content_block_reasoning:
        parts.append(content_block_reasoning)

    for container_name in ("additional_kwargs", "response_metadata"):
        container = getattr(message_chunk, container_name, {}) or {}
        if not isinstance(container, dict):
            continue
        for key in ("reasoning_content", "reasoning", "thinking"):
            value = container.get(key)
            if value:
                parts.append(_extract_text_content(value))
    return "".join(parts)


class MessageBlockStreamer:
    """Incrementally print thinking blocks separately from the final answer.

    The parser keeps a small buffer so tags split across token chunks are still
    handled correctly. Provider-native reasoning chunks are treated as thinking
    even when no literal <thinking> tags are present in the final content.
    """

    def __init__(self):
        """Initialize parser state for streamed message chunks."""
        self._buffer = ""
        self._inside_thinking = False
        self._thinking_started = False
        self._answer_started = False

    def _start_thinking(self):
        """Open the reasoning block once per contiguous reasoning stream."""
        if not self._thinking_started:
            print(colorize("thinking_header", "\n=== thinking stream ==="), flush=True)
            self._thinking_started = True

    def _end_thinking(self):
        """Close the active reasoning block before other output appears."""
        if self._thinking_started:
            print(colorize("thinking_footer", "\n=== end thinking ==="), flush=True)
            self._thinking_started = False

    def _start_answer(self):
        """Start the visible assistant reply block after any thinking block."""
        if self._thinking_started:
            self._end_thinking()
        if not self._answer_started:
            print(colorize("agent_header", "\n=== agent reply ==="), flush=True)
            self._answer_started = True

    def _write_thinking(self, text: str):
        """Write text to the reasoning block when content is available."""
        if not text:
            return
        self._start_thinking()
        sys.stdout.write(colorize("thinking_content", text))
        sys.stdout.flush()

    def _write_answer(self, text: str):
        """Write text to the visible answer block when content is available."""
        if not text:
            return
        self._start_answer()
        stream_agent_response(text)

    def write_reasoning(self, text: str):
        """Print provider-native reasoning content."""
        self._write_thinking(text)

    def write_content(self, text: str):
        """Print assistant content while routing <thinking> blocks separately."""
        if not text:
            return

        self._buffer += text
        self._drain_buffer(final=False)

    def finish(self):
        """Flush any buffered partial text at the end of the stream."""
        self._drain_buffer(final=True)
        if self._thinking_started:
            self._end_thinking()

    def _drain_buffer(self, final: bool):
        """Emit buffered text while preserving split thinking tags."""
        while self._buffer:
            if self._inside_thinking:
                close_index, close_tag = self._find_first_tag([THINKING_CLOSE, THINK_CLOSE])
                if close_index == -1:
                    emit_until = len(self._buffer) if final else max(0, len(self._buffer) - self._max_tag_len() + 1)
                    self._write_thinking(self._buffer[:emit_until])
                    self._buffer = self._buffer[emit_until:]
                    return

                self._write_thinking(self._buffer[:close_index])
                self._buffer = self._buffer[close_index + len(close_tag):]
                self._inside_thinking = False
                self._end_thinking()
                continue

            open_index, open_tag = self._find_first_tag([THINKING_OPEN, THINK_OPEN])
            if open_index == -1:
                emit_until = len(self._buffer) if final else max(0, len(self._buffer) - self._max_tag_len() + 1)
                self._write_answer(self._buffer[:emit_until])
                self._buffer = self._buffer[emit_until:]
                return

            self._write_answer(self._buffer[:open_index])
            self._buffer = self._buffer[open_index + len(open_tag):]
            self._inside_thinking = True
            self._start_thinking()

    def before_tool_event(self):
        """Close open prose blocks before printing a tool block."""
        self._drain_buffer(final=True)
        if self._thinking_started:
            self._end_thinking()

    def _find_first_tag(self, tags: list[str]) -> tuple[int, str]:
        """Return the earliest tag match in the current buffer."""
        lower_buffer = self._buffer.lower()
        matches = [(lower_buffer.find(tag), tag) for tag in tags]
        matches = [(index, tag) for index, tag in matches if index != -1]
        if not matches:
            return -1, ""
        return min(matches, key=lambda item: item[0])

    @staticmethod
    def _max_tag_len() -> int:
        """Return the look-behind size needed for split tag detection."""
        return max(len(THINKING_OPEN), len(THINKING_CLOSE), len(THINK_OPEN), len(THINK_CLOSE))


def stream_agent_response(response_chunk: str):
    """Stream agent response chunk to the console."""
    if not response_chunk:
        return
    sys.stdout.write(colorize("agent_response", response_chunk))
    sys.stdout.flush()


def stream_tool_event(
    message,
    printed_tool_result_keys: set[str] | None = None,
    printed_tool_call_keys: set[str] | None = None,
):
    """Print resolved tool call or tool result events as distinct blocks.

    LangChain message chunks may expose ``tool_call_chunks`` while the model is
    still streaming a tool-call argument JSON object. Those chunks are partial
    and can arrive token-by-token, so this function intentionally ignores them
    and only renders fully resolved ``tool_calls``. The shared
    ``printed_tool_call_keys`` set suppresses duplicates when the same resolved
    call appears in both ``stream_mode=\"messages\"`` and
    ``stream_mode=\"updates\"``.
    """
    printed = False
    tool_calls = getattr(message, "tool_calls", None) or []

    for tool_call in tool_calls:
        call_key = _tool_call_key(tool_call)
        if printed_tool_call_keys is not None and call_key in printed_tool_call_keys:
            continue
        if printed_tool_call_keys is not None:
            printed_tool_call_keys.add(call_key)

        name = tool_call.get("name") or "unknown_tool"
        args = tool_call.get("args") or {}
        print(colorize("tool_call_header", f"\n=== tool call: {name} ==="))
        print(colorize("tool_call_content", str(args)), flush=True)
        printed = True

    if _is_tool_message(message):
        result_key = _tool_result_key(message)
        if printed_tool_result_keys is not None and result_key in printed_tool_result_keys:
            return printed
        if printed_tool_result_keys is not None:
            printed_tool_result_keys.add(result_key)
        print(colorize("tool_result_header", "\n=== tool result ==="))
        print(colorize("tool_result_content", _extract_text_content(message.content)), flush=True)
        printed = True

    return printed


def stream_tool_event_after_closing_blocks(
    block_streamer: MessageBlockStreamer,
    message,
    printed_tool_result_keys: set[str] | None = None,
    printed_tool_call_keys: set[str] | None = None,
) -> bool:
    """Print a resolved tool event without interleaving it inside prose.

    Partial ``tool_call_chunks`` are deliberately not considered tool events;
    printing them would create one noisy block per streamed argument fragment.
    """
    has_tool_event = (
        bool(getattr(message, "tool_calls", None))
        or _is_tool_message(message)
    )
    if not has_tool_event:
        return False

    block_streamer.before_tool_event()
    return stream_tool_event(
        message,
        printed_tool_result_keys=printed_tool_result_keys,
        printed_tool_call_keys=printed_tool_call_keys,
    )


def stream_preparing_tool_calls(
    block_streamer: MessageBlockStreamer,
    message_chunk,
    printed_preparing_tool_call_keys: set[str],
) -> bool:
    """Print a one-time progress notice for streamed partial tool calls.

    Partial tool-call chunks can arrive while the model is still constructing
    JSON arguments. Showing the tool name gives immediate feedback without
    rendering unstable, noisy argument fragments.
    """
    printed = False
    tool_call_chunks = getattr(message_chunk, "tool_call_chunks", None) or []
    for fallback_index, tool_call_chunk in enumerate(tool_call_chunks):
        if not isinstance(tool_call_chunk, dict):
            continue

        name = tool_call_chunk.get("name")
        if not name:
            continue

        call_key = _partial_tool_call_key(tool_call_chunk, fallback_index)
        if call_key in printed_preparing_tool_call_keys:
            continue

        printed_preparing_tool_call_keys.add(call_key)
        block_streamer.before_tool_event()
        print(colorize("tool_chunk_header", f"\n=== preparing tool call: {name} ==="), flush=True)
        printed = True

    return printed


def stream_graph_events(
    agent,
    messages: list,
    debug_events: bool = False,
    recursion_limit: int = DEFAULT_RECURSION_LIMIT,
):
    """Stream one graph invocation and return the final message history."""
    block_streamer = MessageBlockStreamer()
    final_state = None
    accumulated_messages = list(messages)
    printed_tool_result_keys: set[str] = set()
    printed_tool_call_keys: set[str] = set()
    printed_preparing_tool_call_keys: set[str] = set()
    graph_config = {"recursion_limit": recursion_limit}

    try:
        for event in agent.stream(
            {"messages": messages},
            config=graph_config,
            stream_mode=["messages", "updates", "values"],
        ):
            if not isinstance(event, tuple) or len(event) != 2:
                continue

            stream_mode, payload = event

            if debug_events and stream_mode in {"updates", "values"}:
                if stream_mode == "updates" and isinstance(payload, dict):
                    node_names = ", ".join(payload.keys())
                    print(colorize("separator", f"\n--- graph update: {node_names} ---"), flush=True)
                elif stream_mode == "values":
                    print(colorize("separator", "\n--- graph state checkpoint ---"), flush=True)

            if stream_mode == "messages":
                message_chunk, _metadata = payload
                if _is_tool_message(message_chunk):
                    stream_tool_event_after_closing_blocks(
                        block_streamer,
                        message_chunk,
                        printed_tool_result_keys=printed_tool_result_keys,
                        printed_tool_call_keys=printed_tool_call_keys,
                    )
                    continue

                # Wait for the aggregated AIMessage before rendering tool args.
                if getattr(message_chunk, "tool_calls", None) or getattr(message_chunk, "tool_call_chunks", None):
                    stream_preparing_tool_calls(
                        block_streamer,
                        message_chunk,
                        printed_preparing_tool_call_keys,
                    )
                    continue

                block_streamer.write_reasoning(_extract_reasoning_chunk(message_chunk))
                visible_content, _content_reasoning = _extract_stream_text_blocks(getattr(message_chunk, "content", ""))
                block_streamer.write_content(visible_content)
                continue

            if stream_mode == "updates":
                for node_name, node_state in payload.items():
                    if node_name in {"chat_bot", "tools"} and isinstance(node_state, dict):
                        node_messages = node_state.get("messages", [])
                        accumulated_messages.extend(node_messages)
                        for message in node_messages:
                            stream_tool_event_after_closing_blocks(
                                block_streamer,
                                message,
                                printed_tool_result_keys=printed_tool_result_keys,
                                printed_tool_call_keys=printed_tool_call_keys,
                            )
                continue

            if stream_mode == "values" and isinstance(payload, dict):
                final_state = payload
    except GraphRecursionError:
        block_streamer.finish()
        max_iterations_message = (
            f"Max tool iterations reached after {recursion_limit} graph steps. "
            "I stopped this turn to prevent an infinite tool loop."
        )
        print(colorize("error", f"\n=== max tool iterations reached ===\n{max_iterations_message}"), flush=True)
        print()
        return accumulated_messages + [AIMessage(content=max_iterations_message)]

    block_streamer.finish()
    print()
    return final_state.get("messages", []) if final_state else messages


class ConsoleStreamingAgentRunner(AgentRunner):
    """CLI adapter that runs one normalized turn through streamed graph events."""

    def __init__(self, agent, debug_events: bool = False, recursion_limit: int = DEFAULT_RECURSION_LIMIT):
        """Store console streaming dependencies for subsequent turns."""
        self.agent = agent
        self.debug_events = debug_events
        self.recursion_limit = recursion_limit

    def run_turn(self, input_data: InputSchema) -> OutputSchema:
        """Append the prompt, stream the graph, and return normalized output."""
        messages = append_user_message(input_data.messages, input_data.prompt)
        final_messages = stream_graph_events(
            self.agent,
            messages,
            debug_events=self.debug_events,
            recursion_limit=self.recursion_limit,
        )

        return OutputSchema(
            response=extract_final_response(final_messages),
            messages=final_messages,
            conversation_id=input_data.conversation_id,
            metadata={
                "source": input_data.source,
                "debug_events": self.debug_events,
                "recursion_limit": self.recursion_limit,
            },
        )
