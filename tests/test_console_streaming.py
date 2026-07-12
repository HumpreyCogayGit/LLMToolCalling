"""Regression tests for console streaming event rendering."""

import io
import importlib.util
import unittest
from contextlib import redirect_stdout

from src.console_chat_agent import (
    ConsoleStreamingAgentRunner,
    GraphRecursionError,
    InputSchema,
    MessageBlockStreamer,
    stream_graph_events,
    stream_tool_event_after_closing_blocks,
)


class PartialToolCallChunk:
    """Mimic an AIMessageChunk carrying partial tool-call argument fragments."""

    content = ""
    tool_calls = []
    tool_call_chunks = [
        {
            "name": "read_md_file",
            "args": '{"file_name": "Ani',
            "id": "call_1",
            "index": 0,
        }
    ]


class ResolvedToolCallMessage:
    """Mimic a completed AI message/chunk with resolved tool calls."""

    content = ""
    tool_calls = [
        {
            "name": "read_md_file",
            "args": {"file_name": "animals.md"},
            "id": "call_1",
        }
    ]


class MessageChunkWithPrematureToolCall:
    """Mimic a provider/parser exposing partial tool_calls during argument streaming."""

    content = ""
    tool_calls = [
        {
            "name": "read_md_file",
            "args": "{\"file_name\": \"Ani",
            "id": "call_1",
        }
    ]
    tool_call_chunks = [
        {
            "name": "read_md_file",
            "args": '{"file_name": "Ani',
            "id": "call_1",
            "index": 0,
        }
    ]


class ToolMessage:
    """Mimic LangChain ToolMessage enough for the console helper."""

    content = "tool result"
    tool_call_id = "call_1"


class AIMessage:
    """Mimic LangChain AIMessage enough for normalized output extraction."""

    content = "final response"


class FakeStreamingAgent:
    """Small fake graph that yields LangGraph-style stream events."""

    def __init__(self, events):
        """Store deterministic stream events for assertions."""
        self.events = events
        self.stream_kwargs = None

    def stream(self, *args, **kwargs):
        """Yield configured events and capture stream configuration."""
        self.stream_kwargs = kwargs
        yield from self.events


class RecursingFakeStreamingAgent(FakeStreamingAgent):
    """Fake graph that streams partial updates before hitting recursion limit."""

    def stream(self, *args, **kwargs):
        """Yield configured events before simulating recursion exhaustion."""
        self.stream_kwargs = kwargs
        yield from self.events
        raise GraphRecursionError("recursion limit reached")


class ConsoleStreamingTests(unittest.TestCase):
    """Regression coverage for streamed console block rendering."""

    def test_partial_tool_call_chunks_are_not_printed(self):
        """Partial argument chunks should not produce noisy tool blocks."""
        printed_tool_calls: set[str] = set()
        output = io.StringIO()

        with redirect_stdout(output):
            printed = stream_tool_event_after_closing_blocks(
                MessageBlockStreamer(),
                PartialToolCallChunk(),
                printed_tool_call_keys=printed_tool_calls,
            )

        self.assertFalse(printed)
        self.assertEqual(output.getvalue(), "")
        self.assertEqual(printed_tool_calls, set())

    def test_resolved_tool_calls_are_printed_once(self):
        """Resolved tool calls should be rendered once per stable key."""
        printed_tool_calls: set[str] = set()
        output = io.StringIO()

        with redirect_stdout(output):
            first_printed = stream_tool_event_after_closing_blocks(
                MessageBlockStreamer(),
                ResolvedToolCallMessage(),
                printed_tool_call_keys=printed_tool_calls,
            )
            second_printed = stream_tool_event_after_closing_blocks(
                MessageBlockStreamer(),
                ResolvedToolCallMessage(),
                printed_tool_call_keys=printed_tool_calls,
            )

        rendered = output.getvalue()
        self.assertTrue(first_printed)
        self.assertFalse(second_printed)
        self.assertEqual(rendered.count("=== tool call: read_md_file ==="), 1)
        self.assertIn("animals.md", rendered)

    def test_tool_results_are_deduplicated_by_tool_call_id(self):
        """Repeated ToolMessage events should share one result block."""
        printed_tool_results: set[str] = set()
        output = io.StringIO()

        with redirect_stdout(output):
            first_printed = stream_tool_event_after_closing_blocks(
                MessageBlockStreamer(),
                ToolMessage(),
                printed_tool_result_keys=printed_tool_results,
            )
            second_printed = stream_tool_event_after_closing_blocks(
                MessageBlockStreamer(),
                ToolMessage(),
                printed_tool_result_keys=printed_tool_results,
            )

        rendered = output.getvalue()
        self.assertTrue(first_printed)
        self.assertFalse(second_printed)
        self.assertEqual(rendered.count("=== tool result ==="), 1)
        self.assertIn("tool result", rendered)

    def test_stream_graph_skips_tool_call_chunks_and_prints_resolved_update_once(self):
        """Graph streaming should defer tool args until update events."""
        final_messages = ["final"]
        agent = FakeStreamingAgent([
            ("messages", (PartialToolCallChunk(), {})),
            ("messages", (PartialToolCallChunk(), {})),
            ("messages", (MessageChunkWithPrematureToolCall(), {})),
            ("updates", {"chat_bot": {"messages": [ResolvedToolCallMessage()]}}),
            ("updates", {"chat_bot": {"messages": [ResolvedToolCallMessage()]}}),
            ("values", {"messages": final_messages}),
        ])
        output = io.StringIO()

        with redirect_stdout(output):
            returned_messages = stream_graph_events(agent, messages=[], recursion_limit=7)

        rendered = output.getvalue()
        self.assertEqual(returned_messages, final_messages)
        self.assertEqual(rendered.count("=== preparing tool call: read_md_file ==="), 1)
        self.assertEqual(rendered.count("=== tool call: read_md_file ==="), 1)
        self.assertIn("animals.md", rendered)
        self.assertNotIn('"Ani', rendered)
        self.assertEqual(agent.stream_kwargs["stream_mode"], ["messages", "updates", "values"])
        self.assertEqual(agent.stream_kwargs["config"], {"recursion_limit": 7})

    def test_stream_graph_deduplicates_tool_results_across_messages_and_updates(self):
        """Tool results duplicated across stream modes should render once."""
        agent = FakeStreamingAgent([
            ("messages", (ToolMessage(), {})),
            ("updates", {"execute_tools": {"messages": [ToolMessage()]}}),
            ("values", {"messages": []}),
        ])
        output = io.StringIO()

        with redirect_stdout(output):
            stream_graph_events(agent, messages=[])

        rendered = output.getvalue()
        self.assertEqual(rendered.count("=== tool result ==="), 1)
        self.assertIn("tool result", rendered)

    def test_recursion_error_returns_accumulated_update_messages(self):
        """Recursion failures should preserve messages emitted before failure."""
        prior_messages = ["previous"]
        ai_message = ResolvedToolCallMessage()
        tool_message = ToolMessage()
        agent = RecursingFakeStreamingAgent([
            ("updates", {"chat_bot": {"messages": [ai_message]}}),
            ("updates", {"execute_tools": {"messages": [tool_message]}}),
        ])
        output = io.StringIO()

        with redirect_stdout(output):
            returned_messages = stream_graph_events(agent, prior_messages, recursion_limit=3)

        self.assertEqual(returned_messages[:-1], ["previous", ai_message, tool_message])
        self.assertIn("Max tool iterations reached after 3 graph steps", returned_messages[-1].content)
        self.assertIn("max tool iterations reached", output.getvalue())

    def test_console_runner_accepts_normalized_input_and_returns_output_schema(self):
        """Console runner should preserve schema metadata around streaming."""
        if importlib.util.find_spec("pydantic") is None:
            self.skipTest("pydantic is not installed in this Python environment")

        final_messages = [AIMessage()]
        agent = FakeStreamingAgent([
            ("values", {"messages": final_messages}),
        ])
        runner = ConsoleStreamingAgentRunner(agent, debug_events=True, recursion_limit=4)
        output = io.StringIO()

        with redirect_stdout(output):
            result = runner.run(
                InputSchema(
                    prompt="  hello from cli  ",
                    messages=[],
                    conversation_id="cli-conv",
                    source="cli",
                )
            )

        self.assertEqual(result.response, "final response")
        self.assertEqual(result.messages, final_messages)
        self.assertEqual(result.conversation_id, "cli-conv")
        self.assertEqual(result.metadata["source"], "cli")
        self.assertTrue(result.metadata["debug_events"])
        self.assertEqual(agent.stream_kwargs["config"], {"recursion_limit": 4})


if __name__ == "__main__":
    unittest.main()