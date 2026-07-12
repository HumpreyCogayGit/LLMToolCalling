"""Tests for the normalized agent runner interface."""

import importlib.util
import unittest

if importlib.util.find_spec("pydantic") is None:
    raise unittest.SkipTest("pydantic is not installed in this Python environment")

from pydantic import ValidationError

from src.runner import InputSchema, LangGraphAgentRunner


class FakeAIMessage:
    """Assistant-like message that avoids requiring LangChain constructors in tests."""

    content = "agent response"


FakeAIMessage.__name__ = "AIMessage"


class FakeGraphAgent:
    """Fake compiled graph that records invoke arguments."""

    def __init__(self):
        """Initialize captured invocation state."""
        self.invoke_args = None

    def invoke(self, *args, **kwargs):
        """Record invocation data and return an assistant-like message."""
        self.invoke_args = (args, kwargs)
        return {"messages": [*args[0]["messages"], FakeAIMessage()]}


class RunnerSchemaTests(unittest.TestCase):
    """Validate normalized runner inputs and outputs."""

    def test_input_schema_trims_prompt_and_copies_messages(self):
        """Prompts are trimmed and input histories are copied defensively."""
        prior_messages = ["previous"]

        schema = InputSchema(prompt="  hello  ", messages=prior_messages, source="test")

        self.assertEqual(schema.prompt, "hello")
        self.assertEqual(schema.messages, ["previous"])
        self.assertIsNot(schema.messages, prior_messages)
        self.assertEqual(schema.source, "test")

    def test_input_schema_rejects_empty_prompt(self):
        """Whitespace-only prompts should fail validation."""
        with self.assertRaises(ValidationError):
            InputSchema(prompt="   ")

    def test_runner_normalizes_mapping_invokes_graph_and_returns_output_schema(self):
        """Mappings should invoke the graph and return normalized output."""
        graph = FakeGraphAgent()
        runner = LangGraphAgentRunner(graph, recursion_limit=9)

        output = runner.run({"prompt": "hello", "conversation_id": "conv-1", "source": "test"})

        invoke_args, invoke_kwargs = graph.invoke_args
        self.assertEqual(invoke_kwargs["config"], {"recursion_limit": 9})
        self.assertEqual(invoke_args[0]["messages"][0].content, "hello")
        self.assertEqual(output.response, "agent response")
        self.assertEqual(output.conversation_id, "conv-1")
        self.assertEqual(output.metadata["recursion_limit"], 9)


if __name__ == "__main__":
    unittest.main()