# ToolBlock V3 Documentation

## Project Overview

ToolBlock V3 is a local console chat agent that combines:

- **Ollama** for local language-model inference.
- **LangGraph** for agent routing between chat responses and tool execution.
- **LangChain tools** for constrained Markdown file operations inside the `Asset/` folder.
- **Pydantic schemas** for normalized runner inputs and outputs across CLI, tests, and future API integrations.

The application lets a user chat with a local model and ask it to list, read, or write Markdown files without granting broad filesystem access.

## Installation

### Requirements

- Python 3.10+
- Ollama running locally or reachable through `TOOLBLOCK_OLLAMA_BASE_URL`
- A pulled Ollama model matching `TOOLBLOCK_OLLAMA_MODEL` or the default model in `src/agent.py`

### Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Install or pull the model you want to use with Ollama:

```bash
ollama pull mdq100/qwen3.5-coder:35b
```

If you prefer a different model, configure it through the environment:

```bash
export TOOLBLOCK_OLLAMA_MODEL="llama3.2"
```

## Configuration

The agent reads runtime settings from environment variables:

| Variable | Purpose | Default |
| --- | --- | --- |
| `TOOLBLOCK_OLLAMA_MODEL` | Ollama model name/tag | `mdq100/qwen3.5-coder:35b` |
| `TOOLBLOCK_OLLAMA_BASE_URL` | Optional Ollama server URL | Ollama client default |
| `TOOLBLOCK_TEMPERATURE` | Model temperature | `0.1` |
| `TOOLBLOCK_REASONING` | Enables provider reasoning support when installed version supports it | `true` |
| `TOOLBLOCK_RECURSION_LIMIT` | LangGraph super-step limit per turn | `20` |

## Usage Examples

### Start the interactive CLI

```bash
python3 -m src.cli
```

Or run the direct script entry point:

```bash
python3 src/console_chat_agent.py
```

### Enable LangGraph event debugging

```bash
python3 -m src.cli --debug-events
```

### Example prompts

```text
List my Markdown files.
Read animals.md.
Write a file named notes.md with a short project summary.
What model are you using?
```

The file tools only operate on single `.md` filenames inside `Asset/`. Absolute paths, nested paths, path traversal, and non-Markdown extensions are rejected.

### Programmatic runner usage

```python
from src.agent import create_agent, get_agent_config
from src.runner import InputSchema, LangGraphAgentRunner

agent = create_agent(get_agent_config())
runner = LangGraphAgentRunner(agent)

output = runner.run(InputSchema(prompt="List Markdown files", source="api"))
print(output.response)
```

## API Reference

### `src.agent`

- `AgentConfig`: Immutable runtime configuration for model, temperature, Ollama URL, reasoning, and recursion limit.
- `get_agent_config() -> AgentConfig`: Builds configuration from environment variables with safe fallbacks.
- `create_agent(config: AgentConfig | None = None) -> CompiledStateGraph`: Creates the LangGraph workflow with a `chat_bot` node and a tool node.

### `src.tools`

- `read_md_file(file_name: str) -> str`: Reads a Markdown file from `Asset/` and returns content or a user-safe error.
- `write_md_file(file_name: str, content: str) -> str`: Writes Markdown content to `Asset/`, creating the folder when needed.
- `list_md_files() -> str`: Lists `.md` files in `Asset/`.

### `src.runner`

- `InputSchema`: Normalized input for one agent turn. Requires a non-empty `prompt`.
- `OutputSchema`: Normalized response containing final text, updated messages, conversation id, and metadata.
- `AgentRunner`: Abstract base interface for agent execution adapters.
- `LangGraphAgentRunner`: Non-interactive runner for APIs and tests.
- `append_user_message(messages, prompt)`: Returns a copied message history with the current user message appended.
- `extract_final_response(messages)`: Returns the last assistant-like message content.

### `src.streaming`

- `ConsoleStreamingAgentRunner`: CLI runner that streams graph events and returns normalized output.
- `stream_graph_events(agent, messages, debug_events=False, recursion_limit=20)`: Streams one graph turn and returns final message history.
- `MessageBlockStreamer`: Separates reasoning blocks from final assistant replies while handling split tags across chunks.
- `stream_tool_event(...)`: Renders resolved tool calls and tool results as distinct console blocks.

### `src.cli`

- `parse_args(argv=None)`: Parses CLI flags.
- `main(argv=None)`: Runs the interactive console loop.

## Testing

Run the test suite with:

```bash
python3 -m unittest discover -s tests -v
```

Syntax-check the source and tests with:

```bash
python3 -m compileall src tests
```

## Contribution Guidelines

- Keep domain boundaries clear:
  - Agent graph assembly belongs in `src/agent.py`.
  - Filesystem tools belong in `src/tools.py`.
  - Console rendering belongs in `src/streaming.py`.
  - Input/output normalization belongs in `src/runner.py`.
- Add or update tests for behavior changes, especially streaming de-duplication and tool path validation.
- Use docstrings for modules, classes, and functions.
- Keep comments concise and explain design intent or non-obvious constraints.
- Avoid comments that restate the code.

## License Information

No license file is currently present in this repository. Until a license is added, treat the project as private/all-rights-reserved. Add a `LICENSE` file before distributing or accepting external contributions.