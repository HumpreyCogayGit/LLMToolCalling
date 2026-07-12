# ToolBlock V3 Architecture

## High-Level System Design

ToolBlock V3 is a local-first chat agent with a narrow tool surface for Markdown file management.

```mermaid
flowchart TD
    User[User Terminal] --> CLI[src.cli]
    CLI --> StreamingRunner[src.streaming.ConsoleStreamingAgentRunner]
    StreamingRunner --> Graph[LangGraph CompiledStateGraph]
    Graph --> ChatBot[chat_bot node]
    ChatBot --> Ollama[ChatOllama local model]
    ChatBot --> Condition{tools_condition}
    Condition -->|tool_calls| ToolNode[LangGraph ToolNode]
    Condition -->|no tool_calls| Final[Final assistant reply]
    ToolNode --> Tools[src.tools Markdown tools]
    Tools --> Asset[Asset/*.md]
    ToolNode --> ChatBot
```

The graph loops between the chat node and tool node until the model returns a final response or the configured LangGraph recursion limit is reached.

## Module and Package Structure

```text
ToolBlock_V3/
├── Asset/                         # Markdown files exposed to the agent tools
├── docs/
│   └── skill_project_documentation.md
├── src/
│   ├── __init__.py                # Package marker and package summary
│   ├── agent.py                   # Ollama config, system prompt, LangGraph workflow
│   ├── cli.py                     # Interactive CLI argument parsing and loop
│   ├── console_chat_agent.py      # Direct script bootstrap for src.cli
│   ├── runner.py                  # Normalized input/output schemas and non-streaming runner
│   ├── streaming.py               # Console event rendering and streaming runner
│   └── tools.py                   # Constrained Markdown file tools
├── tests/
│   ├── test_console_streaming.py  # Streaming/rendering regression tests
│   └── test_runner.py             # Runner schema and invocation tests
├── requirements.txt
├── documentation.md
└── architecture.md
```

## Core Components

### Agent Graph (`src/agent.py`)

- Reads runtime configuration from environment variables.
- Builds the system prompt from bound tool metadata so the prompt stays aligned with available tools.
- Creates a `StateGraph` with:
  - `chat_bot`: invokes `ChatOllama`, strips literal reasoning tags from persisted assistant content, and preserves tool calls for routing.
  - `tools`: a LangGraph `ToolNode` that executes Markdown tools and converts errors into tool messages.
- Uses `tools_condition` to route tool calls automatically.

### Markdown Tools (`src/tools.py`)

The tool layer intentionally exposes only three file operations:

- `list_md_files`
- `read_md_file`
- `write_md_file`

Filename normalization rejects absolute paths, nested paths, traversal, empty names, and non-Markdown extensions. This keeps the agent scoped to `Asset/*.md`.

### Runner Layer (`src/runner.py`)

The runner layer decouples caller shape from graph execution:

- `InputSchema` validates prompts and copies message history defensively.
- `OutputSchema` returns final text, updated history, conversation id, and metadata.
- `LangGraphAgentRunner` supports non-interactive callers such as APIs and automated harnesses.

### Console Streaming (`src/streaming.py`)

Console streaming separates output into readable blocks:

- reasoning/thinking stream
- final assistant reply
- tool call
- tool result
- graph debug events

The renderer de-duplicates tool events that can appear across multiple LangGraph stream modes. It also avoids printing partial tool-call argument chunks, which prevents noisy output while the provider is still streaming JSON.

### CLI (`src/cli.py` and `src/console_chat_agent.py`)

The CLI layer remains thin:

- Parses `--debug-events`.
- Prints resolved runtime configuration.
- Maintains conversation history across turns.
- Delegates graph execution and rendering to `ConsoleStreamingAgentRunner`.

## Data Flow

### One interactive turn

```mermaid
sequenceDiagram
    participant U as User
    participant CLI as CLI Loop
    participant R as ConsoleStreamingAgentRunner
    participant G as LangGraph
    participant L as ChatOllama
    participant T as ToolNode / Markdown Tools

    U->>CLI: Prompt
    CLI->>R: InputSchema(prompt, messages)
    R->>G: stream({messages}, recursion_limit)
    G->>L: chat_bot invokes model
    alt model emits tool_calls
        G->>T: execute requested tool
        T-->>G: ToolMessage result
        G->>L: continue with tool result
    else final answer
        L-->>G: AIMessage content
    end
    G-->>R: final message history
    R-->>CLI: OutputSchema(response, messages, metadata)
    CLI-->>U: Rendered console blocks
```

## Key Dependencies and External Integrations

| Dependency | Role |
| --- | --- |
| `langgraph` | Agent state graph, routing, recursion protection, tool node integration |
| `langchain-ollama` | `ChatOllama` model wrapper and tool binding |
| `ollama` | Local model runtime/client dependency |
| `pydantic` | Input/output schemas and validation |
| Local filesystem | Constrained Markdown storage in `Asset/` |

External network access is not required when Ollama and the configured model are available locally. If `TOOLBLOCK_OLLAMA_BASE_URL` points to a remote Ollama server, prompts and tool outputs are sent to that server.

## Scalability and Performance Considerations

- The CLI is single-user and single-process by design.
- The graph recursion limit prevents runaway tool loops; tune `TOOLBLOCK_RECURSION_LIMIT` when adding tools that require more cycles.
- File operations are synchronous and intended for small Markdown files.
- Streaming improves perceived latency by rendering tokens and tool events as they arrive.
- Future API deployments should instantiate runners per request or manage conversation state outside the runner.

## Security and Compliance Notes

- Tool access is restricted to `Asset/*.md` through filename normalization and resolved-path checks.
- Tool functions return user-safe error strings rather than raising raw exceptions through the graph.
- The agent strips literal `<think>`/`<thinking>` blocks from persisted assistant content so hidden reasoning is not carried into future turns.
- Do not point `TOOLBLOCK_OLLAMA_BASE_URL` at an untrusted server when prompts or Markdown files may contain sensitive data.
- No authentication, audit logging, or compliance controls are implemented in the CLI. Add those controls before exposing the runner through a shared API.

## Extension Points

- Add new tools in `src/tools.py`, then bind them in `src/agent.py`.
- Add runner adapters by subclassing `AgentRunner` in `src/runner.py`.
- Add web or API interfaces by reusing `InputSchema`, `OutputSchema`, and `LangGraphAgentRunner`.
- Add richer telemetry by extending the metadata returned from runner implementations.