"""Interactive CLI wiring for the console chat agent."""

from __future__ import annotations

import argparse
import sys

from .agent import create_agent, get_agent_config
from .runner import InputSchema
from .streaming import ANSI, ConsoleStreamingAgentRunner, colorize


BANNER_ART = r"""
████████╗ ██████╗  ██████╗ ██╗     ██████╗ ██╗      ██████╗  ██████╗██╗  ██╗
╚══██╔══╝██╔═══██╗██╔═══██╗██║     ██╔══██╗██║     ██╔═══██╗██╔════╝██║ ██╔╝
   ██║   ██║   ██║██║   ██║██║     ██████╔╝██║     ██║   ██║██║     █████╔╝
   ██║   ██║   ██║██║   ██║██║     ██╔══██╗██║     ██║   ██║██║     ██╔═██╗
   ██║   ╚██████╔╝╚██████╔╝███████╗██████╔╝███████╗╚██████╔╝╚██████╗██║  ██╗
   ╚═╝    ╚═════╝  ╚═════╝ ╚══════╝╚═════╝ ╚══════╝ ╚═════╝  ╚═════╝╚═╝  ╚═╝
""".strip("\n")

BANNER_WIDTH = 84


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse console flags for the interactive chat agent."""
    parser = argparse.ArgumentParser(description="Console chat agent with Ollama + LangGraph tools.")
    parser.add_argument(
        "--debug-events",
        action="store_true",
        help="Print LangGraph node/update events while chatting.",
    )
    return parser.parse_args(argv)


def _print_banner(config) -> None:
    """Print the startup banner with the resolved runtime configuration."""
    print(colorize("separator", "=" * BANNER_WIDTH))
    for line in BANNER_ART.splitlines():
        print(colorize("system_header", line))
    print(colorize("system_text", "Local Ollama + LangGraph agent for Markdown file tools"))
    print(colorize("separator", "=" * BANNER_WIDTH))
    print(colorize("system_text", f"Model: {config.model}"))
    print(colorize("system_text", f"Temperature: {config.temperature}"))
    print(colorize("system_text", f"Reasoning enabled: {config.reasoning}"))
    print(colorize("system_text", f"Graph recursion limit: {config.recursion_limit}"))
    if config.base_url:
        print(colorize("system_text", f"Ollama base URL: {config.base_url}"))
    print(colorize("system_text", "Tools available:"))
    print(colorize("tool_call_content", "  - read_md_file: Read Markdown files from Asset folder"))
    print(colorize("tool_call_content", "  - write_md_file: Write/Update Markdown files in Asset folder"))
    print(colorize("tool_call_content", "  - list_md_files: List all .md files in Asset folder"))
    print(colorize("system_text", "\nType 'exit' or 'quit' to stop the agent."))
    print(colorize("separator", "-" * BANNER_WIDTH))


def main(argv: list[str] | None = None):
    """Run the interactive chat loop until the user exits."""
    args = parse_args(argv)
    config = get_agent_config()

    _print_banner(config)

    try:
        agent = create_agent(config)
    except Exception as e:
        print(colorize("error", f"\n=== error ===\nError initializing agent: {e}"))
        print(colorize("system_text", "Make sure Ollama is running and a model (e.g., llama3.2) is installed."))
        sys.exit(1)

    runner = ConsoleStreamingAgentRunner(
        agent,
        debug_events=args.debug_events,
        recursion_limit=config.recursion_limit,
    )

    # Preserve BaseMessage history so tool context survives across turns.
    messages = []

    while True:
        try:
            user_input = input(f"{ANSI['user_prompt']}\nYou: ").strip()
            print(ANSI["reset"], end="")

            if user_input.lower() in ("exit", "quit"):
                print(colorize("success", "Goodbye!"))
                break

            if not user_input:
                continue

            output = runner.run(
                InputSchema(
                    prompt=user_input,
                    messages=messages,
                    source="cli",
                )
            )
            messages = output.messages

        except KeyboardInterrupt:
            print(colorize("success", "\n\nGoodbye!"))
            break
        except EOFError:
            print(colorize("success", "\n\nGoodbye!"))
            break


if __name__ == "__main__":
    main()