"""LangChain tools for constrained Markdown file access under Asset/."""

from langchain_core.tools import tool
from pathlib import Path


ASSET_FOLDER = Path(__file__).parent.parent / "Asset"


def _normalize_md_file_name(file_name: str) -> str:
    """Return a safe Markdown filename or raise ValueError.

    Agent tools must not be able to escape the demo Asset folder. This helper
    accepts friendly names like ``sample`` and ``sample.md`` but rejects absolute
    paths, nested paths, traversal, empty names, and non-Markdown extensions.
    """
    candidate = (file_name or "").strip()
    if not candidate:
        raise ValueError("file_name cannot be empty")

    path = Path(candidate)
    if path.is_absolute() or ".." in path.parts or len(path.parts) != 1:
        raise ValueError("file_name must be a single file inside the Asset folder")

    if path.suffix and path.suffix.lower() != ".md":
        raise ValueError("only .md Markdown files are supported")

    safe_name = path.name if path.suffix else f"{path.name}.md"
    if safe_name in {".md", ""}:
        raise ValueError("file_name must include a base name")
    return safe_name


def _resolve_md_path(file_name: str) -> Path:
    """Resolve a user-provided Markdown filename within ASSET_FOLDER."""
    safe_name = _normalize_md_file_name(file_name)
    asset_root = ASSET_FOLDER.resolve()
    file_path = (asset_root / safe_name).resolve()

    if file_path.parent != asset_root:
        raise ValueError("resolved path escaped the Asset folder")
    return file_path


@tool
def read_md_file(file_name: str) -> str:
    """Read one Markdown file from the Asset folder.
    
    Args:
        file_name: Name of the .md file (with or without extension).
        
    Returns:
        File content with a heading, or a user-safe error message.
    """
    try:
        file_path = _resolve_md_path(file_name)
            
        if not file_path.exists():
            return f"Error: File '{file_name}' not found in Asset folder."
            
        content = file_path.read_text(encoding="utf-8")
        return f"Content of {file_path.name}:\n\n{content}"
    except Exception as e:
        return f"Error reading file: {str(e)}"


@tool
def write_md_file(file_name: str, content: str) -> str:
    """Write or update a Markdown file in the Asset folder.
    
    Args:
        file_name: Name of the .md file (with or without extension).
        content: The markdown content to write.
        
    Returns:
        Success message with file path, or error message if failed.
    """
    try:
        file_path = _resolve_md_path(file_name)
            
        # Writes are allowed to bootstrap Asset/ for fresh checkouts.
        ASSET_FOLDER.mkdir(parents=True, exist_ok=True)
        
        file_path.write_text(content, encoding="utf-8")
        return f"Successfully wrote to {file_path.name} in Asset folder."
    except Exception as e:
        return f"Error writing file: {str(e)}"


@tool
def list_md_files() -> str:
    """List all Markdown files in the Asset folder.
    
    Returns:
        A newline-separated file list, or an empty-folder message.
    """
    try:
        # Missing Asset/ is treated the same as an empty Asset/.
        md_files = sorted(ASSET_FOLDER.glob("*.md"))
        if not md_files:
            return "No Markdown files found in Asset folder."
            
        file_list = "\n".join([f.name for f in md_files])
        return f"Markdown files in Asset folder:\n{file_list}"
    except Exception as e:
        return f"Error listing files: {str(e)}"
