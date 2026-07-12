"""Direct script entry point that delegates to the packaged CLI."""

import os
import sys

# Direct script execution needs the repository root on the import path.
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.cli import main  # noqa: E402  (import must follow sys.path bootstrap)

if __name__ == "__main__":
    main()