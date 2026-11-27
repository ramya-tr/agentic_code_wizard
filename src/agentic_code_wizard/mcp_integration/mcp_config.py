import os
import re
import json
import shutil
import sys
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

_CONFIG_PATH = Path(__file__).parent.parent.parent.parent / "agentic_code_wizard_mcp_server.json"


def load_mcp_configs() -> dict:
    """Return MCP server configs with environment variables and commands resolved.


    CWD is injected at load time so ${CWD} in the config always resolves to the
    directory where claude was launched — not the package install location.
    """
    os.environ.setdefault("CWD", str(Path.cwd()))
    raw = json.loads(_CONFIG_PATH.read_text())

    def replace_vars(obj):

        if isinstance(obj, dict):
            return {k: replace_vars(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [replace_vars(v) for v in obj]
        elif isinstance(obj, str):
            return re.sub(r"\$\{(\w+)\}", lambda m: os.getenv(m.group(1), ""), obj)
        return obj

    resolved = replace_vars(raw)
    configs = resolved.get("mcp_servers", {})

    return configs
