# Agentic Code Wizard

A terminal coding assistant, a simple version of Claude Code. Run it in any project folder to ask questions about the code and have the agent write new code.

## Objective

- Answer questions about a codebase using semantic search over its files.
- Write and edit code, with a human approving every file write, append, or delete.
- Keep chat history per project.

## Code Structure

```
src/agentic_code_wizard/
├── main.py              # CLI entry point (REPL)
├── agent/               # LangChain agent, orchestrator, search tool
├── indexers/            # Code parsing (tree-sitter) and vector store (Chroma/Qdrant)
├── llm/                 # LLM and embedding model setup
├── tools/               # File tools: read, write, append, delete, list
├── memory/              # Chat history (SQLite checkpoints) and summarization
├── mcp_integration/     # MCP server connections
├── skills/              # Optional skill instructions loaded from the project
├── observability/       # Logging
└── config.yaml          # Models, paths, and memory settings
```

## Setup

Requirements: Python 3.12+, [Poetry](https://python-poetry.org/), and [pipx](https://pipx.pypa.io/).

```bash
git clone <repo-url>
cd agentic_code_wizard
pipx install .
```

Set your API key in the environment:

```bash
OPENAI_API_KEY=your_key_here
```

## Run

From any project folder:

```bash
cd /path/to/your/project
agentic_code_wizard
```

The agent indexes and stores history for the folder you run it from.

Commands in the prompt:

- `/ask <question>`: ask about the code or request changes.
- `/show_semantic_index`: list the indexed code chunks.
- `/exit`: quit.

When the agent wants to write, append, or delete a file, it asks you to `approve` or `reject` first.
