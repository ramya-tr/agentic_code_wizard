"""Recursively parse source files into Tree-sitter concrete syntax trees."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from tree_sitter_languages import get_parser

# The language name here is the grammar name expected by tree-sitter-languages.
LANGUAGE_EXTENSION: dict[str, str] = {
    ".c": "c",
    ".h": "c",
    ".cc": "cpp",
    ".cpp": "cpp",
    ".cxx": "cpp",
    ".hh": "cpp",
    ".hpp": "cpp",
    ".hxx": "cpp",
    ".cs": "c_sharp",
    ".css": "css",
    ".go": "go",
    ".html": "html",
    ".htm": "html",
    ".java": "java",
    ".js": "javascript",
    ".jsx": "javascript",
    ".json": "json",
    ".php": "php",
    ".py": "python",
    ".pyi": "python",
    ".rb": "ruby",
    ".rs": "rust",
    ".sh": "bash",
    ".bash": "bash",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".yml": "yaml",
    ".yaml": "yaml",
}

# Text/config files have no meaningful AST — we chunk them by line count instead.
TEXT_EXTENSIONS = {".md", ".txt", ".yaml", ".yml", ".json", ".toml"}
ALL_EXTENSIONS = set(LANGUAGE_EXTENSION.keys()) | TEXT_EXTENSIONS

IGNORED_DIRECTORIES = {
    ".git", ".hg", ".svn", ".venv", "venv", "node_modules",
    "__pycache__", ".mypy_cache", ".pytest_cache", "dist", "build",
}


def get_all_files_in_path(repo_path):
    files = [
        path for path in Path(repo_path).rglob("*")
        if Path(path).suffix.lower() in ALL_EXTENSIONS and
           not any(part in IGNORED_DIRECTORIES for part in path.parts)
    ]

    # print(f"Found {len(files)} files in {repo_path}")
    return files


def parse_file(file_path: Path) -> list[ParsedChunk]:
    ext = Path(file_path).suffix.lower()
    if ext in TEXT_EXTENSIONS:
        return parse_text_file_with_semantic_chunking(file_path)
    elif ext in LANGUAGE_EXTENSION:
        return parse_code_file_with_treesitter(file_path)
    else:
        raise ValueError(f"Empty file: {file_path}")


# Sliding window settings for text files and AST fallback.
# CHUNK_OVERLAP ensures context isn't lost at chunk boundaries.
CHUNK_SIZE = 50
CHUNK_OVERLAP = 10


def parse_text_file_with_semantic_chunking(file_path: Path) -> list[ParsedChunk]:
    """
    Split lines into overlapping fixed-size chunks.Used for text files.
    """
    lines = Path(file_path).read_text(encoding="utf-8").splitlines(keepends=True)
    if not lines:
        return []

    chunks: list[ParsedChunk] = []
    step = CHUNK_SIZE - CHUNK_OVERLAP
    for start in range(0, len(lines), step):
        end = min(start + CHUNK_SIZE, len(lines))
        chunks.append(
            ParsedChunk(
                name=f"{file_path.stem}_chunk_{len(chunks) + 1}",
                type="text",
                content="".join(lines[start:end]).strip(),
                source=str(Path(file_path).resolve()),
                start_line=start + 1,
                end_line=end,
            )
        )
    # print(f"Parsed {len(chunks)} chunks from {file_path}")
    return chunks


# Tree-sitter node type names that correspond to a named, indexable block.
# These are consistent across languages — tree-sitter uses the same names where possible.
BLOCK_NODE_TYPES = {
    "function_definition", "function_declaration", "method_definition",
    "arrow_function", "class_definition", "class_declaration",
    "method_declaration", "constructor_declaration", "interface_declaration",
    "function_item",  # Rust uses this instead of function_definition
    "func_declaration",  # Go
}


@dataclass
class ParsedChunk:
    name: str
    type: str  # "function" | "class" | "block"
    content: str
    source: str  # absolute path to the file
    start_line: int
    end_line: int


def parse_code_file_with_treesitter(file_path: Path) -> list[ParsedChunk]:
    """Parse source with the appropriate tree-sitter grammar and extract named blocks."""
    extension = Path(file_path).suffix.lower()
    language = LANGUAGE_EXTENSION.get(extension)

    if not language:
        raise ValueError(f"Unsupported file type: {extension}")

    source = Path(file_path).read_text(encoding="utf-8", errors="ignore")

    tree = get_parser(language).parse(source.encode())

    chunks: list[ParsedChunk] = []
    visit(source, tree.root_node, chunks, file_path)
    if not chunks:
        return parse_text_file_with_semantic_chunking(file_path)
    return chunks


def visit(source, node, chunks, file_path) -> None:
    if node.type in BLOCK_NODE_TYPES:
        chunks.append(
            ParsedChunk(
                name=node_name(source, node),
                type=block_kind(node.type),
                content=source[node.start_byte:node.end_byte].strip(),
                source=str(Path(file_path).resolve()),
                start_line=node.start_point[0] + 1,
                end_line=node.end_point[0] + 1,
            )
        )
        return

    for child in node.children:
        visit(source, child, chunks, file_path)


def node_name(source, node) -> str:
    """Find the identifier child of a block node and return its text as the chunk name."""
    for child in node.children:
        if child.type in ("identifier", "name", "property_identifier"):
            return source[child.start_byte:child.end_byte]
    return node.type  # fallback to node type if no name found


def block_kind(node_type: str) -> str:
    if "class" in node_type or "interface" in node_type:
        return "class"
    if "function" in node_type or "method" in node_type or "constructor" in node_type:
        return "function"
    return "block"
