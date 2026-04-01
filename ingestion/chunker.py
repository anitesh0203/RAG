from pathlib import Path
from tree_sitter_languages import get_language, get_parser
import re

# ── tree-sitter setup ───────────────────────────────────
JAVA_LANGUAGE = get_language("java")
JAVA_PARSER   = get_parser("java")

# Node types in Java's grammar we want as individual chunks
JAVA_CHUNK_TYPES = {
    "class_declaration",
    "interface_declaration",
    "enum_declaration",
    "method_declaration",
    "constructor_declaration",
}

# Minimum content size — skip tiny auto-generated getters/setters
MIN_CHUNK_CHARS = 60


# ── Java chunker ────────────────────────────────────────
def chunk_java(source: str, filepath: str) -> list[dict]:
    """
    Parse a Java source file with tree-sitter.
    Extract classes, interfaces, enums, methods, constructors.
    Each becomes one chunk with full metadata.
    """
    source_bytes = source.encode("utf-8")
    tree = JAVA_PARSER.parse(source_bytes)

    chunks = []
    _walk_tree(tree.root_node, source_bytes, filepath, chunks, depth=0)
    return chunks


def _walk_tree(node, source_bytes: bytes, filepath: str, chunks: list, depth: int):
    """
    Recursively walk the AST.
    Extract target node types, skip going deeper into ones we already captured.
    """
    if node.type in JAVA_CHUNK_TYPES:
        content = source_bytes[node.start_byte:node.end_byte].decode("utf-8", errors="ignore")

        # Skip tiny nodes — likely boilerplate getters/setters
        if len(content) < MIN_CHUNK_CHARS:
            return

        # Extract the name (class name, method name etc.)
        name = _extract_name(node, source_bytes)

        chunks.append({
            "content": content,
            "metadata": {
                "type":       node.type,
                "name":       name,
                "file":       filepath,
                "start_line": node.start_point[0] + 1,  # tree-sitter is 0-indexed
                "end_line":   node.end_point[0] + 1,
                "language":   "java",
            }
        })

        # Don't recurse deeper into a class we just captured —
        # its methods will be captured as sibling chunks, not nested
        if node.type == "class_declaration":
            # Still recurse to get methods inside this class
            for child in node.children:
                _walk_tree(child, source_bytes, filepath, chunks, depth + 1)
        return

    # Not a target node — keep walking down
    for child in node.children:
        _walk_tree(child, source_bytes, filepath, chunks, depth + 1)


def _extract_name(node, source_bytes: bytes) -> str:
    """
    Pull the identifier name out of a node.
    e.g. for a method_declaration, find its 'identifier' child.
    """
    for child in node.children:
        if child.type == "identifier":
            return source_bytes[child.start_byte:child.end_byte].decode("utf-8")
    return "unknown"


# ── Markdown chunker ────────────────────────────────────
def chunk_markdown(source: str, filepath: str) -> list[dict]:
    """
    Split markdown on H1/H2 headings.
    Each section becomes one chunk.
    """
    pattern = r"(?=^#{1,2} )"
    sections = re.split(pattern, source, flags=re.MULTILINE)
    chunks = []

    for section in sections:
        section = section.strip()
        if not section:
            continue
        heading = section.splitlines()[0].strip()
        chunks.append({
            "content": section,
            "metadata": {
                "type":     "markdown_section",
                "name":     heading,
                "file":     filepath,
                "language": "markdown",
            }
        })
    return chunks


# ── Plain text fallback ─────────────────────────────────
def chunk_plaintext(source: str, filepath: str, chunk_size: int = 500) -> list[dict]:
    """
    Naive token-window chunking for .properties, .xml, .gradle etc.
    Splits by lines into chunks of ~chunk_size characters.
    """
    lines = source.splitlines()
    chunks, current, start_line = [], [], 1

    for i, line in enumerate(lines, 1):
        current.append(line)
        if sum(len(l) for l in current) >= chunk_size:
            chunks.append({
                "content": "\n".join(current),
                "metadata": {
                    "type":       "text_block",
                    "name":       Path(filepath).name,
                    "file":       filepath,
                    "start_line": start_line,
                    "end_line":   i,
                    "language":   "plaintext",
                }
            })
            current = []
            start_line = i + 1

    # Flush any remaining lines
    if current:
        chunks.append({
            "content": "\n".join(current),
            "metadata": {
                "type":       "text_block",
                "name":       Path(filepath).name,
                "file":       filepath,
                "start_line": start_line,
                "end_line":   len(lines),
                "language":   "plaintext",
            }
        })
    return chunks


# ── Dispatcher ──────────────────────────────────────────
def chunk_file(content: str, file_info: dict) -> list[dict]:
    """
    Route a file to the right chunker based on its extension.
    file_info comes directly from cloner.walk_files().
    """
    ext = file_info["extension"]
    filepath = file_info["relative_path"]

    if ext == ".java":
        return chunk_java(content, filepath)
    elif ext == ".md":
        return chunk_markdown(content, filepath)
    else:
        # .xml, .properties, .gradle, .txt
        return chunk_plaintext(content, filepath)


# ── Quick test ──────────────────────────────────────────
if __name__ == "__main__":
    from pathlib import Path
    from cloner import walk_files

    repo_path = Path(r"C:\Users\anite\Documents\RepoPolice\repo\spring-petclinic")
    files = walk_files(repo_path)

    all_chunks = []
    for file_info in files:
        try:
            content = Path(file_info["path"]).read_text(errors="ignore")
            chunks = chunk_file(content, file_info)
            all_chunks.extend(chunks)
        except Exception as e:
            print(f"Skipping {file_info['relative_path']}: {e}")

    print(f"\nTotal chunks: {len(all_chunks)}")
    print("\nSample chunk:")
    sample = all_chunks[0]
    print(f"  Type : {sample['metadata']['type']}")
    print(f"  Name : {sample['metadata']['name']}")
    print(f"  File : {sample['metadata']['file']}")
    print(f"  Lines: {sample['metadata'].get('start_line')} → {sample['metadata'].get('end_line')}")
    print(f"  Preview: {sample['content'][:120]}...")
        