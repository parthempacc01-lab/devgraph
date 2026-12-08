"""Multi-language code extractors (Python, TypeScript/JavaScript, Go, Java, Rust)."""

from __future__ import annotations

import logging
import posixpath
import re
from pathlib import Path
from typing import Iterable

from devgraph.ingestion.ast_parser import (
    DEFAULT_IGNORE_DIRS,
    ParsedFile,
    PythonASTExtractor,
    compute_sha256,
)
from devgraph.models import CodeNode, NodeType, make_node_id

logger = logging.getLogger(__name__)

LANGUAGE_BY_EXT: dict[str, str] = {
    ".py": "python",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".go": "go",
    ".java": "java",
    ".rs": "rust",
}

SUPPORTED_EXTENSIONS: tuple[str, ...] = tuple(LANGUAGE_BY_EXT.keys())

_CALL_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*)\s*\(")
_CALL_KEYWORDS = {
    "if", "for", "while", "switch", "catch", "return", "sizeof", "typeof",
    "new", "await", "async", "throw", "function", "func", "fn", "class",
    "struct", "interface", "enum", "match", "else", "elif", "when", "print",
    "println", "fmt", "len", "make", "append", "cap", "copy", "delete",
    "panic", "recover", "require", "import", "export", "super", "this",
}


def _strip_comments_and_strings(text: str) -> str:
    """Replace string literals and comments with spaces while preserving line structure."""
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        # Line comment //
        if ch == "/" and nxt == "/":
            while i < n and text[i] != "\n":
                out.append(" ")
                i += 1
            continue
        # Block comment /* ... */
        if ch == "/" and nxt == "*":
            out.extend([" ", " "])
            i += 2
            while i < n - 1 and not (text[i] == "*" and text[i + 1] == "/"):
                out.append("\n" if text[i] == "\n" else " ")
                i += 1
            if i < n - 1:
                out.extend([" ", " "])
                i += 2
            continue
        # String literals ", ', `
        if ch in ('"', "'", "`"):
            quote = ch
            out.append(" ")
            i += 1
            while i < n:
                if text[i] == "\\":
                    out.extend([" ", " "])
                    i += 2
                    continue
                if text[i] == quote:
                    out.append(" ")
                    i += 1
                    break
                out.append("\n" if text[i] == "\n" else " ")
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _find_matching_brace(masked: str, open_pos: int) -> int:
    """Return index of matching '}' for '{' at open_pos, or len(masked)-1 if unclosed."""
    depth = 0
    n = len(masked)
    for idx in range(open_pos, n):
        ch = masked[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return idx
    return max(open_pos, n - 1)


def _line_of(text: str, pos: int) -> int:
    return text.count("\n", 0, max(0, pos)) + 1


def _extract_preceding_doc(lines: list[str], start_line: int) -> str | None:
    """Extract JSDoc/Javadoc (/** ... */) or contiguous /// or // doc comments above start_line."""
    idx = start_line - 2
    if idx < 0:
        return None
    collected: list[str] = []
    if lines[idx].strip().endswith("*/"):
        while idx >= 0:
            line = lines[idx].strip()
            collected.append(line)
            if line.startswith("/**") or line.startswith("/*"):
                break
            idx -= 1
        collected.reverse()
        cleaned = [
            re.sub(r"^/\*\*?|\*/$|^\*\s?", "", line).strip()
            for line in collected
        ]
        doc = " ".join(c for c in cleaned if c)
        return doc or None

    while idx >= 0 and (lines[idx].strip().startswith("///") or lines[idx].strip().startswith("//")):
        cleaned_line = re.sub(r"^///?\s?", "", lines[idx].strip())
        collected.append(cleaned_line)
        idx -= 1
    if collected:
        collected.reverse()
        return " ".join(c for c in collected if c) or None
    return None


def _extract_calls_from_snippet(masked_snippet: str) -> list[str]:
    calls: list[str] = []
    for m in _CALL_RE.finditer(masked_snippet):
        expr = m.group(1)
        head = expr.split(".")[0]
        if expr == head and head in _CALL_KEYWORDS:
            continue
        if head in ("if", "for", "while", "switch", "catch", "return", "sizeof", "typeof", "new", "await", "async", "throw", "function", "func", "fn", "class", "struct", "interface", "enum", "match", "else", "elif", "when", "require", "import", "export"):
            continue
        if expr not in calls:
            calls.append(expr)
    return calls


def _resolve_ts_relative_module(rel_path: str, spec: str) -> str:
    if not spec.startswith("."):
        return spec
    base_dir = posixpath.dirname(rel_path)
    joined = posixpath.normpath(posixpath.join(base_dir, spec))
    for ext in (".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs"):
        if joined.endswith(ext):
            joined = joined[: -len(ext)]
            break
    if joined.endswith("/index"):
        joined = joined[: -len("/index")]
    return joined.replace("/", ".")


def _path_to_dotted_module(rel_path: str) -> str:
    norm = rel_path.replace("\\", "/")
    for ext in SUPPORTED_EXTENSIONS:
        if norm.endswith(ext):
            norm = norm[: -len(ext)]
            break
    if norm.endswith("/index"):
        norm = norm[: -len("/index")]
    elif norm == "index":
        return ""
    return norm.replace("/", ".")


class _BraceLanguageExtractor:
    """Structural parser for TypeScript, JavaScript, Go, Java, and Rust."""

    TS_IMPORT_RE = re.compile(
        r"""import\s+(?:(?:\*\s+as\s+(\w+))|(?:\{([^}]+)\})|(\w+))?\s*(?:,\s*(?:\{([^}]+)\}))?\s*from\s+['"]([^'"]+)['"]""",
        re.MULTILINE,
    )
    TS_REQUIRE_RE = re.compile(r"""(?:const|let|var)\s+(\w+)\s*=\s*require\(\s*['"]([^'"]+)['"]\s*\)""")
    TS_CLASS_RE = re.compile(
        r"""(?:^|\n)[ \t]*(?:export\s+(?:default\s+)?)?(?:abstract\s+)?(class|interface)\s+(\w+)(?:\s*<[^>]+>)?(?:\s+extends\s+([\w.,\s<>]+?))?(?:\s+implements\s+([\w.,\s<>]+?))?\s*\{""",
    )
    TS_FUNC_RE = re.compile(
        r"""(?:^|\n)[ \t]*(?:export\s+(?:default\s+)?)?(?:async\s+)?function\s+(\w+)\s*(?:<[^>]+>)?\s*\(([^)]*)\)[^{;\n]*\{""",
    )
    TS_ARROW_RE = re.compile(
        r"""(?:^|\n)[ \t]*(?:export\s+)?(?:const|let|var)\s+(\w+)\s*(?::[^=]+)?=\s*(?:async\s+)?\(([^)]*)\)\s*(?::[^=>{]+)?=>\s*\{""",
    )
    TS_METHOD_RE = re.compile(
        r"""(?:^|\n)[ \t]*(?:(?:public|private|protected|static|readonly|async|override|get|set)\s+)*(\w+)\s*(?:<[^>]+>)?\s*\(([^)]*)\)\s*(?::[^{;\n]+)?\{""",
    )

    GO_PKG_RE = re.compile(r"""^\s*package\s+(\w+)""", re.MULTILINE)
    GO_IMPORT_SINGLE_RE = re.compile(r"""^\s*import\s+(?:(\w+)\s+)?"([^"]+)" """, re.MULTILINE | re.VERBOSE)
    GO_IMPORT_BLOCK_RE = re.compile(r"""import\s*\((.*?)\)""", re.DOTALL)
    GO_TYPE_RE = re.compile(r"""(?:^|\n)[ \t]*type\s+(\w+)\s+(struct|interface)\s*\{""")
    GO_FUNC_RE = re.compile(
        r"""(?:^|\n)[ \t]*func\s+(?:\((\w+)\s+\*?(\w+)\)\s+)?(\w+)\s*(?:\[[^\]]+\])?\s*\(([^)]*)\)[^{]*\{""",
    )

    JAVA_PKG_RE = re.compile(r"""^\s*package\s+([\w.]+)\s*;""", re.MULTILINE)
    JAVA_IMPORT_RE = re.compile(r"""^\s*import\s+(?:static\s+)?([\w.]+(?:\.\*)?)\s*;""", re.MULTILINE)
    JAVA_CLASS_RE = re.compile(
        r"""(?:^|\n)[ \t]*(?:(?:public|protected|private|abstract|final|static)\s+)*(class|interface|enum|record)\s+(\w+)(?:\s*<[^>]+>)?(?:\s+extends\s+([\w.,\s<>]+?))?(?:\s+implements\s+([\w.,\s<>]+?))?\s*\{""",
    )
    JAVA_METHOD_RE = re.compile(
        r"""(?:^|\n)[ \t]*(?:(?:public|protected|private|static|final|synchronized|abstract|native|default)\s+)+(?:<[^>]+>\s+)?([\w.<>\[\]]+)\s+(\w+)\s*\(([^)]*)\)(?:\s+throws\s+[\w.,\s]+)?\s*\{""",
    )

    RUST_USE_RE = re.compile(r"""^\s*(?:pub\s+)?use\s+([^;]+);""", re.MULTILINE)
    RUST_TYPE_RE = re.compile(r"""(?:^|\n)[ \t]*(?:pub(?:\([^)]+\))?\s+)?(struct|enum|trait)\s+(\w+)(?:<[^>]+>)?[^{;]*\{""")
    RUST_IMPL_RE = re.compile(
        r"""(?:^|\n)[ \t]*impl(?:<[^>]+>)?\s+(?:(\w+)(?:<[^>]+>)?\s+for\s+)?(\w+)(?:<[^>]+>)?[^{]*\{""",
    )
    RUST_FN_RE = re.compile(
        r"""(?:^|\n)[ \t]*(?:pub(?:\([^)]+\))?\s+)?(?:async\s+)?(?:unsafe\s+)?fn\s+(\w+)(?:<[^>]+>)?\s*\(([^)]*)\)[^{;]*\{""",
    )

    def parse_source(
        self,
        source_bytes: bytes,
        rel_path: str,
        language: str,
        repo_id: str = "default",
    ) -> ParsedFile:
        file_hash = compute_sha256(source_bytes)
        text = source_bytes.decode("utf-8", errors="replace")
        lines = text.splitlines()
        masked = _strip_comments_and_strings(text)
        module_name = _path_to_dotted_module(rel_path)

        import_map: dict[str, str] = {}
        raw_imports: list[str] = []
        nodes: list[CodeNode] = []

        if language in ("typescript", "javascript"):
            self._parse_ts_js(
                text, masked, lines, rel_path, module_name, file_hash, language, repo_id,
                nodes, import_map, raw_imports,
            )
        elif language == "go":
            module_name = self._parse_go(
                text, masked, lines, rel_path, module_name, file_hash, repo_id,
                nodes, import_map, raw_imports,
            )
        elif language == "java":
            module_name = self._parse_java(
                text, masked, lines, rel_path, module_name, file_hash, repo_id,
                nodes, import_map, raw_imports,
            )
        elif language == "rust":
            self._parse_rust(
                text, masked, lines, rel_path, module_name, file_hash, repo_id,
                nodes, import_map, raw_imports,
            )

        mod_node = CodeNode(
            node_id=make_node_id(repo_id, "mod", rel_path),
            repo_id=repo_id,
            node_type=NodeType.MODULE,
            symbol_name=module_name or Path(rel_path).stem,
            qualified_name=module_name or rel_path,
            file_path=rel_path,
            start_line=1,
            end_line=max(1, len(lines)),
            parent_symbol=None,
            docstring=_extract_preceding_doc(lines, 2) if lines else None,
            code_text=text,
            file_hash=file_hash,
            language=language,
            imports=sorted(set(raw_imports)),
        )
        all_nodes = [mod_node, *nodes]
        return ParsedFile(
            file_path=rel_path,
            module_name=module_name,
            file_hash=file_hash,
            repo_id=repo_id,
            language=language,
            nodes=all_nodes,
            import_map=import_map,
            raw_imports=sorted(set(raw_imports)),
        )

    @staticmethod
    def _parse_typed_params(param_str: str, style: str = "colon") -> dict[str, str]:
        out: dict[str, str] = {}
        for part in param_str.split(","):
            part = part.strip()
            if not part:
                continue
            if style == "colon" and ":" in part:
                left, right = part.split(":", 1)
                vname = left.strip()
                if vname.startswith("..."):
                    vname = vname[3:]
                vname = vname.rstrip("?").split()[-1]
                tname = right.strip().split("<")[0].split("[")[0].split("|")[0].strip()
                if vname and tname and vname not in ("self", "this"):
                    out[vname] = tname
            elif style == "space":
                tokens = part.replace("*", "").split()
                if len(tokens) >= 2:
                    out[tokens[-1]] = tokens[-2].split("<")[0].split("[")[0]
            elif style == "go":
                tokens = part.split()
                if len(tokens) >= 2:
                    tname = tokens[-1].lstrip("*[]")
                    for vname in tokens[:-1]:
                        out[vname.rstrip(",")] = tname
        return out

    def _parse_ts_js(
        self,
        text: str,
        masked: str,
        lines: list[str],
        rel_path: str,
        module_name: str,
        file_hash: str,
        language: str,
        repo_id: str,
        nodes: list[CodeNode],
        import_map: dict[str, str],
        raw_imports: list[str],
    ) -> None:
        for m in self.TS_IMPORT_RE.finditer(text):
            ns_alias, named1, default_imp, named2, spec = m.groups()
            mod_dotted = _resolve_ts_relative_module(rel_path, spec)
            raw_imports.append(mod_dotted)
            if ns_alias:
                import_map[ns_alias] = mod_dotted
            if default_imp:
                import_map[default_imp] = f"{mod_dotted}.{default_imp}"
            for named in (named1, named2):
                if not named:
                    continue
                for item in named.split(","):
                    item = item.strip()
                    if not item:
                        continue
                    if " as " in item:
                        orig, alias = [x.strip() for x in item.split(" as ", 1)]
                    else:
                        orig = alias = item
                    import_map[alias] = f"{mod_dotted}.{orig}"

        for m in self.TS_REQUIRE_RE.finditer(text):
            alias, spec = m.groups()
            mod_dotted = _resolve_ts_relative_module(rel_path, spec)
            raw_imports.append(mod_dotted)
            import_map[alias] = mod_dotted

        class_ranges: list[tuple[int, int]] = []
        for m in self.TS_CLASS_RE.finditer(masked):
            _, cname, ext_str, impl_str = m.groups()
            open_pos = m.end() - 1
            close_pos = _find_matching_brace(masked, open_pos)
            start_line = _line_of(text, m.start() + (1 if masked[m.start()] == "\n" else 0))
            end_line = _line_of(text, close_pos)
            class_ranges.append((m.start(), close_pos))
            bases: list[str] = []
            for raw_b in (ext_str, impl_str):
                if raw_b:
                    for b in raw_b.split(","):
                        clean_b = b.strip().split("<")[0].strip()
                        if clean_b:
                            bases.append(clean_b)
            nodes.append(
                CodeNode(
                    node_id=make_node_id(repo_id, "cls", rel_path, cname),
                    repo_id=repo_id,
                    node_type=NodeType.CLASS,
                    symbol_name=cname,
                    qualified_name=f"{module_name}.{cname}" if module_name else cname,
                    file_path=rel_path,
                    start_line=start_line,
                    end_line=end_line,
                    parent_symbol=module_name or rel_path,
                    docstring=_extract_preceding_doc(lines, start_line),
                    code_text="\n".join(lines[start_line - 1 : end_line]),
                    file_hash=file_hash,
                    language=language,
                    imports=sorted(set(raw_imports)),
                    bases=bases,
                )
            )
            body_masked = masked[open_pos + 1 : close_pos]
            for mm in self.TS_METHOD_RE.finditer(body_masked):
                mname, params = mm.groups()
                if mname in ("if", "for", "while", "switch", "catch", "constructor"):
                    if mname != "constructor":
                        continue
                m_open = open_pos + 1 + mm.end() - 1
                m_close = _find_matching_brace(masked, m_open)
                m_start = _line_of(text, open_pos + 1 + mm.start() + (1 if body_masked[mm.start()] == "\n" else 0))
                m_end = _line_of(text, m_close)
                calls = _extract_calls_from_snippet(masked[m_open + 1 : m_close])
                var_types = self._parse_typed_params(params, style="colon")
                nodes.append(
                    CodeNode(
                        node_id=make_node_id(repo_id, "meth", rel_path, f"{cname}.{mname}"),
                        repo_id=repo_id,
                        node_type=NodeType.METHOD,
                        symbol_name=mname,
                        qualified_name=f"{module_name}.{cname}.{mname}" if module_name else f"{cname}.{mname}",
                        file_path=rel_path,
                        start_line=m_start,
                        end_line=m_end,
                        parent_symbol=cname,
                        docstring=_extract_preceding_doc(lines, m_start),
                        code_text="\n".join(lines[m_start - 1 : m_end]),
                        file_hash=file_hash,
                        language=language,
                        imports=sorted(set(raw_imports)),
                        calls=calls,
                        metadata={"var_types": var_types} if var_types else {},
                    )
                )

        def inside_class(pos: int) -> bool:
            return any(s <= pos <= e for s, e in class_ranges)

        for regex in (self.TS_FUNC_RE, self.TS_ARROW_RE):
            for fm in regex.finditer(masked):
                if inside_class(fm.start()):
                    continue
                fname, params = fm.groups()
                f_open = fm.end() - 1
                f_close = _find_matching_brace(masked, f_open)
                f_start = _line_of(text, fm.start() + (1 if masked[fm.start()] == "\n" else 0))
                f_end = _line_of(text, f_close)
                calls = _extract_calls_from_snippet(masked[f_open + 1 : f_close])
                var_types = self._parse_typed_params(params, style="colon")
                nodes.append(
                    CodeNode(
                        node_id=make_node_id(repo_id, "fn", rel_path, fname),
                        repo_id=repo_id,
                        node_type=NodeType.FUNCTION,
                        symbol_name=fname,
                        qualified_name=f"{module_name}.{fname}" if module_name else fname,
                        file_path=rel_path,
                        start_line=f_start,
                        end_line=f_end,
                        parent_symbol=module_name or rel_path,
                        docstring=_extract_preceding_doc(lines, f_start),
                        code_text="\n".join(lines[f_start - 1 : f_end]),
                        file_hash=file_hash,
                        language=language,
                        imports=sorted(set(raw_imports)),
                        calls=calls,
                        metadata={"var_types": var_types} if var_types else {},
                    )
                )

    def _parse_go(
        self,
        text: str,
        masked: str,
        lines: list[str],
        rel_path: str,
        module_name: str,
        file_hash: str,
        repo_id: str,
        nodes: list[CodeNode],
        import_map: dict[str, str],
        raw_imports: list[str],
    ) -> str:
        pkg_m = self.GO_PKG_RE.search(masked)
        pkg_name = pkg_m.group(1) if pkg_m else module_name
        dir_part = posixpath.dirname(rel_path)
        dotted_pkg = dir_part.replace("/", ".") if dir_part else pkg_name

        for m in self.GO_IMPORT_SINGLE_RE.finditer(text):
            alias, spec = m.groups()
            dotted = spec.replace("/", ".")
            raw_imports.append(dotted)
            import_map[alias or spec.split("/")[-1]] = dotted
        for bm in self.GO_IMPORT_BLOCK_RE.finditer(text):
            for line in bm.group(1).splitlines():
                lm = re.match(r"""^\s*(?:(\w+)\s+)?"([^"]+)" """, line.strip(), re.VERBOSE)
                if lm:
                    alias, spec = lm.groups()
                    dotted = spec.replace("/", ".")
                    raw_imports.append(dotted)
                    import_map[alias or spec.split("/")[-1]] = dotted

        for tm in self.GO_TYPE_RE.finditer(masked):
            tname, _ = tm.groups()
            open_pos = tm.end() - 1
            close_pos = _find_matching_brace(masked, open_pos)
            s_line = _line_of(text, tm.start() + (1 if masked[tm.start()] == "\n" else 0))
            e_line = _line_of(text, close_pos)
            nodes.append(
                CodeNode(
                    node_id=make_node_id(repo_id, "cls", rel_path, tname),
                    repo_id=repo_id,
                    node_type=NodeType.CLASS,
                    symbol_name=tname,
                    qualified_name=f"{dotted_pkg}.{tname}" if dotted_pkg else tname,
                    file_path=rel_path,
                    start_line=s_line,
                    end_line=e_line,
                    parent_symbol=dotted_pkg,
                    docstring=_extract_preceding_doc(lines, s_line),
                    code_text="\n".join(lines[s_line - 1 : e_line]),
                    file_hash=file_hash,
                    language="go",
                    imports=sorted(set(raw_imports)),
                )
            )

        for fm in self.GO_FUNC_RE.finditer(masked):
            recv_var, recv_type, fname, params = fm.groups()
            open_pos = fm.end() - 1
            close_pos = _find_matching_brace(masked, open_pos)
            s_line = _line_of(text, fm.start() + (1 if masked[fm.start()] == "\n" else 0))
            e_line = _line_of(text, close_pos)
            calls = _extract_calls_from_snippet(masked[open_pos + 1 : close_pos])
            if recv_var:
                # Normalize receiver calls (e.g. m.verify -> self.verify) for uniform resolution
                calls = [
                    f"self.{c.split('.', 1)[1]}" if c.startswith(f"{recv_var}.") else c
                    for c in calls
                ]
            var_types = self._parse_typed_params(params, style="go")
            is_meth = bool(recv_type)
            local_q = f"{recv_type}.{fname}" if recv_type else fname
            nodes.append(
                CodeNode(
                    node_id=make_node_id(repo_id, "meth" if is_meth else "fn", rel_path, local_q),
                    repo_id=repo_id,
                    node_type=NodeType.METHOD if is_meth else NodeType.FUNCTION,
                    symbol_name=fname,
                    qualified_name=f"{dotted_pkg}.{local_q}" if dotted_pkg else local_q,
                    file_path=rel_path,
                    start_line=s_line,
                    end_line=e_line,
                    parent_symbol=recv_type or dotted_pkg,
                    docstring=_extract_preceding_doc(lines, s_line),
                    code_text="\n".join(lines[s_line - 1 : e_line]),
                    file_hash=file_hash,
                    language="go",
                    imports=sorted(set(raw_imports)),
                    calls=calls,
                    metadata={"var_types": var_types} if var_types else {},
                )
            )
        return dotted_pkg

    def _parse_java(
        self,
        text: str,
        masked: str,
        lines: list[str],
        rel_path: str,
        module_name: str,
        file_hash: str,
        repo_id: str,
        nodes: list[CodeNode],
        import_map: dict[str, str],
        raw_imports: list[str],
    ) -> str:
        pkg_m = self.JAVA_PKG_RE.search(masked)
        pkg = pkg_m.group(1) if pkg_m else module_name
        for m in self.JAVA_IMPORT_RE.finditer(text):
            imp = m.group(1)
            raw_imports.append(imp)
            import_map[imp.split(".")[-1]] = imp

        for cm in self.JAVA_CLASS_RE.finditer(masked):
            _, cname, ext_str, impl_str = cm.groups()
            open_pos = cm.end() - 1
            close_pos = _find_matching_brace(masked, open_pos)
            s_line = _line_of(text, cm.start() + (1 if masked[cm.start()] == "\n" else 0))
            e_line = _line_of(text, close_pos)
            bases: list[str] = []
            for raw_b in (ext_str, impl_str):
                if raw_b:
                    for b in raw_b.split(","):
                        clean_b = b.strip().split("<")[0].strip()
                        if clean_b:
                            bases.append(clean_b)
            nodes.append(
                CodeNode(
                    node_id=make_node_id(repo_id, "cls", rel_path, cname),
                    repo_id=repo_id,
                    node_type=NodeType.CLASS,
                    symbol_name=cname,
                    qualified_name=f"{pkg}.{cname}" if pkg else cname,
                    file_path=rel_path,
                    start_line=s_line,
                    end_line=e_line,
                    parent_symbol=pkg,
                    docstring=_extract_preceding_doc(lines, s_line),
                    code_text="\n".join(lines[s_line - 1 : e_line]),
                    file_hash=file_hash,
                    language="java",
                    imports=sorted(set(raw_imports)),
                    bases=bases,
                )
            )
            body_masked = masked[open_pos + 1 : close_pos]
            for mm in self.JAVA_METHOD_RE.finditer(body_masked):
                _, mname, params = mm.groups()
                if mname in ("if", "for", "while", "switch", "catch"):
                    continue
                m_open = open_pos + 1 + mm.end() - 1
                m_close = _find_matching_brace(masked, m_open)
                m_start = _line_of(text, open_pos + 1 + mm.start() + (1 if body_masked[mm.start()] == "\n" else 0))
                m_end = _line_of(text, m_close)
                calls = _extract_calls_from_snippet(masked[m_open + 1 : m_close])
                var_types = self._parse_typed_params(params, style="space")
                nodes.append(
                    CodeNode(
                        node_id=make_node_id(repo_id, "meth", rel_path, f"{cname}.{mname}"),
                        repo_id=repo_id,
                        node_type=NodeType.METHOD,
                        symbol_name=mname,
                        qualified_name=f"{pkg}.{cname}.{mname}" if pkg else f"{cname}.{mname}",
                        file_path=rel_path,
                        start_line=m_start,
                        end_line=m_end,
                        parent_symbol=cname,
                        docstring=_extract_preceding_doc(lines, m_start),
                        code_text="\n".join(lines[m_start - 1 : m_end]),
                        file_hash=file_hash,
                        language="java",
                        imports=sorted(set(raw_imports)),
                        calls=calls,
                        metadata={"var_types": var_types} if var_types else {},
                    )
                )
        return pkg

    def _parse_rust(
        self,
        text: str,
        masked: str,
        lines: list[str],
        rel_path: str,
        module_name: str,
        file_hash: str,
        repo_id: str,
        nodes: list[CodeNode],
        import_map: dict[str, str],
        raw_imports: list[str],
    ) -> None:
        for m in self.RUST_USE_RE.finditer(text):
            spec = m.group(1).strip()
            clean = spec.replace("crate::", "").replace("self::", "").replace("::", ".")
            raw_imports.append(clean.split("{")[0].rstrip("."))
            leaf = clean.split(".")[-1].strip("{}")
            if leaf and leaf != "*":
                import_map[leaf] = clean

        for tm in self.RUST_TYPE_RE.finditer(masked):
            _, tname = tm.groups()
            open_pos = tm.end() - 1
            close_pos = _find_matching_brace(masked, open_pos)
            s_line = _line_of(text, tm.start() + (1 if masked[tm.start()] == "\n" else 0))
            e_line = _line_of(text, close_pos)
            nodes.append(
                CodeNode(
                    node_id=make_node_id(repo_id, "cls", rel_path, tname),
                    repo_id=repo_id,
                    node_type=NodeType.CLASS,
                    symbol_name=tname,
                    qualified_name=f"{module_name}.{tname}" if module_name else tname,
                    file_path=rel_path,
                    start_line=s_line,
                    end_line=e_line,
                    parent_symbol=module_name or rel_path,
                    docstring=_extract_preceding_doc(lines, s_line),
                    code_text="\n".join(lines[s_line - 1 : e_line]),
                    file_hash=file_hash,
                    language="rust",
                    imports=sorted(set(raw_imports)),
                )
            )

        impl_ranges: list[tuple[int, int]] = []
        for im in self.RUST_IMPL_RE.finditer(masked):
            trait_name, struct_name = im.groups()
            open_pos = im.end() - 1
            close_pos = _find_matching_brace(masked, open_pos)
            impl_ranges.append((im.start(), close_pos))
            body_masked = masked[open_pos + 1 : close_pos]
            for fm in self.RUST_FN_RE.finditer(body_masked):
                fname, params = fm.groups()
                m_open = open_pos + 1 + fm.end() - 1
                m_close = _find_matching_brace(masked, m_open)
                m_start = _line_of(text, open_pos + 1 + fm.start() + (1 if body_masked[fm.start()] == "\n" else 0))
                m_end = _line_of(text, m_close)
                calls = _extract_calls_from_snippet(masked[m_open + 1 : m_close])
                var_types = self._parse_typed_params(params, style="colon")
                nodes.append(
                    CodeNode(
                        node_id=make_node_id(repo_id, "meth", rel_path, f"{struct_name}.{fname}"),
                        repo_id=repo_id,
                        node_type=NodeType.METHOD,
                        symbol_name=fname,
                        qualified_name=f"{module_name}.{struct_name}.{fname}" if module_name else f"{struct_name}.{fname}",
                        file_path=rel_path,
                        start_line=m_start,
                        end_line=m_end,
                        parent_symbol=struct_name,
                        docstring=_extract_preceding_doc(lines, m_start),
                        code_text="\n".join(lines[m_start - 1 : m_end]),
                        file_hash=file_hash,
                        language="rust",
                        imports=sorted(set(raw_imports)),
                        calls=calls,
                        metadata={"var_types": var_types, "trait": trait_name} if (var_types or trait_name) else {},
                    )
                )

        def inside_impl(pos: int) -> bool:
            return any(s <= pos <= e for s, e in impl_ranges)

        for fm in self.RUST_FN_RE.finditer(masked):
            if inside_impl(fm.start()):
                continue
            fname, params = fm.groups()
            open_pos = fm.end() - 1
            close_pos = _find_matching_brace(masked, open_pos)
            s_line = _line_of(text, fm.start() + (1 if masked[fm.start()] == "\n" else 0))
            e_line = _line_of(text, close_pos)
            calls = _extract_calls_from_snippet(masked[open_pos + 1 : close_pos])
            var_types = self._parse_typed_params(params, style="colon")
            nodes.append(
                CodeNode(
                    node_id=make_node_id(repo_id, "fn", rel_path, fname),
                    repo_id=repo_id,
                    node_type=NodeType.FUNCTION,
                    symbol_name=fname,
                    qualified_name=f"{module_name}.{fname}" if module_name else fname,
                    file_path=rel_path,
                    start_line=s_line,
                    end_line=e_line,
                    parent_symbol=module_name or rel_path,
                    docstring=_extract_preceding_doc(lines, s_line),
                    code_text="\n".join(lines[s_line - 1 : e_line]),
                    file_hash=file_hash,
                    language="rust",
                    imports=sorted(set(raw_imports)),
                    calls=calls,
                    metadata={"var_types": var_types} if var_types else {},
                )
            )


class MultiLanguageExtractor:
    """Unified AST/structural extractor across Python, TS/JS, Go, Java, and Rust."""

    def __init__(self) -> None:
        self.python_extractor = PythonASTExtractor()
        self.brace_extractor = _BraceLanguageExtractor()

    def discover_source_files(
        self,
        repo_root: Path,
        ignore_dirs: Iterable[str] = DEFAULT_IGNORE_DIRS,
        extensions: Iterable[str] = SUPPORTED_EXTENSIONS,
    ) -> list[Path]:
        ignore = set(ignore_dirs)
        ext_set = {e.lower() for e in extensions}
        files: list[Path] = []
        for path in sorted(repo_root.rglob("*")):
            if not path.is_file():
                continue
            if path.suffix.lower() not in ext_set:
                continue
            rel_parts = path.relative_to(repo_root).parts
            if any(part in ignore for part in rel_parts):
                continue
            files.append(path)
        return files

    def parse_file(
        self,
        file_path: Path,
        repo_root: Path,
        repo_id: str = "default",
    ) -> ParsedFile:
        raw_bytes = file_path.read_bytes()
        rel_path = file_path.relative_to(repo_root).as_posix()
        return self.parse_source(raw_bytes, rel_path=rel_path, repo_id=repo_id)

    def parse_source(
        self,
        source_bytes: bytes,
        rel_path: str,
        repo_id: str = "default",
    ) -> ParsedFile:
        ext = Path(rel_path).suffix.lower()
        language = LANGUAGE_BY_EXT.get(ext, "python")
        if language == "python":
            return self.python_extractor.parse_source(
                source_bytes=source_bytes,
                rel_path=rel_path,
                repo_id=repo_id,
            )
        return self.brace_extractor.parse_source(
            source_bytes=source_bytes,
            rel_path=rel_path,
            language=language,
            repo_id=repo_id,
        )
