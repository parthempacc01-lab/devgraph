"""Tree-sitter Python AST extractor and scope-aware symbol/call-graph resolver."""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import tree_sitter_python as tspython
from tree_sitter import Language, Node, Parser

from devgraph.models import CodeEdge, CodeNode, EdgeType, NodeType, make_node_id

logger = logging.getLogger(__name__)

PY_LANGUAGE = Language(tspython.language())

DEFAULT_IGNORE_DIRS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    "node_modules",
    ".devgraph_data",
    ".pytest_cache",
    ".mypy_cache",
    "dist",
    "build",
}


def compute_sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def path_to_module_name(rel_path: str) -> str:
    """Convert a POSIX relative path like 'auth/jwt.py' to 'auth.jwt'."""
    normalized = rel_path.replace("\\", "/")
    if normalized.endswith("/__init__.py"):
        normalized = normalized[: -len("/__init__.py")]
    elif normalized == "__init__.py":
        return ""
    elif normalized.endswith(".py"):
        normalized = normalized[:-3]
    return normalized.replace("/", ".")


@dataclass
class ParsedFile:
    file_path: str
    module_name: str
    file_hash: str
    repo_id: str = "default"
    language: str = "python"
    nodes: list[CodeNode] = field(default_factory=list)
    import_map: dict[str, str] = field(default_factory=dict)
    raw_imports: list[str] = field(default_factory=list)
    wildcard_imports: list[str] = field(default_factory=list)
    module_aliases: dict[str, str] = field(default_factory=dict)


class PythonASTExtractor:
    """Extracts Python modules, classes, functions, methods, imports, and call edges."""

    def __init__(self) -> None:
        self.parser = Parser(PY_LANGUAGE)

    def discover_python_files(
        self,
        repo_root: Path,
        ignore_dirs: Iterable[str] = DEFAULT_IGNORE_DIRS,
    ) -> list[Path]:
        ignore = set(ignore_dirs)
        files: list[Path] = []
        for path in sorted(repo_root.rglob("*.py")):
            rel_parts = path.relative_to(repo_root).parts
            if any(part in ignore for part in rel_parts):
                continue
            if path.is_file():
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
        return self.parse_source(
            source_bytes=raw_bytes,
            rel_path=rel_path,
            repo_id=repo_id,
        )

    def parse_source(
        self,
        source_bytes: bytes,
        rel_path: str,
        repo_id: str = "default",
    ) -> ParsedFile:
        file_hash = compute_sha256(source_bytes)
        source_text = source_bytes.decode("utf-8", errors="replace")
        lines = source_text.splitlines()
        module_name = path_to_module_name(rel_path)
        tree = self.parser.parse(source_bytes)
        root = tree.root_node

        import_map: dict[str, str] = {}
        raw_imports: list[str] = []
        wildcard_imports: list[str] = []
        self._collect_imports(
            root, source_bytes, module_name, rel_path, import_map, raw_imports, wildcard_imports
        )
        module_aliases = self._collect_module_aliases(root, source_bytes)

        nodes: list[CodeNode] = []
        module_node_id = make_node_id(repo_id, "mod", rel_path)
        module_doc = self._extract_docstring(root, source_bytes)
        nodes.append(
            CodeNode(
                node_id=module_node_id,
                repo_id=repo_id,
                node_type=NodeType.MODULE,
                symbol_name=module_name or Path(rel_path).stem,
                qualified_name=module_name or rel_path,
                file_path=rel_path,
                start_line=1,
                end_line=max(1, len(lines)),
                parent_symbol=None,
                docstring=module_doc,
                code_text=source_text,
                file_hash=file_hash,
                language="python",
                imports=sorted(set(raw_imports)),
            )
        )

        self._walk_definitions(
            node=root,
            source_bytes=source_bytes,
            lines=lines,
            rel_path=rel_path,
            module_name=module_name,
            file_hash=file_hash,
            repo_id=repo_id,
            class_stack=[],
            func_stack=[],
            nodes=nodes,
            raw_imports=raw_imports,
        )

        return ParsedFile(
            file_path=rel_path,
            module_name=module_name,
            file_hash=file_hash,
            repo_id=repo_id,
            language="python",
            nodes=nodes,
            import_map=import_map,
            raw_imports=sorted(set(raw_imports)),
            wildcard_imports=sorted(set(wildcard_imports)),
            module_aliases=module_aliases,
        )

    def _node_text(self, node: Node, source_bytes: bytes) -> str:
        return source_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace")

    def _collect_imports(
        self,
        root: Node,
        source_bytes: bytes,
        module_name: str,
        rel_path: str,
        import_map: dict[str, str],
        raw_imports: list[str],
        wildcard_imports: list[str],
    ) -> None:
        is_init = rel_path.endswith("__init__.py")
        package_parts = module_name.split(".") if is_init else module_name.split(".")[:-1]

        stack = [root]
        while stack:
            curr = stack.pop()
            if curr.type == "import_statement":
                for child in curr.children:
                    if child.type == "dotted_name":
                        target = self._node_text(child, source_bytes)
                        raw_imports.append(target)
                        # `import a.b.c` binds `a`, `a.b`, `a.b.c` cleanly without duplicating suffix
                        parts = target.split(".")
                        for idx in range(1, len(parts) + 1):
                            prefix = ".".join(parts[:idx])
                            import_map.setdefault(prefix, prefix)
                    elif child.type == "aliased_import":
                        name_node = child.child_by_field_name("name")
                        alias_node = child.child_by_field_name("alias")
                        if name_node is not None:
                            target = self._node_text(name_node, source_bytes)
                            raw_imports.append(target)
                            alias = (
                                self._node_text(alias_node, source_bytes)
                                if alias_node is not None
                                else target.split(".")[0]
                            )
                            import_map[alias] = target
            elif curr.type == "import_from_statement":
                module_field = curr.child_by_field_name("module_name")
                base_mod = self._resolve_relative_import(
                    self._node_text(module_field, source_bytes) if module_field else "",
                    package_parts,
                )
                if base_mod:
                    raw_imports.append(base_mod)
                # Children after 'import' keyword hold imported symbols or aliases
                seen_import_kw = False
                for child in curr.children:
                    if child.type == "import":
                        seen_import_kw = True
                        continue
                    if not seen_import_kw:
                        continue
                    if child.type == "wildcard_import":
                        if base_mod:
                            wildcard_imports.append(base_mod)
                    elif child.type == "dotted_name":
                        sym = self._node_text(child, source_bytes)
                        fq = f"{base_mod}.{sym}" if base_mod else sym
                        import_map[sym] = fq
                    elif child.type == "aliased_import":
                        name_node = child.child_by_field_name("name")
                        alias_node = child.child_by_field_name("alias")
                        if name_node is not None:
                            sym = self._node_text(name_node, source_bytes)
                            fq = f"{base_mod}.{sym}" if base_mod else sym
                            alias = (
                                self._node_text(alias_node, source_bytes)
                                if alias_node is not None
                                else sym
                            )
                            import_map[alias] = fq
            else:
                stack.extend(reversed(curr.children))

    def _collect_module_aliases(self, root: Node, source_bytes: bytes) -> dict[str, str]:
        """Collect module-level symbol aliases like `alias = original_fn` or `alias = mod.fn`."""
        aliases: dict[str, str] = {}
        for child in root.children:
            stmt = child
            if child.type == "expression_statement" and child.children:
                stmt = child.children[0]
            if stmt.type == "assignment":
                left = stmt.child_by_field_name("left")
                right = stmt.child_by_field_name("right")
                if (
                    left is not None
                    and right is not None
                    and left.type == "identifier"
                    and right.type in ("identifier", "attribute")
                ):
                    lhs = self._node_text(left, source_bytes).strip()
                    rhs = self._node_text(right, source_bytes).strip()
                    if lhs and rhs and lhs != rhs:
                        aliases[lhs] = rhs
        return aliases

    @staticmethod
    def _resolve_relative_import(raw_mod: str, package_parts: list[str]) -> str:
        if not raw_mod.startswith("."):
            return raw_mod
        dots = len(raw_mod) - len(raw_mod.lstrip("."))
        remainder = raw_mod[dots:]
        up = dots - 1
        if up == 0:
            base = package_parts
        elif up <= len(package_parts):
            base = package_parts[: len(package_parts) - up]
        else:
            base = []
        parts = [p for p in base if p]
        if remainder:
            parts.append(remainder)
        return ".".join(parts)

    def _walk_definitions(
        self,
        node: Node,
        source_bytes: bytes,
        lines: list[str],
        rel_path: str,
        module_name: str,
        file_hash: str,
        repo_id: str,
        class_stack: list[str],
        func_stack: list[str],
        nodes: list[CodeNode],
        raw_imports: list[str],
        pending_decorators: list[str] | None = None,
        decorator_start_line: int | None = None,
    ) -> None:
        for child in node.children:
            if child.type == "decorated_definition":
                decs: list[str] = []
                inner_def: Node | None = None
                for sub in child.children:
                    if sub.type == "decorator":
                        decs.append(self._node_text(sub, source_bytes).strip())
                    elif sub.type in ("class_definition", "function_definition"):
                        inner_def = sub
                if inner_def is not None:
                    self._handle_definition(
                        defn=inner_def,
                        source_bytes=source_bytes,
                        lines=lines,
                        rel_path=rel_path,
                        module_name=module_name,
                        file_hash=file_hash,
                        repo_id=repo_id,
                        class_stack=class_stack,
                        func_stack=func_stack,
                        nodes=nodes,
                        raw_imports=raw_imports,
                        decorators=decs,
                        outer_start_line=child.start_point[0] + 1,
                    )
            elif child.type in ("class_definition", "function_definition"):
                self._handle_definition(
                    defn=child,
                    source_bytes=source_bytes,
                    lines=lines,
                    rel_path=rel_path,
                    module_name=module_name,
                    file_hash=file_hash,
                    repo_id=repo_id,
                    class_stack=class_stack,
                    func_stack=func_stack,
                    nodes=nodes,
                    raw_imports=raw_imports,
                    decorators=pending_decorators or [],
                    outer_start_line=decorator_start_line or (child.start_point[0] + 1),
                )
            else:
                self._walk_definitions(
                    node=child,
                    source_bytes=source_bytes,
                    lines=lines,
                    rel_path=rel_path,
                    module_name=module_name,
                    file_hash=file_hash,
                    repo_id=repo_id,
                    class_stack=class_stack,
                    func_stack=func_stack,
                    nodes=nodes,
                    raw_imports=raw_imports,
                )

    def _handle_definition(
        self,
        defn: Node,
        source_bytes: bytes,
        lines: list[str],
        rel_path: str,
        module_name: str,
        file_hash: str,
        repo_id: str,
        class_stack: list[str],
        func_stack: list[str],
        nodes: list[CodeNode],
        raw_imports: list[str],
        decorators: list[str],
        outer_start_line: int,
    ) -> None:
        name_node = defn.child_by_field_name("name")
        if name_node is None:
            return
        symbol_name = self._node_text(name_node, source_bytes)
        end_line = defn.end_point[0] + 1
        body_node = defn.child_by_field_name("body")
        docstring = self._extract_docstring(body_node, source_bytes) if body_node else None
        code_text = "\n".join(lines[outer_start_line - 1 : end_line])

        scope_parts = [*class_stack, *func_stack]
        local_qname = ".".join([*scope_parts, symbol_name]) if scope_parts else symbol_name
        qualified_name = f"{module_name}.{local_qname}" if module_name else local_qname
        parent_symbol = scope_parts[-1] if scope_parts else (module_name or rel_path)

        if defn.type == "class_definition":
            bases = self._extract_bases(defn, source_bytes)
            class_attr_types = self._extract_class_attr_types(body_node, source_bytes)
            node_id = make_node_id(repo_id, "cls", rel_path, local_qname)
            cls_meta: dict[str, Any] = {}
            if class_attr_types:
                cls_meta["class_attr_types"] = class_attr_types
            nodes.append(
                CodeNode(
                    node_id=node_id,
                    repo_id=repo_id,
                    node_type=NodeType.CLASS,
                    symbol_name=symbol_name,
                    qualified_name=qualified_name,
                    file_path=rel_path,
                    start_line=outer_start_line,
                    end_line=end_line,
                    parent_symbol=parent_symbol,
                    docstring=docstring,
                    code_text=code_text,
                    file_hash=file_hash,
                    language="python",
                    decorators=decorators,
                    imports=raw_imports,
                    bases=bases,
                    metadata=cls_meta,
                )
            )
            if body_node is not None:
                self._walk_definitions(
                    node=body_node,
                    source_bytes=source_bytes,
                    lines=lines,
                    rel_path=rel_path,
                    module_name=module_name,
                    file_hash=file_hash,
                    repo_id=repo_id,
                    class_stack=[*class_stack, symbol_name],
                    func_stack=func_stack,
                    nodes=nodes,
                    raw_imports=raw_imports,
                )
        else:
            node_type = NodeType.METHOD if class_stack and not func_stack else NodeType.FUNCTION
            kind = "meth" if node_type == NodeType.METHOD else "fn"
            node_id = make_node_id(repo_id, kind, rel_path, local_qname)
            calls = self._extract_calls(body_node, source_bytes) if body_node else []
            param_names = self._extract_param_names(defn, source_bytes)
            var_types, call_assigns, self_attr_types, local_aliases = self._extract_var_info(
                defn, body_node, source_bytes
            )
            return_type = self._extract_return_type(defn, source_bytes)
            fn_meta: dict[str, Any] = {}
            if var_types:
                fn_meta["var_types"] = var_types
            if call_assigns:
                fn_meta["call_assigns"] = call_assigns
            if self_attr_types:
                fn_meta["self_attr_types"] = self_attr_types
            if local_aliases:
                fn_meta["local_aliases"] = local_aliases
            if return_type:
                fn_meta["return_type"] = return_type
            if param_names:
                fn_meta["param_names"] = param_names
            nodes.append(
                CodeNode(
                    node_id=node_id,
                    repo_id=repo_id,
                    node_type=node_type,
                    symbol_name=symbol_name,
                    qualified_name=qualified_name,
                    file_path=rel_path,
                    start_line=outer_start_line,
                    end_line=end_line,
                    parent_symbol=parent_symbol,
                    docstring=docstring,
                    code_text=code_text,
                    file_hash=file_hash,
                    language="python",
                    decorators=decorators,
                    imports=raw_imports,
                    calls=calls,
                    metadata=fn_meta,
                )
            )
            if body_node is not None:
                self._walk_definitions(
                    node=body_node,
                    source_bytes=source_bytes,
                    lines=lines,
                    rel_path=rel_path,
                    module_name=module_name,
                    file_hash=file_hash,
                    repo_id=repo_id,
                    class_stack=class_stack,
                    func_stack=[*func_stack, symbol_name],
                    nodes=nodes,
                    raw_imports=raw_imports,
                )

    def _extract_docstring(self, block_node: Node | None, source_bytes: bytes) -> str | None:
        if block_node is None:
            return None
        for child in block_node.children:
            if child.type in ("comment", "newline", "indent", "dedent"):
                continue
            if child.type == "expression_statement":
                for sub in child.children:
                    if sub.type == "string":
                        raw = self._node_text(sub, source_bytes).strip()
                        for quote in ('"""', "'''", '"', "'"):
                            if raw.startswith(quote) and raw.endswith(quote) and len(raw) >= 2 * len(quote):
                                return raw[len(quote) : -len(quote)].strip()
                        return raw
            break
        return None

    def _extract_bases(self, class_node: Node, source_bytes: bytes) -> list[str]:
        superclasses = class_node.child_by_field_name("superclasses")
        if superclasses is None:
            return []
        bases: list[str] = []
        for child in superclasses.children:
            if child.type in ("identifier", "attribute"):
                bases.append(self._node_text(child, source_bytes))
        return bases

    def _extract_calls(self, body_node: Node, source_bytes: bytes) -> list[str]:
        """Extract call expressions inside the immediate function body (excluding nested defs)."""
        calls: list[str] = []
        stack = [body_node]
        while stack:
            curr = stack.pop()
            if curr is not body_node and curr.type in ("class_definition", "function_definition"):
                continue
            if curr.type == "call":
                fn_node = curr.child_by_field_name("function")
                if fn_node is not None:
                    call_text = self._node_text(fn_node, source_bytes).strip()
                    if call_text and call_text not in calls:
                        calls.append(call_text)
            stack.extend(reversed(curr.children))
        return calls

    @staticmethod
    def _normalize_type_candidates(raw_type: str) -> list[str]:
        """Extract concrete candidate type names from Optional/Union/Annotated/PEP604 annotations."""
        cleaned = raw_type.strip().strip("'\"")
        if not cleaned:
            return []
        # Split PEP 604 unions: A | B | None
        top_parts: list[str] = []
        depth = 0
        buf: list[str] = []
        for ch in cleaned:
            if ch in "[({":
                depth += 1
                buf.append(ch)
            elif ch in "])}":
                depth = max(0, depth - 1)
                buf.append(ch)
            elif ch == "|" and depth == 0:
                top_parts.append("".join(buf).strip())
                buf = []
            else:
                buf.append(ch)
        if buf:
            top_parts.append("".join(buf).strip())

        candidates: list[str] = []
        skip_types = {"None", "NoneType", "Any", "object", "Self", "Callable", "Protocol"}
        for part in top_parts:
            p = part.strip().strip("'\"")
            if not p or p in skip_types:
                continue
            if "[" in p and p.endswith("]"):
                outer, inner = p.split("[", 1)
                outer_name = outer.strip().rsplit(".", 1)[-1]
                inner = inner[:-1]
                if outer_name in ("Optional", "Union", "Annotated", "ClassVar", "Final", "Required", "NotRequired"):
                    if outer_name == "Annotated":
                        first_arg = inner.split(",", 1)[0]
                        candidates.extend(PythonASTExtractor._normalize_type_candidates(first_arg))
                    else:
                        # Split comma args at depth 0
                        sub_depth = 0
                        sub_buf: list[str] = []
                        for ch in inner:
                            if ch in "[({":
                                sub_depth += 1
                                sub_buf.append(ch)
                            elif ch in "])}":
                                sub_depth = max(0, sub_depth - 1)
                                sub_buf.append(ch)
                            elif ch == "," and sub_depth == 0:
                                candidates.extend(
                                    PythonASTExtractor._normalize_type_candidates("".join(sub_buf))
                                )
                                sub_buf = []
                            else:
                                sub_buf.append(ch)
                        if sub_buf:
                            candidates.extend(
                                PythonASTExtractor._normalize_type_candidates("".join(sub_buf))
                            )
                    continue
                p = outer.strip()
            if p and p not in skip_types and p not in candidates:
                candidates.append(p)
        return candidates

    def _extract_return_type(self, defn: Node, source_bytes: bytes) -> str | None:
        ret_node = defn.child_by_field_name("return_type")
        if ret_node is None:
            return None
        raw = self._node_text(ret_node, source_bytes).strip()
        cands = self._normalize_type_candidates(raw)
        return cands[0] if len(cands) == 1 else (cands[0] if cands else None)

    def _extract_param_names(self, defn: Node, source_bytes: bytes) -> list[str]:
        params = defn.child_by_field_name("parameters")
        if params is None:
            return []
        names: list[str] = []
        for child in params.children:
            name_node: Node | None = None
            if child.type == "identifier":
                name_node = child
            elif child.type in ("typed_parameter", "default_parameter", "typed_default_parameter"):
                name_node = child.child_by_field_name("name")
                if name_node is None:
                    for sub in child.children:
                        if sub.type == "identifier":
                            name_node = sub
                            break
            elif child.type in ("list_splat_pattern", "dictionary_splat_pattern"):
                for sub in child.children:
                    if sub.type == "identifier":
                        name_node = sub
                        break
            if name_node is not None:
                p = self._node_text(name_node, source_bytes).strip()
                if p and p not in ("self", "cls") and p not in names:
                    names.append(p)
        return names

    def _extract_class_attr_types(self, body_node: Node | None, source_bytes: bytes) -> dict[str, str]:
        attr_types: dict[str, str] = {}
        if body_node is None:
            return attr_types
        for child in body_node.children:
            stmt = child.children[0] if child.type == "expression_statement" and child.children else child
            if stmt.type == "assignment":
                left = stmt.child_by_field_name("left")
                type_node = stmt.child_by_field_name("type")
                right = stmt.child_by_field_name("right")
                if left is not None and left.type == "identifier":
                    aname = self._node_text(left, source_bytes).strip()
                    if type_node is not None:
                        cands = self._normalize_type_candidates(self._node_text(type_node, source_bytes))
                        if cands:
                            attr_types[aname] = cands[0]
                    elif right is not None and right.type == "call":
                        fn = right.child_by_field_name("function")
                        if fn is not None:
                            ctor = self._node_text(fn, source_bytes).strip()
                            if ctor and ctor.rsplit(".", 1)[-1][0:1].isupper():
                                attr_types.setdefault(aname, ctor)
        return attr_types

    def _extract_var_info(
        self,
        defn: Node,
        body_node: Node | None,
        source_bytes: bytes,
    ) -> tuple[dict[str, str], dict[str, str], dict[str, str], dict[str, str]]:
        """Extract parameter/local type annotations, call assignments, self.attr types, and local aliases."""
        var_types: dict[str, str] = {}
        call_assigns: dict[str, str] = {}
        self_attr_types: dict[str, str] = {}
        local_aliases: dict[str, str] = {}

        params = defn.child_by_field_name("parameters")
        if params is not None:
            stack = [params]
            while stack:
                curr = stack.pop()
                if curr.type in ("typed_parameter", "typed_default_parameter"):
                    type_node = curr.child_by_field_name("type")
                    name_node = curr.child_by_field_name("name")
                    if name_node is None:
                        for ch in curr.children:
                            if ch.type == "identifier":
                                name_node = ch
                                break
                    if name_node is not None and type_node is not None:
                        vname = self._node_text(name_node, source_bytes).strip()
                        cands = self._normalize_type_candidates(self._node_text(type_node, source_bytes))
                        if vname and cands and vname not in ("self", "cls"):
                            var_types[vname] = cands[0]
                else:
                    stack.extend(reversed(curr.children))

        if body_node is not None:
            stack = [body_node]
            while stack:
                curr = stack.pop()
                if curr is not body_node and curr.type in ("class_definition", "function_definition"):
                    continue
                if curr.type == "assignment":
                    left = curr.child_by_field_name("left")
                    type_node = curr.child_by_field_name("type")
                    right = curr.child_by_field_name("right")
                    if left is not None and left.type == "identifier":
                        vname = self._node_text(left, source_bytes).strip()
                        if type_node is not None:
                            cands = self._normalize_type_candidates(self._node_text(type_node, source_bytes))
                            if cands:
                                var_types[vname] = cands[0]
                        elif right is not None and right.type == "call":
                            fn = right.child_by_field_name("function")
                            if fn is not None:
                                ctor = self._node_text(fn, source_bytes).strip()
                                if ctor and ctor.rsplit(".", 1)[-1][0:1].isupper():
                                    var_types.setdefault(vname, ctor)
                                elif ctor:
                                    call_assigns.setdefault(vname, ctor)
                        elif right is not None and right.type in ("identifier", "attribute"):
                            rhs = self._node_text(right, source_bytes).strip()
                            if rhs and rhs != vname:
                                local_aliases[vname] = rhs
                    elif left is not None and left.type == "attribute":
                        lhs = self._node_text(left, source_bytes).strip()
                        if lhs.startswith(("self.", "cls.")) and lhs.count(".") == 1:
                            attr_name = lhs.split(".", 1)[1]
                            if type_node is not None:
                                cands = self._normalize_type_candidates(
                                    self._node_text(type_node, source_bytes)
                                )
                                if cands:
                                    self_attr_types[attr_name] = cands[0]
                            elif right is not None and right.type == "call":
                                fn = right.child_by_field_name("function")
                                if fn is not None:
                                    ctor = self._node_text(fn, source_bytes).strip()
                                    if ctor and ctor.rsplit(".", 1)[-1][0:1].isupper():
                                        self_attr_types.setdefault(attr_name, ctor)
                            elif right is not None and right.type == "identifier":
                                rname = self._node_text(right, source_bytes).strip()
                                if rname in var_types:
                                    self_attr_types.setdefault(attr_name, var_types[rname])
                stack.extend(reversed(curr.children))
        return var_types, call_assigns, self_attr_types, local_aliases

    def _extract_var_types(
        self,
        defn: Node,
        body_node: Node | None,
        source_bytes: bytes,
    ) -> dict[str, str]:
        var_types, _, _, _ = self._extract_var_info(defn, body_node, source_bytes)
        return var_types


DYNAMIC_PYTHON_BUILTINS = {
    "getattr", "setattr", "delattr", "hasattr", "eval", "exec",
    "__import__", "globals", "locals", "vars",
}

DYNAMIC_QUALIFIED_CALLS = {
    "importlib.import_module",
    "operator.methodcaller",
    "operator.attrgetter",
}

PYTHON_BUILTINS = {
    "abs", "all", "any", "bool", "bytes", "callable", "chr", "classmethod", "dict",
    "dir", "divmod", "enumerate", "filter", "float", "format",
    "frozenset", "hash", "hex", "id", "input",
    "int", "isinstance", "issubclass", "iter", "len", "list", "map",
    "max", "min", "next", "object", "oct", "open", "ord", "pow", "print",
    "property", "range", "repr", "reversed", "round", "set", "slice",
    "sorted", "staticmethod", "str", "sum", "super", "tuple", "type", "zip",
    "Exception", "ValueError", "TypeError", "RuntimeError", "KeyError", "IndexError",
    "AttributeError", "FileNotFoundError", "NotImplementedError",
}

COMMON_BUILTIN_METHODS = {
    "append", "clear", "copy", "count", "decode", "encode", "endswith", "extend",
    "find", "format", "get", "index", "insert", "isdigit", "islower", "isupper",
    "items", "join", "keys", "lower", "lstrip", "pop", "remove", "replace",
    "reverse", "rfind", "rsplit", "rstrip", "setdefault", "sort", "split",
    "splitlines", "startswith", "strip", "title", "update", "upper", "values",
}


def resolve_repository_edges(parsed_files: list[ParsedFile]) -> list[CodeEdge]:
    """Build CONTAINS, IMPORTS, INHERITS, and CALLS edges isolated per repo_id."""
    files_by_repo: dict[str, list[ParsedFile]] = {}
    for pf in parsed_files:
        files_by_repo.setdefault(pf.repo_id, []).append(pf)

    edges: list[CodeEdge] = []
    for repo_id, repo_files in files_by_repo.items():
        edges.extend(_resolve_single_repo_edges(repo_id=repo_id, parsed_files=repo_files))
    return edges


def _resolve_import_prefix(ref: str, imp_map: dict[str, str]) -> tuple[str | None, list[str]]:
    """Match longest dotted prefix of `ref` in `imp_map`, returning (fq_base, tail_parts)."""
    parts = ref.split(".")
    for cut in range(len(parts), 0, -1):
        prefix = ".".join(parts[:cut])
        if prefix in imp_map:
            return imp_map[prefix], parts[cut:]
    return None, parts


def _classify_dynamic_call(
    call_expr: str,
    imp_map: dict[str, str],
    param_names: set[str],
    var_types: dict[str, str],
) -> tuple[str, str] | None:
    """Detect dynamic Python call patterns that cannot be statically guaranteed."""
    if "[" in call_expr or ("(" in call_expr and not call_expr.startswith("super(")):
        return "dynamic_subscript", "Uncertain (dynamic subscript/computed call)"
    head = call_expr.split(".", 1)[0]
    if head in DYNAMIC_PYTHON_BUILTINS:
        return "dynamic_reflection", f"Uncertain (dynamic Python {head} call)"
    fq_base, tail = _resolve_import_prefix(call_expr, imp_map)
    if fq_base is not None:
        fq = f"{fq_base}.{'.'.join(tail)}" if tail else fq_base
        if fq in DYNAMIC_QUALIFIED_CALLS or fq_base in DYNAMIC_QUALIFIED_CALLS:
            return "dynamic_reflection", f"Uncertain (dynamic Python {fq} call)"
    if "." not in call_expr and call_expr in param_names and call_expr not in var_types:
        return "dynamic_callable_param", f"Uncertain (dynamic callable parameter '{call_expr}')"
    return None


def _resolve_single_repo_edges(repo_id: str, parsed_files: list[ParsedFile]) -> list[CodeEdge]:
    all_nodes: list[CodeNode] = []
    module_to_id: dict[str, str] = {}
    qname_to_ids: dict[str, list[str]] = {}
    name_to_ids: dict[str, list[str]] = {}
    class_id_by_file_and_name: dict[tuple[str, str], str] = {}
    class_ids_by_name: dict[str, list[str]] = {}
    class_methods_by_id: dict[str, dict[str, str]] = {}
    class_methods_by_class: dict[str, dict[str, str]] = {}
    class_attr_types_by_id: dict[str, dict[str, str]] = {}
    file_import_maps: dict[str, dict[str, str]] = {}
    file_local_symbols: dict[str, dict[str, str]] = {}
    file_module_aliases: dict[str, dict[str, str]] = {}
    file_wildcards: dict[str, list[str]] = {}
    barrel_exports: dict[str, dict[str, str]] = {}
    fn_return_types_by_name: dict[str, str] = {}
    fn_return_types_by_qname: dict[str, str] = {}

    for pf in parsed_files:
        file_import_maps[pf.file_path] = dict(pf.import_map)
        file_module_aliases[pf.file_path] = dict(pf.module_aliases)
        file_wildcards[pf.file_path] = list(pf.wildcard_imports)
        if pf.file_path.endswith("__init__.py") and pf.module_name:
            barrel_exports[pf.module_name] = dict(pf.import_map)

        local_syms: dict[str, str] = {}
        for node in pf.nodes:
            all_nodes.append(node)
            if node.node_type == NodeType.MODULE:
                if pf.module_name:
                    module_to_id[pf.module_name] = node.node_id
            else:
                local_syms.setdefault(node.symbol_name, node.node_id)
                qname_to_ids.setdefault(node.qualified_name, []).append(node.node_id)
                name_to_ids.setdefault(node.symbol_name, []).append(node.node_id)
                if node.node_type == NodeType.CLASS:
                    class_id_by_file_and_name[(node.file_path, node.symbol_name)] = node.node_id
                    class_ids_by_name.setdefault(node.symbol_name, []).append(node.node_id)
                    if node.metadata.get("class_attr_types"):
                        class_attr_types_by_id.setdefault(node.node_id, {}).update(
                            node.metadata["class_attr_types"]
                        )
                elif node.node_type == NodeType.METHOD and node.parent_symbol:
                    cls_id = class_id_by_file_and_name.get((node.file_path, node.parent_symbol))
                    if cls_id:
                        class_methods_by_id.setdefault(cls_id, {})[node.symbol_name] = node.node_id
                        if node.metadata.get("self_attr_types"):
                            class_attr_types_by_id.setdefault(cls_id, {}).update(
                                node.metadata["self_attr_types"]
                            )
                    class_methods_by_class.setdefault(node.parent_symbol, {})[
                        node.symbol_name
                    ] = node.node_id
                if node.node_type in (NodeType.FUNCTION, NodeType.METHOD):
                    ret_t = node.metadata.get("return_type")
                    if ret_t:
                        fn_return_types_by_qname[node.qualified_name] = str(ret_t)
                        fn_return_types_by_name.setdefault(node.symbol_name, str(ret_t))
        file_local_symbols[pf.file_path] = local_syms

    # Follow __init__.py barrel re-exports (e.g. `from pkg import Foo` where `pkg/__init__.py` has `from .sub import Foo`)
    for _fpath, imp_map in file_import_maps.items():
        for alias, fq in list(imp_map.items()):
            if "." in fq:
                pkg_mod, sym = fq.rsplit(".", 1)
                if pkg_mod in barrel_exports and sym in barrel_exports[pkg_mod]:
                    imp_map[alias] = barrel_exports[pkg_mod][sym]

    # Merge wildcard imports (`from mod import *`) into file_local_symbols as fallback
    module_to_file = {pf.module_name: pf.file_path for pf in parsed_files if pf.module_name}
    for fpath, wildcards in file_wildcards.items():
        local_syms = file_local_symbols[fpath]
        for wmod in wildcards:
            src_file = module_to_file.get(wmod)
            if src_file:
                for sym, nid in file_local_symbols.get(src_file, {}).items():
                    if not sym.startswith("_"):
                        local_syms.setdefault(sym, nid)

    # Resolve module-level aliases (e.g., `handler_alias = process_checkout`)
    for fpath, aliases in file_module_aliases.items():
        local_syms = file_local_symbols[fpath]
        imp_map = file_import_maps[fpath]
        for lhs, rhs in aliases.items():
            cur = rhs
            seen = {lhs}
            while cur in aliases and cur not in seen:
                seen.add(cur)
                cur = aliases[cur]
            if cur in local_syms:
                local_syms.setdefault(lhs, local_syms[cur])
            elif cur in imp_map:
                imp_map.setdefault(lhs, imp_map[cur])
            else:
                fq_base, tail = _resolve_import_prefix(cur, imp_map)
                if fq_base is not None:
                    fq = f"{fq_base}.{'.'.join(tail)}" if tail else fq_base
                    imp_map.setdefault(lhs, fq)
                elif cur in qname_to_ids:
                    local_syms.setdefault(lhs, qname_to_ids[cur][0])

    edges: list[CodeEdge] = []
    seen_edges: set[tuple[str, str, str]] = set()

    def add_edge(
        src: str,
        dst: str,
        etype: EdgeType,
        weight: float = 1.0,
        confidence: str = "resolved",
        **metadata: Any,
    ) -> None:
        key = (src, dst, etype.value)
        if key in seen_edges or src == dst:
            return
        seen_edges.add(key)
        edges.append(
            CodeEdge(
                source_id=src,
                target_id=dst,
                edge_type=etype,
                weight=weight,
                confidence=confidence,
                metadata=metadata,
            )
        )

    # 1. CONTAINS and IMPORTS
    for pf in parsed_files:
        mod_id = make_node_id(repo_id, "mod", pf.file_path)
        class_id_by_name = {
            n.symbol_name: n.node_id for n in pf.nodes if n.node_type == NodeType.CLASS
        }
        for node in pf.nodes:
            if node.node_type == NodeType.MODULE:
                continue
            if node.node_type == NodeType.METHOD and node.parent_symbol in class_id_by_name:
                add_edge(class_id_by_name[node.parent_symbol], node.node_id, EdgeType.CONTAINS)
            else:
                add_edge(mod_id, node.node_id, EdgeType.CONTAINS)

        for imp in pf.raw_imports:
            if imp in module_to_id:
                add_edge(mod_id, module_to_id[imp], EdgeType.IMPORTS, confidence="resolved")
            else:
                add_edge(
                    mod_id,
                    make_node_id(repo_id, "ext_mod", imp),
                    EdgeType.IMPORTS,
                    weight=0.5,
                    confidence="external",
                )

    # 2. INHERITS (also track class_parent_ids for MRO method resolution)
    class_parent_ids: dict[str, list[str]] = {}
    for node in all_nodes:
        if node.node_type != NodeType.CLASS:
            continue
        imp_map = file_import_maps.get(node.file_path, {})
        local_syms = file_local_symbols.get(node.file_path, {})
        for base in node.bases:
            targets, conf, reason = _resolve_symbol_refs(
                ref=base,
                local_syms=local_syms,
                imp_map=imp_map,
                qname_to_ids=qname_to_ids,
                name_to_ids=name_to_ids,
            )
            if targets:
                class_parent_ids.setdefault(node.node_id, []).extend(targets)
                w = 1.0 if conf == "resolved" else round(max(0.2, 1.0 / len(targets)), 3)
                for tid in targets:
                    add_edge(
                        node.node_id,
                        tid,
                        EdgeType.INHERITS,
                        weight=w,
                        confidence=conf,
                        uncertain=(conf != "resolved"),
                        uncertainty_label=(
                            "Uncertain (multiple base class matches)" if conf == "ambiguous" else ""
                        ),
                        resolution_reason=reason,
                        candidate_count=len(targets),
                    )
            else:
                add_edge(
                    node.node_id,
                    make_node_id(repo_id, "ext_sym", base),
                    EdgeType.INHERITS,
                    weight=0.5,
                    confidence="external",
                )

    def lookup_method_mro(
        start_class_ids: list[str],
        meth_name: str,
        include_self: bool = True,
    ) -> tuple[list[str], bool]:
        visited: set[str] = set()
        queue: list[tuple[str, int]] = [(cid, 0) for cid in start_class_ids]
        found: list[str] = []
        is_inherited = False
        while queue:
            cid, depth = queue.pop(0)
            if cid in visited:
                continue
            visited.add(cid)
            if include_self or depth > 0:
                mid = class_methods_by_id.get(cid, {}).get(meth_name)
                if mid:
                    found.append(mid)
                    if depth > 0:
                        is_inherited = True
                    continue
            for pid in class_parent_ids.get(cid, []):
                if pid not in visited:
                    queue.append((pid, depth + 1))
        return found, is_inherited

    def lookup_self_attr_type(start_class_id: str, attr_name: str) -> str | None:
        visited: set[str] = set()
        queue: list[str] = [start_class_id]
        while queue:
            cid = queue.pop(0)
            if cid in visited:
                continue
            visited.add(cid)
            tname = class_attr_types_by_id.get(cid, {}).get(attr_name)
            if tname:
                return tname
            queue.extend(class_parent_ids.get(cid, []))
        return None

    def resolve_class_ids(
        type_ref: str,
        local_syms: dict[str, str],
        imp_map: dict[str, str],
    ) -> list[str]:
        if type_ref in local_syms and local_syms[type_ref] in class_methods_by_id:
            return [local_syms[type_ref]]
        fq_base, tail = _resolve_import_prefix(type_ref, imp_map)
        if fq_base is not None:
            fq = f"{fq_base}.{'.'.join(tail)}" if tail else fq_base
            if fq in qname_to_ids:
                return qname_to_ids[fq]
        if type_ref in qname_to_ids:
            return qname_to_ids[type_ref]
        leaf = type_ref.rsplit(".", 1)[-1]
        return list(class_ids_by_name.get(leaf, []))

    # 3. CALLS
    for node in all_nodes:
        if node.node_type not in (NodeType.FUNCTION, NodeType.METHOD):
            continue
        imp_map = file_import_maps.get(node.file_path, {})
        local_syms = file_local_symbols.get(node.file_path, {})
        var_types: dict[str, str] = dict(node.metadata.get("var_types", {}))
        call_assigns: dict[str, str] = node.metadata.get("call_assigns", {})
        local_aliases: dict[str, str] = node.metadata.get("local_aliases", {})
        param_names: set[str] = set(node.metadata.get("param_names", []))

        # Enrich var_types from call return-type annotations (e.g., mgr = get_token_manager())
        for var_name, fn_ref in call_assigns.items():
            if var_name in var_types:
                continue
            fq_base, tail = _resolve_import_prefix(fn_ref, imp_map)
            fq = f"{fq_base}.{'.'.join(tail)}" if (fq_base and tail) else (fq_base or fn_ref)
            ret_t = fn_return_types_by_qname.get(fq) or fn_return_types_by_name.get(fn_ref.rsplit(".", 1)[-1])
            if ret_t:
                var_types[var_name] = ret_t

        owner_class_id = (
            class_id_by_file_and_name.get((node.file_path, node.parent_symbol))
            if node.parent_symbol
            else None
        )

        unresolved_calls: list[dict[str, str]] = []
        dynamic_calls: list[dict[str, str]] = []

        for raw_call_expr in node.calls:
            # Resolve local variable alias if `alias = orig_fn`
            call_expr = raw_call_expr
            head_part, *rest_parts = raw_call_expr.split(".", 1)
            if head_part in local_aliases:
                aliased = local_aliases[head_part]
                call_expr = f"{aliased}.{rest_parts[0]}" if rest_parts else aliased

            # Handle super().method()
            if call_expr.startswith("super(") and ")." in call_expr and owner_class_id:
                meth_name = call_expr.split(").", 1)[1].split(".", 1)[0]
                mids, _ = lookup_method_mro([owner_class_id], meth_name, include_self=False)
                if mids:
                    conf = "resolved" if len(mids) == 1 else "ambiguous"
                    w = 1.0 if len(mids) == 1 else round(max(0.2, 1.0 / len(mids)), 3)
                    for mid in mids:
                        add_edge(
                            node.node_id,
                            mid,
                            EdgeType.CALLS,
                            weight=w,
                            confidence=conf,
                            uncertain=(conf != "resolved"),
                            uncertainty_label="Uncertain (multiple inherited super targets)" if conf == "ambiguous" else "",
                            raw_call=raw_call_expr,
                            resolution_reason="super_method",
                            candidate_count=len(mids),
                        )
                    continue

            # Handle self.method() / cls.method() / self.attr.method()
            if call_expr.startswith(("self.", "cls.", "this.")) and owner_class_id:
                after_self = call_expr.split(".", 1)[1]
                sub_parts = after_self.split(".")
                if len(sub_parts) == 1:
                    mids, is_inh = lookup_method_mro([owner_class_id], sub_parts[0], include_self=True)
                    if mids:
                        conf = "resolved" if len(mids) == 1 else "ambiguous"
                        w = 1.0 if len(mids) == 1 else round(max(0.2, 1.0 / len(mids)), 3)
                        for mid in mids:
                            add_edge(
                                node.node_id,
                                mid,
                                EdgeType.CALLS,
                                weight=w,
                                confidence=conf,
                                uncertain=(conf != "resolved"),
                                raw_call=raw_call_expr,
                                resolution_reason="inherited_self_method" if is_inh else "self_method",
                                candidate_count=len(mids),
                            )
                        continue
                elif len(sub_parts) >= 2:
                    attr_name, meth_name = sub_parts[0], sub_parts[1]
                    attr_type = lookup_self_attr_type(owner_class_id, attr_name)
                    if attr_type:
                        target_cids = resolve_class_ids(attr_type, local_syms, imp_map)
                        if target_cids:
                            mids, _ = lookup_method_mro(target_cids, meth_name, include_self=True)
                            if mids:
                                conf = "resolved" if len(mids) == 1 else "ambiguous"
                                w = 1.0 if len(mids) == 1 else round(max(0.2, 1.0 / len(mids)), 3)
                                for mid in mids:
                                    add_edge(
                                        node.node_id,
                                        mid,
                                        EdgeType.CALLS,
                                        weight=w,
                                        confidence=conf,
                                        uncertain=(conf != "resolved"),
                                        uncertainty_label=(
                                            "Uncertain (multiple class candidates)" if conf == "ambiguous" else ""
                                        ),
                                        raw_call=raw_call_expr,
                                        resolution_reason="self_attr_type",
                                        candidate_count=len(mids),
                                    )
                                continue

            # Detect explicit dynamic Python calls BEFORE static matching
            dyn = _classify_dynamic_call(call_expr, imp_map, param_names, var_types)
            if dyn is not None:
                dyn_kind, dyn_label = dyn
                dynamic_calls.append({"raw_call": raw_call_expr, "reason": dyn_kind, "label": dyn_label})
                unresolved_calls.append({"raw_call": raw_call_expr, "reason": dyn_kind, "label": dyn_label})
                add_edge(
                    node.node_id,
                    make_node_id(repo_id, "unresolved", raw_call_expr),
                    EdgeType.CALLS,
                    weight=0.15,
                    confidence="unresolved",
                    uncertain=True,
                    uncertainty_kind=dyn_kind,
                    uncertainty_label=dyn_label,
                    raw_call=raw_call_expr,
                    resolution_reason=dyn_kind,
                )
                continue

            targets, conf, reason = _resolve_symbol_refs(
                ref=call_expr,
                local_syms=local_syms,
                imp_map=imp_map,
                qname_to_ids=qname_to_ids,
                name_to_ids=name_to_ids,
                var_types=var_types,
                class_methods_by_class=class_methods_by_class,
                class_ids_by_name=class_ids_by_name,
                lookup_method_mro=lookup_method_mro,
                resolve_class_ids=resolve_class_ids,
            )
            if targets:
                w = 1.0 if conf == "resolved" else round(max(0.2, 1.0 / len(targets)), 3)
                is_uncertain = conf != "resolved"
                ulabel = (
                    f"Uncertain (ambiguous dispatch across {len(targets)} candidates)"
                    if conf == "ambiguous"
                    else ""
                )
                for tid in targets:
                    add_edge(
                        node.node_id,
                        tid,
                        EdgeType.CALLS,
                        weight=w,
                        confidence=conf,
                        uncertain=is_uncertain,
                        uncertainty_kind="ambiguous_dispatch" if is_uncertain else "",
                        uncertainty_label=ulabel,
                        raw_call=raw_call_expr,
                        resolution_reason=reason,
                        candidate_count=len(targets),
                        candidates=targets if conf == "ambiguous" else [],
                    )
            elif conf == "unresolved":
                ulabel = "Uncertain (unresolved dynamic/external call)"
                unresolved_calls.append({"raw_call": raw_call_expr, "reason": reason, "label": ulabel})
                add_edge(
                    node.node_id,
                    make_node_id(repo_id, "unresolved", raw_call_expr),
                    EdgeType.CALLS,
                    weight=0.2,
                    confidence="unresolved",
                    uncertain=True,
                    uncertainty_kind="unresolved_dynamic",
                    uncertainty_label=ulabel,
                    raw_call=raw_call_expr,
                    resolution_reason=reason,
                )

        if unresolved_calls:
            node.metadata["unresolved_calls"] = unresolved_calls
        if dynamic_calls:
            node.metadata["dynamic_calls"] = dynamic_calls

    return edges


def _resolve_symbol_refs(
    ref: str,
    local_syms: dict[str, str],
    imp_map: dict[str, str],
    qname_to_ids: dict[str, list[str]],
    name_to_ids: dict[str, list[str]],
    var_types: dict[str, str] | None = None,
    class_methods_by_class: dict[str, dict[str, str]] | None = None,
    class_ids_by_name: dict[str, list[str]] | None = None,
    lookup_method_mro: Any = None,
    resolve_class_ids: Any = None,
) -> tuple[list[str], str, str]:
    if ref in local_syms:
        return [local_syms[ref]], "resolved", "local_symbol"

    parts = ref.split(".")
    head = parts[0]
    tail = parts[1:]

    # Type-annotation / constructor / return-type narrowing
    if var_types and head in var_types and tail:
        annotated_type = var_types[head]
        if annotated_type.rsplit(".", 1)[-1] in PYTHON_BUILTINS:
            return [], "external", "builtin_type_method"
        meth = tail[0]
        if resolve_class_ids is not None and lookup_method_mro is not None:
            cids = resolve_class_ids(annotated_type, local_syms, imp_map)
            if cids:
                mids, _ = lookup_method_mro(cids, meth, include_self=True)
                if len(mids) == 1:
                    return mids, "resolved", "type_annotation"
                if len(mids) > 1:
                    return mids[:8], "ambiguous", "type_annotation_ambiguous"
        if class_methods_by_class and annotated_type in class_methods_by_class:
            mid = class_methods_by_class[annotated_type].get(meth)
            if mid:
                return [mid], "resolved", "type_annotation"
        fq_type_base, type_tail = _resolve_import_prefix(annotated_type, imp_map)
        if fq_type_base is not None:
            fq_cls = f"{fq_type_base}.{'.'.join(type_tail)}" if type_tail else fq_type_base
            fq = f"{fq_cls}.{'.'.join(tail)}"
            if fq in qname_to_ids:
                return [qname_to_ids[fq][0]], "resolved", "type_annotation_import"

    # Longest-prefix import match (handles `import a.b`, `import a.b as c`, `from a.b import c`)
    fq_base, imp_tail = _resolve_import_prefix(ref, imp_map)
    if fq_base is not None:
        fq = f"{fq_base}.{'.'.join(imp_tail)}" if imp_tail else fq_base
        if fq in qname_to_ids:
            return [qname_to_ids[fq][0]], "resolved", "imported_qualified"
        if fq_base in qname_to_ids:
            # Handle `ImportedClass.method()` when method is inherited on base class
            if len(imp_tail) == 1 and lookup_method_mro is not None:
                mids, _ = lookup_method_mro(qname_to_ids[fq_base], imp_tail[0], include_self=True)
                if mids:
                    return mids[:1], "resolved", "imported_class_method"
            return [qname_to_ids[fq_base][0]], "resolved", "imported_symbol"
        return [], "external", "external_import"

    # Direct ClassName.method() in same file or unambiguous class name
    if len(parts) == 2 and parts[0] in local_syms and lookup_method_mro is not None:
        cid = local_syms[parts[0]]
        mids, _ = lookup_method_mro([cid], parts[1], include_self=True)
        if mids:
            return mids[:1], "resolved", "local_class_method"

    if ref in qname_to_ids:
        return [qname_to_ids[ref][0]], "resolved", "qualified_name"

    if head in PYTHON_BUILTINS:
        return [], "external", "builtin"

    leaf = parts[-1]
    candidates = sorted(set(name_to_ids.get(leaf, [])))
    if len(candidates) == 1:
        return candidates, "resolved", "unique_name_match"
    if len(candidates) > 1:
        return candidates[:8], "ambiguous", "multiple_symbol_matches"

    if tail and leaf in COMMON_BUILTIN_METHODS:
        return [], "external", "common_builtin_method"

    return [], "unresolved", "no_static_match"
