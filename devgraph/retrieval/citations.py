"""Citation extraction and verification against retrieved context chunks."""

from __future__ import annotations

import re

from devgraph.models import Citation, NodeType, RetrievedChunk

CODE_CITATION_RE = re.compile(
    r"\[([A-Za-z0-9_./\\-]+\.(?:py|ts|tsx|js|jsx|mjs|cjs|go|java|rs)):(\d+)(?:-(\d+))?\]"
)
COMMIT_CITATION_RE = re.compile(r"\[commit:([0-9a-fA-F]{6,40})\]")


def verify_citations(
    answer: str,
    retrieved_chunks: list[RetrievedChunk],
) -> tuple[list[Citation], bool]:
    """Verify every [file_path:start-end] and [commit:short_hash] in the answer."""
    chunks_by_file: dict[str, list[RetrievedChunk]] = {}
    commit_hashes: set[str] = set()

    for chunk in retrieved_chunks:
        norm_path = chunk.file_path.replace("\\", "/")
        chunks_by_file.setdefault(norm_path, []).append(chunk)
        if chunk.node_type == NodeType.COMMIT:
            commit_hashes.add(chunk.symbol_name.lower())
            if chunk.qualified_name:
                commit_hashes.add(chunk.qualified_name.lower())
                commit_hashes.add(chunk.qualified_name[:7].lower())
        for rc in chunk.recent_commits:
            sh = str(rc.get("short_hash", "")).lower()
            fh = str(rc.get("commit_hash", "")).lower()
            if sh:
                commit_hashes.add(sh)
            if fh:
                commit_hashes.add(fh)
                commit_hashes.add(fh[:7])

    citations: list[Citation] = []
    seen_raw: set[str] = set()

    for m in CODE_CITATION_RE.finditer(answer):
        raw = m.group(0)
        if raw in seen_raw:
            continue
        seen_raw.add(raw)
        fpath = m.group(1).replace("\\", "/")
        start = int(m.group(2))
        end = int(m.group(3)) if m.group(3) else start

        is_valid = False
        for chunk in chunks_by_file.get(fpath, []):
            if chunk.start_line <= end and chunk.end_line >= start:
                is_valid = True
                break

        citations.append(
            Citation(
                raw=raw,
                kind="code",
                target=fpath,
                start_line=start,
                end_line=end,
                verified=is_valid,
            )
        )

    for m in COMMIT_CITATION_RE.finditer(answer):
        raw = m.group(0)
        if raw in seen_raw:
            continue
        seen_raw.add(raw)
        chash = m.group(1).lower()
        is_valid = any(h.startswith(chash) or chash.startswith(h) for h in commit_hashes)
        citations.append(
            Citation(
                raw=raw,
                kind="commit",
                target=chash,
                verified=is_valid,
            )
        )

    all_verified = all(c.verified for c in citations) if citations else True
    return citations, all_verified
