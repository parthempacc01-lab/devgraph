"""LangGraph workflow orchestrating query routing, hybrid GraphRAG, streaming, and citation verification."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any, AsyncIterator, TypedDict

import httpx
from langgraph.graph import END, StateGraph

from devgraph.config import Settings
from devgraph.models import (
    Citation,
    NodeType,
    QueryCategory,
    QueryResponse,
    RetrievedChunk,
    SearchFilters,
)
from devgraph.observability import StageTraceRecorder, trace_id_var
from devgraph.retrieval.citations import verify_citations
from devgraph.retrieval.hybrid import HybridRetriever
from devgraph.retrieval.router import classify_query, extract_target_symbols

logger = logging.getLogger(__name__)


class DevGraphState(TypedDict, total=False):
    query: str
    repo_id: str
    filters: SearchFilters | None
    tracer: StageTraceRecorder
    category: QueryCategory
    target_symbols: list[str]
    candidates: list[RetrievedChunk]
    top_chunks: list[RetrievedChunk]
    blast_radius: dict[str, Any]
    should_abstain: bool
    answer: str
    citations: list[Citation]
    all_citations_verified: bool
    stage_latencies_ms: dict[str, float]
    started_at: float


class DevGraphAgent:
    """LangGraph-powered code intelligence agent with strict citation guardrails."""

    def __init__(self, retriever: HybridRetriever, settings: Settings) -> None:
        self.retriever = retriever
        self.settings = settings
        self._graph = self._compile_graph()

    def _compile_graph(self):
        builder = StateGraph(DevGraphState)
        builder.add_node("classify", self._node_classify)
        builder.add_node("retrieve_and_rerank", self._node_retrieve_and_rerank)
        builder.add_node("generate", self._node_generate)
        builder.add_node("verify", self._node_verify)

        builder.set_entry_point("classify")
        builder.add_edge("classify", "retrieve_and_rerank")
        builder.add_edge("retrieve_and_rerank", "generate")
        builder.add_edge("generate", "verify")
        builder.add_edge("verify", END)
        return builder.compile()

    async def _node_classify(self, state: DevGraphState) -> dict[str, Any]:
        query = state["query"]
        return {
            "category": classify_query(query),
            "target_symbols": extract_target_symbols(query),
        }

    async def _node_retrieve_and_rerank(self, state: DevGraphState) -> dict[str, Any]:
        res = await self.retriever.retrieve_and_rerank(
            query=state["query"],
            repo_id=state.get("repo_id", "default"),
            filters=state.get("filters"),
            tracer=state.get("tracer"),
        )
        return {
            "category": res.category,
            "target_symbols": res.target_symbols,
            "candidates": res.candidates,
            "top_chunks": res.top_chunks,
            "blast_radius": res.blast_radius,
            "should_abstain": res.should_abstain,
            "stage_latencies_ms": res.stage_latencies_ms,
        }

    async def _node_generate(self, state: DevGraphState) -> dict[str, Any]:
        tracer = state.get("tracer")
        t0 = time.perf_counter()
        top_chunks = state.get("top_chunks", [])
        should_abstain = state.get("should_abstain", False)
        latencies = dict(state.get("stage_latencies_ms", {}))

        def _do_extractive() -> str:
            return self._generate_extractive(
                query=state["query"],
                category=state["category"],
                chunks=top_chunks,
                blast_radius=state.get("blast_radius", {}),
            )

        if should_abstain or not top_chunks:
            answer = (
                "Insufficient evidence in the indexed repository to answer this question. "
                "No matching symbols, files, or commits were found in the retrieved context."
            )
            latencies["generate_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            return {"answer": answer, "stage_latencies_ms": latencies}

        if tracer:
            with tracer.stage("generate", backend=self.settings.llm_backend):
                answer = await self._run_generation(state, top_chunks, _do_extractive)
        else:
            answer = await self._run_generation(state, top_chunks, _do_extractive)

        latencies["generate_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return {"answer": answer, "stage_latencies_ms": latencies}

    async def _run_generation(
        self,
        state: DevGraphState,
        top_chunks: list[RetrievedChunk],
        extractive_fn: Any,
    ) -> str:
        if self.settings.llm_backend == "ollama":
            try:
                return await self._generate_with_ollama(
                    query=state["query"],
                    category=state["category"],
                    chunks=top_chunks,
                    blast_radius=state.get("blast_radius", {}),
                )
            except Exception as exc:
                logger.warning("Ollama generation failed (%s); falling back to grounded extractive synthesis", exc)
        return extractive_fn()

    async def _node_verify(self, state: DevGraphState) -> dict[str, Any]:
        tracer = state.get("tracer")
        answer = state.get("answer", "")
        chunks = state.get("top_chunks", [])
        if tracer:
            with tracer.stage("verify_citations") as attrs:
                citations, all_verified = verify_citations(answer, chunks)
                attrs["num_citations"] = len(citations)
                attrs["all_verified"] = all_verified
        else:
            citations, all_verified = verify_citations(answer, chunks)
        return {
            "citations": citations,
            "all_citations_verified": all_verified,
        }

    def _build_ollama_messages(
        self,
        query: str,
        category: QueryCategory,
        chunks: list[RetrievedChunk],
        blast_radius: dict[str, Any],
    ) -> list[dict[str, str]]:
        context_blocks: list[str] = []
        for idx, chunk in enumerate(chunks, start=1):
            cite = (
                f"[commit:{chunk.symbol_name}]"
                if chunk.node_type == NodeType.COMMIT
                else f"[{chunk.file_path}:{chunk.start_line}-{chunk.end_line}]"
            )
            block = (
                f"--- Evidence {idx} {cite} ({chunk.node_type.value}: {chunk.qualified_name}) ---\n"
                f"{chunk.enriched_text or chunk.code_text}"
            )
            if chunk.recent_commits:
                c_refs = ", ".join(
                    f"[commit:{c['short_hash']}] ({c.get('timestamp', '')}: {c.get('message', '')})"
                    for c in chunk.recent_commits
                )
                block += f"\nRecent commits: {c_refs}"
            context_blocks.append(block)

        blast_info = ""
        if blast_radius.get("found"):
            callers = ", ".join(
                f"{u['symbol_name']} ({u['file_path']})"
                for u in blast_radius.get("upstream_callers", [])[:8]
            )
            blast_info = (
                f"\nGraph Blast Radius for {blast_radius.get('symbol_name')}: "
                f"upstream callers = [{callers or 'none'}]"
            )

        system_prompt = (
            "You are DevGraph, a precision codebase intelligence assistant. "
            "Answer ONLY using the provided evidence. "
            "Format your response in three short sections: "
            "1) **Direct Answer** (1-2 sentences), "
            "2) **Evidence & Citations** (bullets with [file_path:start_line-end_line] or [commit:short_hash]), "
            "3) **Related Symbols** (key callers, callees, or uncertain dynamic calls). "
            "If the evidence does not support answering the question, explicitly abstain."
        )
        user_prompt = (
            f"Query Type: {category.value}\n"
            f"Question: {query}\n"
            f"{blast_info}\n\n"
            + "\n\n".join(context_blocks)
        )
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

    async def _generate_with_ollama(
        self,
        query: str,
        category: QueryCategory,
        chunks: list[RetrievedChunk],
        blast_radius: dict[str, Any],
    ) -> str:
        messages = self._build_ollama_messages(query, category, chunks, blast_radius)
        async with httpx.AsyncClient(timeout=45.0) as client:
            resp = await client.post(
                f"{self.settings.ollama_base_url.rstrip('/')}/api/chat",
                json={
                    "model": self.settings.ollama_model,
                    "stream": False,
                    "messages": messages,
                },
            )
            resp.raise_for_status()
            data = resp.json()
            return str(data["message"]["content"]).strip()

    async def _stream_with_ollama(
        self,
        query: str,
        category: QueryCategory,
        chunks: list[RetrievedChunk],
        blast_radius: dict[str, Any],
    ) -> AsyncIterator[str]:
        messages = self._build_ollama_messages(query, category, chunks, blast_radius)
        async with httpx.AsyncClient(timeout=60.0) as client:
            async with client.stream(
                "POST",
                f"{self.settings.ollama_base_url.rstrip('/')}/api/chat",
                json={
                    "model": self.settings.ollama_model,
                    "stream": True,
                    "messages": messages,
                },
            ) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line:
                        continue
                    payload = json.loads(line)
                    tok = payload.get("message", {}).get("content", "")
                    if tok:
                        yield str(tok)

    @staticmethod
    def _generate_extractive(
        query: str,
        category: QueryCategory,
        chunks: list[RetrievedChunk],
        blast_radius: dict[str, Any],
    ) -> str:
        primary = chunks[0]
        # 1. Direct Answer
        if primary.node_type == NodeType.COMMIT:
            direct = (
                f"**Direct Answer**: Commit `{primary.symbol_name}` ({primary.docstring or 'change'}) "
                f"is the primary match [commit:{primary.symbol_name}]."
            )
        elif blast_radius.get("found"):
            impacted = blast_radius.get("total_impacted", 0)
            direct = (
                f"**Direct Answer**: `{blast_radius.get('symbol_name')}` "
                f"[{primary.file_path}:{primary.start_line}-{primary.end_line}] has {impacted} "
                f"upstream impacted symbol(s) across the call/inheritance graph."
            )
        else:
            doc_hint = f" — {primary.docstring.splitlines()[0]}" if primary.docstring else ""
            direct = (
                f"**Direct Answer**: `{primary.qualified_name or primary.symbol_name}` is defined in "
                f"[{primary.file_path}:{primary.start_line}-{primary.end_line}]{doc_hint}."
            )

        lines: list[str] = [direct, "", "**Evidence & Citations**:"]

        if blast_radius.get("found"):
            upstream = blast_radius.get("upstream_callers", [])
            downstream = blast_radius.get("downstream_callees", [])
            up_names = ", ".join(
                f"`{u['symbol_name']}` ({u['file_path']}"
                + (" [uncertain]" if u.get("confidence") != "resolved" else "")
                + ")"
                for u in upstream[:6]
            )
            down_names = ", ".join(
                f"`{d['symbol_name']}` ({d['file_path']}"
                + (" [uncertain]" if d.get("confidence") != "resolved" else "")
                + ")"
                for d in downstream[:6]
            )
            lines.append(
                f"- **Blast Radius (`{blast_radius.get('symbol_name')}`)**: "
                f"{blast_radius.get('total_impacted', 0)} impacted upstream symbols ({up_names or 'none'}); "
                f"direct/transitive dependencies: {down_names or 'none'}."
            )
            unres = blast_radius.get("unresolved_links", [])
            ambig = blast_radius.get("ambiguous_links", [])
            if unres or ambig:
                notes = [f"`{u.get('raw_call')}` ({u.get('uncertainty_label') or u.get('reason')})" for u in unres[:3]]
                notes += [f"`{a.get('symbol_name')}` (uncertain/ambiguous)" for a in ambig[:3]]
                lines.append(f"- **Uncertain / Dynamic Calls**: {'; '.join(notes)}")

        for chunk in chunks[:5]:
            if chunk.node_type == NodeType.COMMIT:
                lines.append(
                    f"- **Commit `{chunk.symbol_name}`** [commit:{chunk.symbol_name}]: "
                    f"{chunk.docstring or chunk.code_text.splitlines()[0]}"
                )
            else:
                first_sig = chunk.code_text.strip().splitlines()[0] if chunk.code_text.strip() else chunk.symbol_name
                commit_note = ""
                if chunk.recent_commits:
                    rc = chunk.recent_commits[0]
                    commit_note = f" | Last modified in [commit:{rc['short_hash']}] ({rc.get('message', '')})"
                lines.append(
                    f"- **`{chunk.symbol_name}`** [{chunk.file_path}:{chunk.start_line}-{chunk.end_line}]: "
                    f"`{first_sig[:100]}`{commit_note}"
                )

        related: list[str] = []
        seen_rel = {primary.symbol_name}
        for chunk in chunks[1:5]:
            if chunk.symbol_name not in seen_rel:
                seen_rel.add(chunk.symbol_name)
                related.append(f"`{chunk.symbol_name}` ({chunk.file_path})")
        if related:
            lines.append("")
            lines.append(f"**Related Symbols**: {', '.join(related)}")

        return "\n".join(lines)

    async def aquery(
        self,
        query: str,
        repo_id: str = "default",
        filters: SearchFilters | None = None,
    ) -> QueryResponse:
        t0 = time.perf_counter()
        tracer = StageTraceRecorder(trace_id=trace_id_var.get() or None)
        final_state = await self._graph.ainvoke(
            {
                "query": query,
                "repo_id": repo_id,
                "filters": filters,
                "tracer": tracer,
                "started_at": t0,
            }
        )
        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        top_chunks: list[RetrievedChunk] = final_state.get("top_chunks", [])
        blast_radius: dict[str, Any] = final_state.get("blast_radius", {})
        graph_confidence, unresolved_links = _summarize_graph_confidence(top_chunks, blast_radius)
        logger.info(
            "query_completed",
            extra={
                "extra_fields": {
                    "repo_id": repo_id,
                    "category": final_state["category"].value,
                    "abstained": bool(final_state.get("should_abstain", False)),
                    "latency_ms": total_ms,
                    "stage_latencies_ms": final_state.get("stage_latencies_ms", {}),
                }
            },
        )
        return QueryResponse(
            query=query,
            repo_id=repo_id,
            category=final_state["category"],
            answer=final_state["answer"],
            abstained=bool(final_state.get("should_abstain", False)),
            citations=final_state.get("citations", []),
            all_citations_verified=bool(final_state.get("all_citations_verified", True)),
            retrieved_chunks=top_chunks,
            blast_radius=blast_radius,
            graph_confidence=graph_confidence,
            unresolved_links=unresolved_links,
            filters=filters,
            trace_id=tracer.trace_id,
            latency_ms=total_ms,
            stage_latencies_ms=final_state.get("stage_latencies_ms", {}),
        )

    async def astream_query(
        self,
        query: str,
        repo_id: str = "default",
        filters: SearchFilters | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Yield typed SSE events across classify -> retrieve -> token stream -> verify."""
        t0 = time.perf_counter()
        tracer = StageTraceRecorder(trace_id=trace_id_var.get() or None)

        cat = classify_query(query)
        target_symbols = extract_target_symbols(query)
        yield {
            "event": "stage",
            "data": {
                "stage": "classify",
                "category": cat.value,
                "target_symbols": target_symbols,
                "trace_id": tracer.trace_id,
            },
        }

        res = await self.retriever.retrieve_and_rerank(
            query=query,
            repo_id=repo_id,
            filters=filters,
            tracer=tracer,
        )
        graph_confidence, unresolved_links = _summarize_graph_confidence(
            res.top_chunks, res.blast_radius
        )
        yield {
            "event": "retrieval",
            "data": {
                "category": res.category.value,
                "abstained": res.should_abstain,
                "chunks": [c.model_dump() for c in res.top_chunks],
                "blast_radius": res.blast_radius,
                "graph_confidence": graph_confidence,
                "unresolved_links": unresolved_links,
                "stage_latencies_ms": res.stage_latencies_ms,
                "trace_id": tracer.trace_id,
            },
        }

        t_gen = time.perf_counter()
        latencies = dict(res.stage_latencies_ms)
        answer_parts: list[str] = []

        if res.should_abstain or not res.top_chunks:
            answer = (
                "Insufficient evidence in the indexed repository to answer this question. "
                "No matching symbols, files, or commits were found in the retrieved context."
            )
            answer_parts.append(answer)
            yield {"event": "token", "data": {"token": answer}}
        elif self.settings.llm_backend == "ollama":
            try:
                async for tok in self._stream_with_ollama(
                    query=query,
                    category=res.category,
                    chunks=res.top_chunks,
                    blast_radius=res.blast_radius,
                ):
                    answer_parts.append(tok)
                    yield {"event": "token", "data": {"token": tok}}
                answer = "".join(answer_parts).strip()
            except Exception as exc:
                logger.warning("Ollama streaming failed (%s); falling back to extractive", exc)
                answer = self._generate_extractive(query, res.category, res.top_chunks, res.blast_radius)
                for line in answer.splitlines(keepends=True):
                    yield {"event": "token", "data": {"token": line}}
        else:
            answer = self._generate_extractive(query, res.category, res.top_chunks, res.blast_radius)
            for line in answer.splitlines(keepends=True):
                yield {"event": "token", "data": {"token": line}}
                await asyncio.sleep(0)

        latencies["generate_ms"] = round((time.perf_counter() - t_gen) * 1000.0, 2)
        citations, all_verified = verify_citations(answer, res.top_chunks)
        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        final_resp = QueryResponse(
            query=query,
            repo_id=repo_id,
            category=res.category,
            answer=answer,
            abstained=res.should_abstain,
            citations=citations,
            all_citations_verified=all_verified,
            retrieved_chunks=res.top_chunks,
            blast_radius=res.blast_radius,
            graph_confidence=graph_confidence,
            unresolved_links=unresolved_links,
            filters=filters,
            trace_id=tracer.trace_id,
            latency_ms=total_ms,
            stage_latencies_ms=latencies,
        )
        yield {"event": "done", "data": final_resp.model_dump()}

    def query(
        self,
        query: str,
        repo_id: str = "default",
        filters: SearchFilters | None = None,
    ) -> QueryResponse:
        return asyncio.run(self.aquery(query=query, repo_id=repo_id, filters=filters))


def _summarize_graph_confidence(
    chunks: list[RetrievedChunk],
    blast_radius: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    counts = {"resolved": 0, "ambiguous": 0, "external": 0, "unresolved": 0}
    unresolved: list[dict[str, Any]] = []
    seen_unres: set[tuple[str, str]] = set()

    for chunk in chunks:
        for link in chunk.graph_links:
            conf = str(link.get("confidence", "resolved"))
            if conf in counts:
                counts[conf] += 1
            if conf == "unresolved":
                raw = str(link.get("raw_call") or link.get("target_symbol") or "")
                key = (chunk.node_id, raw)
                if key not in seen_unres:
                    seen_unres.add(key)
                    unresolved.append(
                        {
                            "source_id": chunk.node_id,
                            "source_symbol": chunk.symbol_name,
                            "file_path": chunk.file_path,
                            "raw_call": raw,
                            "uncertain": True,
                            "uncertainty_label": link.get("uncertainty_label") or "Uncertain (unresolved/dynamic call)",
                            "reason": link.get("resolution_reason") or "no_static_match",
                        }
                    )

    for item in blast_radius.get("unresolved_links", []):
        key = (str(item.get("source_id", "")), str(item.get("raw_call", "")))
        if key not in seen_unres:
            seen_unres.add(key)
            unresolved.append(item)
            counts["unresolved"] += 1

    total = sum(counts.values())
    mean_conf = (
        round(sum(c.confidence for c in chunks) / len(chunks), 3) if chunks else 1.0
    )
    return {
        "counts": counts,
        "total_links_inspected": total,
        "mean_chunk_confidence": mean_conf,
        "has_ambiguity": counts["ambiguous"] > 0,
        "has_unresolved": len(unresolved) > 0,
    }, unresolved
