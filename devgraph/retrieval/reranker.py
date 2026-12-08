"""Cross-encoder reranking (INT8 ONNX BAAI/bge-reranker-base + fast heuristic fallback)."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from devgraph.config import Settings
from devgraph.embeddings.embedder import tokenize_code
from devgraph.models import NodeType, QueryCategory, RetrievedChunk
from devgraph.retrieval.router import extract_target_symbols

logger = logging.getLogger(__name__)

IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{1,}")
RERANK_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "how", "if", "in", "is", "it", "of", "on", "or", "that",
    "the", "this", "to", "was", "what", "when", "where", "which", "who", "why",
    "with", "show", "me", "find", "locate", "defined", "definition", "implemented",
    "work", "works", "used", "using", "change", "changed", "changes", "breaks",
    "recent", "recently", "commit", "commits", "function", "method", "class",
}


def estimate_tokens(text: str) -> int:
    """Fast token count approximation (~4 chars per token for code/English)."""
    return max(1, (len(text) + 3) // 4)


def apply_token_budget(
    chunks: list[RetrievedChunk],
    top_k: int = 5,
    max_context_tokens: int = 3500,
) -> list[RetrievedChunk]:
    """Keep up to top_k deduplicated chunks without exceeding max_context_tokens."""
    finer_files = {
        c.file_path
        for c in chunks
        if c.node_type in (NodeType.FUNCTION, NodeType.METHOD, NodeType.CLASS)
    }
    selected: list[RetrievedChunk] = []
    seen_keys: set[tuple[str, str, int]] = set()
    used_tokens = 0
    for chunk in chunks:
        if len(selected) >= top_k:
            break
        # Skip redundant module-level blobs when a finer-grained symbol from the same file is present
        if chunk.node_type == NodeType.MODULE and chunk.file_path in finer_files and len(chunks) > top_k:
            continue
        dedup_key = (chunk.file_path, chunk.symbol_name, chunk.start_line)
        if dedup_key in seen_keys:
            continue
        text = chunk.enriched_text or chunk.code_text
        cost = estimate_tokens(text)
        if selected and used_tokens + cost > max_context_tokens:
            continue
        seen_keys.add(dedup_key)
        selected.append(chunk)
        used_tokens += cost
    return selected


class BaseReranker(Protocol):
    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int = 5,
        max_context_tokens: int = 3500,
        category: QueryCategory | None = None,
        blast_radius: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]: ...


class HeuristicCrossEncoderReranker:
    """Zero-dependency local reranker combining exact symbol, lexical interaction, graph, and RRF signals."""

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int = 5,
        max_context_tokens: int = 3500,
        category: QueryCategory | None = None,
        blast_radius: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        if not candidates:
            return []

        q_tokens = {
            t for t in tokenize_code(query) if t not in RERANK_STOPWORDS and len(t) >= 2
        }
        target_idents = {s.lower() for s in extract_target_symbols(query)}
        target_leaf_idents = {s.split(".")[-1] for s in target_idents}
        # Include meaningful non-stopword query words >= 4 chars as secondary identifiers
        q_words = {
            m.group(0).lower()
            for m in IDENT_RE.finditer(query)
            if m.group(0).lower() not in RERANK_STOPWORDS and len(m.group(0)) >= 4
        }
        max_rrf = max((c.score for c in candidates), default=1.0) or 1.0

        blast_ids: set[str] = set()
        if blast_radius and blast_radius.get("found"):
            if blast_radius.get("root"):
                blast_ids.add(str(blast_radius["root"]))
            for key in ("upstream_callers", "downstream_callees", "subclasses"):
                for item in blast_radius.get(key, []):
                    nid = item.get("node_id")
                    if nid:
                        blast_ids.add(str(nid))

        finer_files = {
            c.file_path
            for c in candidates
            if c.node_type in (NodeType.FUNCTION, NodeType.METHOD, NodeType.CLASS)
        }

        scored: list[RetrievedChunk] = []
        for rank_idx, c in enumerate(candidates):
            sym_low = c.symbol_name.lower()
            qname_low = c.qualified_name.lower()
            text = (c.enriched_text or c.code_text).lower()
            doc_tokens = set(tokenize_code(text))

            overlap = len(q_tokens & doc_tokens) / max(1, len(q_tokens)) if q_tokens else 0.0
            # Prioritize explicit code identifiers (qualified, snake_case, CamelCase, or backticked)
            is_qualified_exact = any(
                qname_low == t or qname_low.endswith(f".{t}") for t in target_idents
            )
            is_exact_sym = (
                sym_low in target_idents
                or sym_low in target_leaf_idents
                or sym_low in q_words
                or is_qualified_exact
            )
            exact_sym = 1.0 if is_exact_sym else 0.0
            partial_sym = (
                0.45
                if (
                    any(tok in qname_low for tok in target_idents)
                    or any(tok in qname_low for tok in target_leaf_idents)
                )
                else 0.0
            )
            sym_signal = (0.20 if category == QueryCategory.SYMBOL else 0.16) * max(
                exact_sym, partial_sym
            )

            multi_channel_bonus = 0.045 * max(0, len(c.sources) - 1)

            if c.node_id in blast_ids:
                graph_signal = 0.10 if category == QueryCategory.STRUCTURAL else 0.05
            elif "graph_1hop" in c.sources:
                graph_signal = 0.07 if category == QueryCategory.STRUCTURAL else 0.03
            else:
                graph_signal = 0.0

            if category == QueryCategory.TEMPORAL:
                if "temporal" in c.sources or c.node_type == NodeType.COMMIT:
                    temporal_signal = 0.12
                elif c.recent_commits:
                    temporal_signal = 0.05
                else:
                    temporal_signal = 0.0
            elif category in (QueryCategory.STRUCTURAL, QueryCategory.SYMBOL):
                # Do not let standalone commit nodes displace callers/callees/definitions
                temporal_signal = -0.08 if c.node_type == NodeType.COMMIT else 0.0
            else:
                temporal_signal = -0.04 if c.node_type == NodeType.COMMIT else 0.0

            if c.node_type == NodeType.MODULE and c.file_path in finer_files and not is_exact_sym:
                granularity_adj = -0.06
            elif c.node_type in (NodeType.FUNCTION, NodeType.METHOD, NodeType.CLASS):
                granularity_adj = 0.03
            else:
                granularity_adj = 0.0

            rrf_weight = 0.62 if category in (QueryCategory.STRUCTURAL, QueryCategory.SYMBOL) else 0.68
            rrf_signal = rrf_weight * (c.score / max_rrf)
            lexical_signal = 0.11 * overlap
            rank_prior = 0.02 * (1.0 / (1.0 + 0.25 * rank_idx))

            cross_score = (
                rrf_signal
                + sym_signal
                + lexical_signal
                + multi_channel_bonus
                + graph_signal
                + temporal_signal
                + granularity_adj
                + rank_prior
            )
            copy = c.model_copy(deep=True)
            copy.rerank_score = round(float(cross_score), 6)
            copy.score_breakdown = {
                "rrf": round(float(rrf_signal), 4),
                "symbol_match": round(float(sym_signal), 4),
                "lexical_overlap": round(float(lexical_signal), 4),
                "channel_consensus": round(float(multi_channel_bonus), 4),
                "graph_signal": round(float(graph_signal), 4),
                "temporal_signal": round(float(temporal_signal), 4),
                "granularity": round(float(granularity_adj), 4),
                "rerank_total": round(float(cross_score), 4),
            }
            scored.append(copy)

        scored.sort(key=lambda c: c.rerank_score or 0.0, reverse=True)
        selected = apply_token_budget(scored, top_k=top_k, max_context_tokens=max_context_tokens)
        for rank_pos, item in enumerate(selected, start=1):
            bd = item.score_breakdown
            top_factors = sorted(
                ((k, v) for k, v in bd.items() if k != "rerank_total" and v > 0.0),
                key=lambda kv: kv[1],
                reverse=True,
            )[:3]
            factor_str = ", ".join(f"{k} +{v:.3f}" for k, v in top_factors)
            item.why_matched = list(item.why_matched) + [
                f"Reranked #{rank_pos} (score={item.rerank_score:.3f}"
                + (f"; {factor_str}" if factor_str else "")
                + ")"
            ]
        return selected


class OnnxInt8Reranker:
    """INT8 ONNX Runtime inference for BAAI/bge-reranker-base (<40ms CPU reranking)."""

    def __init__(self, onnx_path: Path, tokenizer_dir: Path, max_length: int = 512) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(onnx_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        tok_file = tokenizer_dir / "tokenizer.json"
        self.tokenizer = Tokenizer.from_file(str(tok_file))
        self.tokenizer.enable_truncation(max_length=max_length)
        self.tokenizer.enable_padding(length=max_length)
        self.input_names = {inp.name for inp in self.session.get_inputs()}

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int = 5,
        max_context_tokens: int = 3500,
        category: QueryCategory | None = None,
        blast_radius: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        if not candidates:
            return []

        pairs = [(query, (c.enriched_text or c.code_text)[:2000]) for c in candidates]
        encodings = self.tokenizer.encode_batch(pairs)
        input_ids = np.array([e.ids for e in encodings], dtype=np.int64)
        attention_mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)

        feed: dict[str, np.ndarray] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if "token_type_ids" in self.input_names:
            feed["token_type_ids"] = np.array([e.type_ids for e in encodings], dtype=np.int64)

        logits = self.session.run(None, feed)[0]
        raw_scores = np.squeeze(logits, axis=-1) if logits.ndim > 1 else logits
        # Sigmoid normalization to [0, 1]
        probs = 1.0 / (1.0 + np.exp(-np.clip(raw_scores, -20.0, 20.0)))

        scored: list[RetrievedChunk] = []
        for c, prob in zip(candidates, probs, strict=True):
            copy = c.model_copy(deep=True)
            copy.rerank_score = round(float(prob), 6)
            scored.append(copy)

        scored.sort(key=lambda c: c.rerank_score or 0.0, reverse=True)
        return apply_token_budget(scored, top_k=top_k, max_context_tokens=max_context_tokens)


def create_reranker(settings: Settings) -> BaseReranker:
    if (
        settings.reranker_backend == "onnx_int8"
        and settings.reranker_onnx_path.exists()
        and (settings.reranker_tokenizer_path / "tokenizer.json").exists()
    ):
        try:
            return OnnxInt8Reranker(
                onnx_path=settings.reranker_onnx_path,
                tokenizer_dir=settings.reranker_tokenizer_path,
            )
        except Exception as exc:
            logger.warning("Failed loading INT8 ONNX reranker (%s); using heuristic fallback", exc)
    return HeuristicCrossEncoderReranker()
