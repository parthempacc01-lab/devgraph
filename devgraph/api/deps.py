"""Dependency container wiring ingestion, storage, graph, retrieval, and LangGraph agent."""

from __future__ import annotations

from dataclasses import dataclass

from devgraph.config import Settings
from devgraph.embeddings.embedder import TextEmbedder, create_embedder
from devgraph.ingestion.pipeline import IngestionPipeline
from devgraph.retrieval.agent import DevGraphAgent
from devgraph.retrieval.hybrid import HybridRetriever
from devgraph.retrieval.reranker import BaseReranker, create_reranker
from devgraph.storage import BaseHybridStore, CodeGraphStore, create_hybrid_store


@dataclass
class DevGraphRuntime:
    settings: Settings
    store: BaseHybridStore
    graph_store: CodeGraphStore
    embedder: TextEmbedder
    reranker: BaseReranker
    pipeline: IngestionPipeline
    retriever: HybridRetriever
    agent: DevGraphAgent

    def close(self) -> None:
        self.store.close()


def create_runtime(settings: Settings | None = None) -> DevGraphRuntime:
    cfg = settings or Settings()
    store = create_hybrid_store(cfg)
    graph_store = CodeGraphStore(graph_path=cfg.graph_path)
    embedder = create_embedder(cfg)
    reranker = create_reranker(cfg)
    pipeline = IngestionPipeline(
        store=store,
        graph_store=graph_store,
        embedder=embedder,
        git_max_commits=cfg.git_max_commits,
    )
    retriever = HybridRetriever(
        store=store,
        graph_store=graph_store,
        embedder=embedder,
        reranker=reranker,
        settings=cfg,
    )
    agent = DevGraphAgent(retriever=retriever, settings=cfg)
    return DevGraphRuntime(
        settings=cfg,
        store=store,
        graph_store=graph_store,
        embedder=embedder,
        reranker=reranker,
        pipeline=pipeline,
        retriever=retriever,
        agent=agent,
    )
