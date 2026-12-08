"""In-memory / disk-persisted IVF-Flat ANN vector index for fast SQLite dense retrieval."""

from __future__ import annotations

import json
import math
import threading
from pathlib import Path
from typing import Any

import numpy as np


def _normalize_rows(mat: np.ndarray) -> np.ndarray:
    if mat.size == 0:
        return mat
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return (mat / norms).astype(np.float32, copy=False)


class IVFFlatRepoIndex:
    """Spherical IVF-Flat approximate nearest-neighbor index for a single repository."""

    EXACT_THRESHOLD = 512

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim
        self.vectors: np.ndarray = np.empty((0, dim), dtype=np.float32)
        self.node_ids: list[str] = []
        self.node_types: list[str] = []
        self.languages: list[str] = []
        self.file_paths: list[str] = []
        self.id_to_row: dict[str, int] = {}
        self.tombstones: set[int] = set()

        self.centroids: np.ndarray | None = None
        self.buckets: list[list[int]] = []
        self._dirty_ops: int = 0

    @property
    def active_count(self) -> int:
        return len(self.node_ids) - len(self.tombstones)

    def build_clusters(self, nlist: int | None = None, n_iters: int = 6, seed: int = 42) -> None:
        """Compact tombstones and train spherical k-means IVF centroids."""
        if self.tombstones:
            self._compact()

        n = len(self.node_ids)
        if n < self.EXACT_THRESHOLD:
            self.centroids = None
            self.buckets = []
            self._dirty_ops = 0
            return

        k = nlist or min(256, max(16, int(math.sqrt(n))))
        k = min(k, n)
        rng = np.random.default_rng(seed)

        # Subsample for fast k-means training at 100k+ scale
        sample_size = min(n, max(4096, k * 64))
        if n > sample_size:
            sample_idx = rng.choice(n, size=sample_size, replace=False)
            train_vecs = self.vectors[sample_idx]
        else:
            train_vecs = self.vectors

        # K-means++ seeding on normalized vectors for tighter Voronoi partitions
        n_train = len(train_vecs)
        first_idx = int(rng.integers(0, n_train))
        centroid_indices = [first_idx]
        min_dists = np.full(n_train, np.inf, dtype=np.float32)
        for _ in range(1, k):
            last_c = train_vecs[centroid_indices[-1]]
            # Cosine distance = 1 - dot_product (vectors are unit-normalized)
            dists = 1.0 - (train_vecs @ last_c)
            np.minimum(min_dists, np.maximum(dists, 0.0), out=min_dists)
            total_d = float(np.sum(min_dists))
            if total_d <= 0.0 or not math.isfinite(total_d):
                remaining = [idx for idx in range(n_train) if idx not in centroid_indices]
                next_idx = int(rng.choice(remaining)) if remaining else int(rng.integers(0, n_train))
            else:
                probs = min_dists / total_d
                next_idx = int(rng.choice(n_train, p=probs))
            centroid_indices.append(next_idx)
        centroids = train_vecs[centroid_indices].copy()

        for _ in range(max(n_iters, 10)):
            sims = train_vecs @ centroids.T
            assign = np.argmax(sims, axis=1)
            new_centroids = np.zeros_like(centroids)
            np.add.at(new_centroids, assign, train_vecs)
            counts = np.bincount(assign, minlength=k)
            empty = counts == 0
            if np.any(empty):
                refill = rng.choice(len(train_vecs), size=int(np.sum(empty)), replace=False)
                new_centroids[empty] = train_vecs[refill]
            centroids = _normalize_rows(new_centroids)

        # Assign all vectors to nearest centroid and reorder arrays by cluster for contiguous slice reads
        assign_all = np.empty(n, dtype=np.int32)
        chunk_size = 16384
        for start in range(0, n, chunk_size):
            end = min(n, start + chunk_size)
            sims = self.vectors[start:end] @ centroids.T
            assign_all[start:end] = np.argmax(sims, axis=1)

        order = np.argsort(assign_all, kind="mergesort")
        self.vectors = np.ascontiguousarray(self.vectors[order])
        self.node_ids = [self.node_ids[i] for i in order.tolist()]
        self.node_types = [self.node_types[i] for i in order.tolist()]
        self.languages = [self.languages[i] for i in order.tolist()]
        self.file_paths = [self.file_paths[i] for i in order.tolist()]
        self.id_to_row = {nid: idx for idx, nid in enumerate(self.node_ids)}

        sorted_assign = assign_all[order]
        counts = np.bincount(sorted_assign, minlength=k)
        buckets: list[list[int]] = []
        offset = 0
        for c in counts.tolist():
            buckets.append([offset, offset + c])
            offset += c

        self.centroids = centroids
        self.buckets = buckets
        self._dirty_ops = 0

    def _compact(self) -> None:
        keep_idx = [i for i in range(len(self.node_ids)) if i not in self.tombstones]
        if not keep_idx:
            self.vectors = np.empty((0, self.dim), dtype=np.float32)
            self.node_ids = []
            self.node_types = []
            self.languages = []
            self.file_paths = []
            self.id_to_row = {}
            self.tombstones = set()
            self.centroids = None
            self.buckets = []
            return
        self.vectors = self.vectors[keep_idx]
        self.node_ids = [self.node_ids[i] for i in keep_idx]
        self.node_types = [self.node_types[i] for i in keep_idx]
        self.languages = [self.languages[i] for i in keep_idx]
        self.file_paths = [self.file_paths[i] for i in keep_idx]
        self.id_to_row = {nid: idx for idx, nid in enumerate(self.node_ids)}
        self.tombstones = set()
        self.centroids = None
        self.buckets = []

    def upsert(
        self,
        entries: list[tuple[str, str, str, str]],  # (node_id, node_type, language, file_path)
        embeddings: np.ndarray,
    ) -> None:
        if not entries:
            return
        vecs = _normalize_rows(np.asarray(embeddings, dtype=np.float32))
        if vecs.ndim == 1:
            vecs = vecs.reshape(1, -1)
        if vecs.shape[1] != self.dim:
            self.dim = int(vecs.shape[1])

        append_rows: list[int] = []
        append_vecs: list[np.ndarray] = []

        base_rows = len(self.vectors)
        for idx, (nid, ntype, lang, fpath) in enumerate(entries):
            vec = vecs[idx]
            if nid in self.id_to_row:
                row = self.id_to_row[nid]
                self.tombstones.discard(row)
                if row < base_rows:
                    self.vectors[row] = vec
                else:
                    append_vecs[row - base_rows] = vec
                self.node_types[row] = ntype
                self.languages[row] = lang
                self.file_paths[row] = fpath
                self._dirty_ops += 1
            else:
                row = len(self.node_ids)
                self.id_to_row[nid] = row
                self.node_ids.append(nid)
                self.node_types.append(ntype)
                self.languages.append(lang)
                self.file_paths.append(fpath)
                append_rows.append(row)
                append_vecs.append(vec)
                self._dirty_ops += 1

        if append_vecs:
            new_mat = np.vstack(append_vecs).astype(np.float32, copy=False)
            if self.vectors.size == 0:
                self.vectors = new_mat
            else:
                self.vectors = np.vstack([self.vectors, new_mat])

            if self.centroids is not None:
                # Extra rows live outside contiguous cluster spans; rebuild or track tail
                self._extra_rows_start = getattr(self, "_extra_rows_start", len(self.node_ids) - len(append_rows))
        n = self.active_count
        if n >= self.EXACT_THRESHOLD and (
            self.centroids is None or self._dirty_ops > max(256, n // 4)
        ):
            self.build_clusters()

    def delete_ids(self, node_ids: list[str]) -> None:
        for nid in node_ids:
            row = self.id_to_row.pop(nid, None)
            if row is not None:
                self.tombstones.add(row)
                self._dirty_ops += 1
        if self.tombstones and len(self.tombstones) > max(128, len(self.node_ids) // 5):
            self.build_clusters()

    def _matches_filters(
        self,
        row: int,
        node_types_set: set[str] | None,
        languages_set: set[str] | None,
        file_prefix: str | None,
    ) -> bool:
        if row in self.tombstones:
            return False
        if node_types_set is not None and self.node_types[row] not in node_types_set:
            return False
        if languages_set is not None and self.languages[row] not in languages_set:
            return False
        if file_prefix and not self.file_paths[row].startswith(file_prefix):
            return False
        return True

    def search(
        self,
        query_embedding: list[float] | np.ndarray,
        top_k: int = 25,
        node_types: list[str] | None = None,
        languages: list[str] | None = None,
        file_prefix: str | None = None,
        nprobe: int | None = None,
    ) -> list[tuple[str, float]]:
        if self.active_count == 0:
            return []

        q_vec = np.asarray(query_embedding, dtype=np.float32)
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm == 0.0:
            return []
        q_vec = q_vec / q_norm

        nt_set = set(node_types) if node_types else None
        lang_set = {language.lower() for language in languages} if languages else None
        has_filters = bool(nt_set or lang_set or file_prefix)

        cand_indices: list[int] = []
        if self.centroids is not None and self.active_count >= self.EXACT_THRESHOLD:
            num_c = len(self.centroids)
            if nprobe is not None:
                default_probe = nprobe
            elif self.active_count < 2048:
                default_probe = max(12, math.ceil(num_c * 0.5))
            elif self.active_count < 20000:
                default_probe = max(16, math.ceil(num_c * 0.35))
            else:
                default_probe = max(24, num_c // 4)
            probe_k = min(num_c, default_probe)
            c_sims = self.centroids @ q_vec
            top_c = np.argpartition(c_sims, -probe_k)[-probe_k:]
            top_c = top_c[np.argsort(c_sims[top_c])[::-1]]

            if not has_filters and not self.tombstones:
                # Fast zero-copy contiguous slice GEMV per probed cluster
                best_ids: list[str] = []
                best_scores: list[float] = []
                for cid in top_c.tolist():
                    b_start, b_end = self.buckets[cid]
                    if b_end <= b_start:
                        continue
                    c_scores = self.vectors[b_start:b_end] @ q_vec
                    ck = min(top_k, b_end - b_start)
                    loc = np.argpartition(c_scores, -ck)[-ck:]
                    for i in loc.tolist():
                        best_ids.append(self.node_ids[b_start + i])
                        best_scores.append(float(c_scores[i]))
                # Also check any unclustered tail rows appended after last build
                tail_start = self.buckets[-1][1] if self.buckets else 0
                if tail_start < len(self.node_ids):
                    c_scores = self.vectors[tail_start:] @ q_vec
                    ck = min(top_k, len(self.node_ids) - tail_start)
                    loc = np.argpartition(c_scores, -ck)[-ck:]
                    for i in loc.tolist():
                        best_ids.append(self.node_ids[tail_start + i])
                        best_scores.append(float(c_scores[i]))
                if not best_scores:
                    return []
                score_arr = np.asarray(best_scores, dtype=np.float32)
                k = min(top_k, len(best_scores))
                top_local = np.argpartition(score_arr, -k)[-k:]
                top_local = top_local[np.argsort(score_arr[top_local])[::-1]]
                return [(best_ids[int(i)], float(score_arr[int(i)])) for i in top_local]

            for cid in top_c.tolist():
                b_start, b_end = self.buckets[cid]
                for r in range(b_start, b_end):
                    if self._matches_filters(r, nt_set, lang_set, file_prefix):
                        cand_indices.append(r)
            tail_start = self.buckets[-1][1] if self.buckets else 0
            for r in range(tail_start, len(self.node_ids)):
                if self._matches_filters(r, nt_set, lang_set, file_prefix):
                    cand_indices.append(r)

            # If selective filters left fewer than top_k candidates, expand across remaining rows
            if has_filters and len(cand_indices) < top_k:
                seen = set(cand_indices)
                for r in range(len(self.node_ids)):
                    if r not in seen and self._matches_filters(r, nt_set, lang_set, file_prefix):
                        cand_indices.append(r)
        else:
            if not has_filters and not self.tombstones:
                cand_arr = np.arange(len(self.node_ids), dtype=np.int32)
            else:
                cand_indices = [
                    r
                    for r in range(len(self.node_ids))
                    if self._matches_filters(r, nt_set, lang_set, file_prefix)
                ]
                cand_arr = np.asarray(cand_indices, dtype=np.int32)
            if cand_arr.size == 0:
                return []
            sims = self.vectors[cand_arr] @ q_vec
            k = min(top_k, cand_arr.size)
            top_local = np.argpartition(sims, -k)[-k:]
            top_local = top_local[np.argsort(sims[top_local])[::-1]]
            return [
                (self.node_ids[int(cand_arr[i])], float(sims[i]))
                for i in top_local.tolist()
            ]

        if not cand_indices:
            return []
        cand_arr = np.asarray(cand_indices, dtype=np.int32)
        sims = self.vectors[cand_arr] @ q_vec
        k = min(top_k, cand_arr.size)
        top_local = np.argpartition(sims, -k)[-k:]
        top_local = top_local[np.argsort(sims[top_local])[::-1]]
        return [
            (self.node_ids[int(cand_arr[i])], float(sims[i]))
            for i in top_local.tolist()
        ]


class MultiRepoVectorIndex:
    """Thread-safe manager holding an IVFFlatRepoIndex per repo_id with optional disk cache."""

    def __init__(self, index_dir: Path | None = None, dim: int = 384) -> None:
        self.index_dir = index_dir
        self.dim = dim
        self._lock = threading.RLock()
        self._repos: dict[str, IVFFlatRepoIndex] = {}

    def has_repo(self, repo_id: str) -> bool:
        with self._lock:
            return repo_id in self._repos

    def get_or_create(self, repo_id: str) -> IVFFlatRepoIndex:
        with self._lock:
            if repo_id not in self._repos:
                idx = IVFFlatRepoIndex(dim=self.dim)
                if self.index_dir is not None:
                    self._try_load_repo(repo_id, idx)
                self._repos[repo_id] = idx
            return self._repos[repo_id]

    def upsert(
        self,
        repo_id: str,
        entries: list[tuple[str, str, str, str]],
        embeddings: np.ndarray,
    ) -> None:
        with self._lock:
            idx = self.get_or_create(repo_id)
            idx.upsert(entries, embeddings)

    def delete_ids(self, repo_id: str, node_ids: list[str]) -> None:
        with self._lock:
            if repo_id in self._repos:
                self._repos[repo_id].delete_ids(node_ids)

    def delete_repo(self, repo_id: str) -> None:
        with self._lock:
            self._repos.pop(repo_id, None)
            if self.index_dir is not None:
                npz_path, meta_path = self._repo_paths(repo_id)
                npz_path.unlink(missing_ok=True)
                meta_path.unlink(missing_ok=True)

    def search(
        self,
        repo_id: str,
        query_embedding: list[float] | np.ndarray,
        top_k: int = 25,
        node_types: list[str] | None = None,
        languages: list[str] | None = None,
        file_prefix: str | None = None,
    ) -> list[tuple[str, float]]:
        with self._lock:
            idx = self._repos.get(repo_id)
            if idx is None:
                return []
            return idx.search(
                query_embedding=query_embedding,
                top_k=top_k,
                node_types=node_types,
                languages=languages,
                file_prefix=file_prefix,
            )

    def save_repo(self, repo_id: str) -> None:
        if self.index_dir is None:
            return
        with self._lock:
            idx = self._repos.get(repo_id)
            if idx is None:
                return
            if idx.tombstones:
                idx.build_clusters()
            self.index_dir.mkdir(parents=True, exist_ok=True)
            npz_path, meta_path = self._repo_paths(repo_id)
            arrays: dict[str, Any] = {"vectors": idx.vectors}
            if idx.centroids is not None:
                arrays["centroids"] = idx.centroids
            np.savez(npz_path, **arrays)
            meta = {
                "dim": idx.dim,
                "node_ids": idx.node_ids,
                "node_types": idx.node_types,
                "languages": idx.languages,
                "file_paths": idx.file_paths,
                "buckets": idx.buckets,
            }
            meta_path.write_text(json.dumps(meta), encoding="utf-8")

    def _repo_paths(self, repo_id: str) -> tuple[Path, Path]:
        assert self.index_dir is not None
        safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in repo_id)
        return self.index_dir / f"{safe}.ivf.npz", self.index_dir / f"{safe}.ivf.json"

    def _try_load_repo(self, repo_id: str, idx: IVFFlatRepoIndex) -> bool:
        if self.index_dir is None:
            return False
        npz_path, meta_path = self._repo_paths(repo_id)
        if not npz_path.exists() or not meta_path.exists():
            return False
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            with np.load(npz_path) as data:
                idx.vectors = data["vectors"].astype(np.float32, copy=False)
                idx.centroids = data["centroids"].astype(np.float32, copy=False) if "centroids" in data else None
            idx.dim = int(meta["dim"])
            idx.node_ids = list(meta["node_ids"])
            idx.node_types = list(meta["node_types"])
            idx.languages = list(meta["languages"])
            idx.file_paths = list(meta["file_paths"])
            idx.buckets = list(meta.get("buckets", []))
            idx.id_to_row = {nid: i for i, nid in enumerate(idx.node_ids)}
            return True
        except Exception:
            return False
