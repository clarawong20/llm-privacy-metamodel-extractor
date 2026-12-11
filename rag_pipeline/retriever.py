from __future__ import annotations

"""
rag_pipeline/retriever.py — Concept-aware BM25 retriever

Public interface (unchanged — run_pipeline.py needs no edits):

    retriever = Retriever(store=store, embedder_paths=embedder_paths)
    rag_text  = retriever.retrieve(
                    law=law,
                    article_ref=article_ref,
                    concept=concept,
                    top_k=top_k,
                    use_concept_tags=use_concept_tags,
                )

Retrieval pipeline (two-stage):
--------------------------------
Stage 1 — Concept-tag pre-filter  (O(1) SQL, no embedding required)
  • Pull only chunks whose concept_tags column contains the requested concept.
  • Falls back to ALL chunks for the article if no tagged chunks exist.
  • Can be disabled with use_concept_tags=False (~3× more calls, see run_pipeline).

Stage 2 — BM25 cosine rerank  (replaces old TF-IDF cosine rerank)
  • Query text: "<concept> <article_ref>" — compact but discriminative.
  • embed(query) → L2-normalised binary indicator vector.
  • rank_by_similarity(query_vec, [(id, doc_vec), ...], top_k) picks top chunks.
  • doc_vec rows were written at ingest by store.ingest_file() using
    BM25Embedder.doc_vectors() — each row is the L2-normalised BM25 score
    profile for that document.  The cosine between indicator query vec and
    BM25 document row equals the standard BM25 relevance score.

Why BM25 fixes the TF-IDF Actor / Constraint zero-score bug (ISSUE-1):
  TF-IDF assigns low IDF weight to terms that appear in nearly every article
  (e.g. "organization", "shall", "must").  BM25 saturates TF and applies a
  length penalty, giving reasonable scores even for these ubiquitous terms.
"""

import logging
import pickle
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from rag_pipeline import second_hop as _second_hop
from rag_pipeline.embedder import (
    BM25Embedder,
    SentenceTransformerEmbedder,
    cosine_similarity,
    hybrid_rank_by_similarity,
    rank_by_similarity,
)
from rag_pipeline.store import ChunkStore

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Concept → query expansion terms
#
# Exported as CONCEPT_QUERIES to match the __init__.py public interface.
# The query "<concept> <article_ref>" is extended with these characteristic
# terms to improve BM25 token overlap with relevant chunks.
# ---------------------------------------------------------------------------
CONCEPT_QUERIES: dict[str, str] = {
    "LegalBasis":          "legal basis consent lawful grounds",
    "ProcessingActivity":  "processing collect use disclose activity",
    "Actor":               "actor organization controller processor individual",
    "Purpose":             "purpose objective reason goal",
    "Right":               "right access correction deletion request",
    "Constraint":          "constraint limitation obligation safeguard",
    "RetentionPolicy":     "retention period duration keep destroy",
    "DataTransfer":        "transfer third country cross-border mechanism",
    "ConsentWithdrawal":   "withdraw withdrawal revoke opt-out consent",
}

# Keep the private alias so internal methods still work
_CONCEPT_QUERY_EXPANSION = CONCEPT_QUERIES


# ---------------------------------------------------------------------------
# RetrievedChunk — structured result returned by retrieve_chunks()
# ---------------------------------------------------------------------------

@dataclass
class RetrievedChunk:
    """
    A single retrieved chunk with its metadata and similarity score.

    Attributes
    ----------
    chunk_id    : Unique chunk identifier (from SQLite).
    law         : Law name, e.g. "PIPEDA".
    article_ref : Article or principle identifier, e.g. "Principle 4.1".
    level       : Hierarchy level: "article", "principle", "clause", etc.
    text        : Raw chunk text injected into the LLM prompt.
    concept_tags: Concept tags assigned at ingest time.
    score       : Cosine similarity score (0.0–1.0); -1.0 if unranked.
    """
    chunk_id:     str
    law:          str
    article_ref:  str
    level:        str
    text:         str
    concept_tags: list[str]
    score:        float = -1.0


class Retriever:
    """
    Two-stage BM25 retriever for privacy law chunks.

    Parameters
    ----------
    store_or_path  : Either an already-open ChunkStore, or a path to the
                     SQLite database file (string or Path).  When a path is
                     given the Retriever opens and owns the connection —
                     this matches the original call convention used by
                     run_pipeline.stage_extract():
                         Retriever(db_path, embedder_paths)
    embedder_paths : Mapping of law name → path to pickled embedder pickle,
                     as returned by stage_ingest().
    second_hop     : When True, append the text of obligation-bearing
                     cross-references after the retrieved text
                     (see rag_pipeline/second_hop.py). Default False, which
                     leaves retrieval output unchanged.
    """

    def __init__(
        self,
        store_or_path: "ChunkStore | Path | str",
        embedder_paths: dict[str, "Path | str"],
        second_hop: bool = False,
        bm25_weight: float = 0.5,
        retrieval_method: str = "bm25",
        semantic_model_name: str = "intfloat/multilingual-e5-base",
        rerank_candidates: int = 10,
        rrf_k: int = 10,
    ) -> None:
        # Accept either an open ChunkStore or a db path (original interface)
        if isinstance(store_or_path, ChunkStore):
            self._store = store_or_path
            self._owns_store = False          # caller manages the connection
        else:
            # Path or str — open and own the connection
            self._store = ChunkStore(Path(store_or_path))
            self._store.__enter__()
            self._owns_store = True

        self._embedder_paths: dict[str, Path] = {
            k.upper(): Path(v) for k, v in embedder_paths.items()
        }
        self._embedder_cache: dict[str, BM25Embedder] = {}
        self._second_hop = second_hop
        self._bm25_weight = self._validate_weight(bm25_weight)
        self._retrieval_method = self._validate_method(retrieval_method)
        self._semantic_model_name = semantic_model_name
        self._semantic_embedder: SentenceTransformerEmbedder | None = None
        self._semantic_vectors: dict[str, list[float]] = {}
        self._cross_encoder = None
        self._rerank_candidates = max(1, int(rerank_candidates))
        self._rrf_k = max(1, int(rrf_k))
        self._law_chunks_cache: dict[str, list[dict]] = {}

    @staticmethod
    def _validate_weight(value: float) -> float:
        """Clamp hybrid fusion weights into a sensible [0, 1] range."""
        value = float(value)
        if value < 0.0:
            return 0.0
        if value > 1.0:
            return 1.0
        return value

    @staticmethod
    def _validate_method(value: str) -> str:
        allowed = {
            "bm25", "semantic", "hybrid", "hybrid_rrf",
            "cross_encoder", "hybrid_cross_encoder",
        }
        method = value.strip().lower()
        if method not in allowed:
            raise ValueError(
                f"Unknown retrieval method {value!r}; choose from "
                f"{', '.join(sorted(allowed))}"
            )
        return method

    def close(self) -> None:
        """
        Close the owned ChunkStore connection.
        Called explicitly by run_pipeline.stage_extract() after each law.
        Safe to call multiple times.
        """
        if getattr(self, "_owns_store", False):
            try:
                self._store.__exit__(None, None, None)
            except Exception:
                pass
            self._owns_store = False

    def __del__(self) -> None:
        """Fallback cleanup if close() was not called explicitly."""
        self.close()

    # ── Public API ────────────────────────────────────────────────────────────

    def retrieve(
        self,
        law: str,
        article_ref: str,
        concept: str,
        top_k: int = 3,
        use_concept_tags: bool = True,
        bm25_weight: float | None = None,
    ) -> str:
        """
        Retrieve and return the concatenated text of the *top_k* most relevant
        chunks for a given (law, article, concept) triple.

        Parameters
        ----------
        law              : Short law name, e.g. "PIPEDA".
        article_ref      : Article or principle identifier, e.g. "Principle 4.1".
        concept          : One of the nine Pass-1 concept names, e.g. "LegalBasis".
        top_k            : Number of chunks to return (default 3, CLI --top-k).
        use_concept_tags : When True (default), pre-filter by concept tags before
                           cosine reranking.  Set False to consider all chunks.

        Returns
        -------
        Newline-separated chunk texts, ready for injection into the LLM prompt.
        Empty string when no chunks are found.
        """
        law = law.upper()
        active_bm25_weight = self._validate_weight(
            self._bm25_weight if bm25_weight is None else bm25_weight
        )

        # ── Stage 1: candidate retrieval ─────────────────────────────────────
        candidates_raw = self._get_candidates(law, article_ref, concept, use_concept_tags)

        if not candidates_raw:
            log.debug(f"[retrieve] No chunks for {law}/{article_ref}/{concept}")
            return ""

        # ── Stage 2: BM25 cosine rerank ───────────────────────────────────────
        text = self._rerank_and_format(
            law,
            article_ref,
            concept,
            candidates_raw,
            top_k,
            bm25_weight=active_bm25_weight,
        )

        # ── Stage 3 (optional): obligation-bearing cross-references ─────────
        if self._second_hop:
            text = _second_hop.append_references(self._store, law, article_ref, text)
        return text

    def retrieve_for_prompt(
        self,
        concept: str,
        law: str,
        article_ref: Optional[str] = None,
        top_k: int = 3,
        use_concept_tags: bool = True,
        bm25_weight: float | None = None,
    ) -> str:
        """
        Prompt-ready retrieval — matches the original call signature used by
        run_pipeline.stage_extract():

            retriever.retrieve_for_prompt(concept=concept, law=law, top_k=top_k)

        article_ref is optional.  When omitted (None), retrieval is law-wide
        for the given concept rather than scoped to a single article.
        retrieve() requires article_ref; use retrieve_for_prompt() when calling
        from the pipeline where article context is managed externally.
        """
        return self.retrieve(
            law=law,
            article_ref=article_ref or "",
            concept=concept,
            top_k=top_k,
            use_concept_tags=use_concept_tags,
            bm25_weight=bm25_weight,
        )

    # ── Stage 1 helpers ───────────────────────────────────────────────────────

    def _get_candidates(
        self,
        law: str,
        article_ref: str,
        concept: str,
        use_concept_tags: bool,
    ) -> list[dict]:
        """
        Pull candidate chunks from the ChunkStore.

        Two-tier fallback:
        1. Chunks for (law, article_ref) filtered by concept tag.
        2. If empty, all chunks for (law, article_ref).
        3. If still empty (article has no standalone chunks), all chunks for law.
           (Rare; occurs when the chunker groups multiple short articles together.)
        """
        tag_filter = [concept] if use_concept_tags else None

        # When article_ref is empty/None, go straight to law-wide search.
        if not article_ref:
            return self._store.get_chunks(law=law, concept_tags=tag_filter)

        # PIPEDA's principle heading and its numbered clauses are separate
        # chunks; benchmark and extraction must rank the same principle scope.
        match = re.match(r"\s*(\d+(?:\.\d+)*)", article_ref) if law == "PIPEDA" else None
        if match:
            principle = match.group(1)
            if law not in self._law_chunks_cache:
                self._law_chunks_cache[law] = self._store.get_chunks(law=law)
            all_chunks = self._law_chunks_cache[law]
            chunks = []
            for chunk in all_chunks:
                reference = re.match(
                    r"\s*(\d+(?:\.\d+)*(?:\([a-z]\))?)",
                    chunk["article_ref"],
                    re.I,
                )
                if reference and (
                    reference.group(1) == principle
                    or reference.group(1).startswith(principle + ".")
                    or reference.group(1).startswith(principle + "(")
                ):
                    chunks.append(chunk)
            if tag_filter:
                tagged_chunks = [
                    chunk for chunk in chunks
                    if any(tag in chunk["concept_tags"] for tag in tag_filter)
                ]
                if tagged_chunks:
                    chunks = tagged_chunks
        else:
            chunks = self._store.get_chunks(
                law=law,
                article_ref=article_ref,
                concept_tags=tag_filter,
            )

        # Fallback 1: drop concept-tag filter, keep article scope
        if not chunks and use_concept_tags:
            log.debug(
                f"[retrieve] Concept-tag filter empty for {concept}@{article_ref} "
                f"— falling back to all chunks in article"
            )
            chunks = self._store.get_chunks(law=law, article_ref=article_ref)

        # Fallback 2: no chunks at all for this article — search law-wide
        if not chunks:
            log.debug(
                f"[retrieve] No chunks for {law}/{article_ref} "
                f"— falling back to all law chunks (law-wide search)"
            )
            chunks = self._store.get_chunks(law=law, concept_tags=tag_filter)

        return chunks

    # ── Stage 2 helpers ───────────────────────────────────────────────────────

    def _rerank_and_format(
        self,
        law: str,
        article_ref: str,
        concept: str,
        candidates_raw: list[dict],
        top_k: int,
        bm25_weight: float = 0.5,
    ) -> str:
        """Rank candidates with the configured method and format top-k text."""
        expansion = _CONCEPT_QUERY_EXPANSION.get(concept, concept)
        query_text = f"{concept} {article_ref} {expansion}"
        ranked = self._rank_candidates(
            law, query_text, candidates_raw, top_k, bm25_weight
        )
        text_lookup = {chunk["id"]: chunk["text"] for chunk in candidates_raw}
        return "\n\n".join(
            text_lookup[chunk_id]
            for chunk_id, _ in ranked
            if chunk_id in text_lookup
        )

    def _rank_candidates(
        self,
        law: str,
        query_text: str,
        candidates: list[dict],
        top_k: int,
        bm25_weight: float,
    ) -> list[tuple[str, float]]:
        method = self._retrieval_method
        needs_bm25 = method in {
            "bm25", "hybrid", "hybrid_rrf", "cross_encoder", "hybrid_cross_encoder"
        }
        needs_semantic = method in {
            "semantic", "hybrid", "hybrid_rrf", "hybrid_cross_encoder"
        }
        bm25_ranked: list[tuple[str, float]] = []
        semantic_ranked: list[tuple[str, float]] = []

        if needs_bm25:
            embedder = self._load_embedder(law)
            if embedder is None:
                raise FileNotFoundError(f"BM25 embedder is unavailable for {law}")
            vectors = [
                (chunk["id"], chunk["vector"])
                for chunk in candidates
                if chunk.get("vector") is not None
            ]
            if not vectors:
                raise ValueError(f"No stored BM25 vectors for {law} candidates")
            bm25_ranked = rank_by_similarity(
                embedder.embed(query_text), vectors, top_k=None
            )

        if needs_semantic:
            semantic_ranked = self._semantic_rank(query_text, candidates)
            if not semantic_ranked:
                raise RuntimeError("Semantic ranking returned no candidate scores")

        if method == "bm25":
            return bm25_ranked[:top_k]
        if method == "semantic":
            return semantic_ranked[:top_k]
        if method in {"hybrid", "hybrid_rrf"}:
            return hybrid_rank_by_similarity(
                bm25_ranked,
                semantic_ranked,
                top_k=top_k,
                bm25_weight=bm25_weight,
                method="rrf" if method == "hybrid_rrf" else "weighted_sum",
                rrf_k=self._rrf_k,
            )

        if method == "hybrid_cross_encoder":
            candidate_ranking = hybrid_rank_by_similarity(
                bm25_ranked,
                semantic_ranked,
                top_k=self._rerank_candidates,
                bm25_weight=bm25_weight,
            )
        else:
            candidate_ranking = bm25_ranked[:self._rerank_candidates]

        chunk_by_id = {chunk["id"]: chunk for chunk in candidates}
        rerank_chunks = [chunk_by_id[chunk_id] for chunk_id, _ in candidate_ranking]
        if not rerank_chunks:
            return []
        if self._cross_encoder is None:
            from sentence_transformers import CrossEncoder
            self._cross_encoder = CrossEncoder(
                "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
            )
        scores = self._cross_encoder.predict(
            [(query_text, chunk["text"]) for chunk in rerank_chunks],
            show_progress_bar=False,
        )
        ranked = sorted(
            ((chunk["id"], float(score)) for chunk, score in zip(rerank_chunks, scores)),
            key=lambda item: (-item[1], item[0]),
        )
        return ranked[:top_k]

    def _semantic_rank(
        self,
        query_text: str,
        candidates_raw: list[dict],
        top_k: int | None = None,
    ) -> list[tuple[str, float]]:
        """Compute dense semantic cosine scores for candidate chunks."""
        scored_candidates = [c for c in candidates_raw if c.get("text")]
        if not scored_candidates:
            return []
        if self._semantic_embedder is None:
            self._semantic_embedder = SentenceTransformerEmbedder(
                self._semantic_model_name
            )
        missing = [
            chunk for chunk in scored_candidates
            if chunk["id"] not in self._semantic_vectors
        ]
        if missing:
            vectors = self._semantic_embedder.embed_batch(
                [chunk["text"] for chunk in missing]
            )
            self._semantic_vectors.update(
                (chunk["id"], vector)
                for chunk, vector in zip(missing, vectors)
            )
        query_vec = self._semantic_embedder.embed(query_text)
        scored = [
            (
                chunk["id"],
                cosine_similarity(query_vec, self._semantic_vectors[chunk["id"]]),
            )
            for chunk in scored_candidates
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k] if top_k is not None else scored

    # ── Embedder loading ──────────────────────────────────────────────────────

    def _load_embedder(self, law: str) -> Optional[BM25Embedder]:
        """
        Load and cache the BM25Embedder for *law* from its pickle file.

        Returns None (with a warning) if the path is missing or the pickle
        is unreadable, so retrieval can degrade gracefully instead of crashing.
        """
        if law in self._embedder_cache:
            return self._embedder_cache[law]

        emb_path = self._embedder_paths.get(law)

        if emb_path is None:
            log.warning(f"[retrieve] No embedder path registered for law={law!r}")
            return None

        if not emb_path.exists():
            log.warning(
                f"[retrieve] Embedder pickle not found: {emb_path} "
                f"— did ingest run for {law}?"
            )
            return None

        try:
            with open(emb_path, "rb") as fh:
                embedder: BM25Embedder = pickle.load(fh)
            log.info(f"[retrieve] Loaded BM25 embedder for {law} from {emb_path}")
            self._embedder_cache[law] = embedder
            return embedder
        except Exception as exc:
            log.error(f"[retrieve] Failed to load embedder for {law}: {exc}")
            return None

    def retrieve_chunks(
        self,
        law: str,
        article_ref: str,
        concept: str,
        top_k: int = 3,
        use_concept_tags: bool = True,
        bm25_weight: float | None = None,
    ) -> list[RetrievedChunk]:
        """
        Same as retrieve() but returns structured RetrievedChunk objects
        instead of a concatenated string — useful for inspection and testing.

        Parameters
        ----------
        law, article_ref, concept, top_k, use_concept_tags
            Same as retrieve().

        Returns
        -------
        List of RetrievedChunk sorted by descending similarity score.
        """
        law = law.upper()
        active_bm25_weight = self._validate_weight(
            self._bm25_weight if bm25_weight is None else bm25_weight
        )
        candidates_raw = self._get_candidates(law, article_ref, concept, use_concept_tags)
        if not candidates_raw:
            return []

        expansion = _CONCEPT_QUERY_EXPANSION.get(concept, concept)
        query_text = f"{concept} {article_ref} {expansion}"
        ranked = self._rank_candidates(
            law, query_text, candidates_raw, top_k, active_bm25_weight
        )
        scores = dict(ranked)
        scored = [
            (chunk, scores[chunk["id"]])
            for chunk in candidates_raw
            if chunk["id"] in scores
        ]
        scored.sort(key=lambda item: item[1], reverse=True)

        return [
            RetrievedChunk(
                chunk_id=c["id"],
                law=c["law"],
                article_ref=c["article_ref"],
                level=c["level"],
                text=c["text"],
                concept_tags=c.get("concept_tags", []),
                score=score,
            )
            for c, score in scored
        ]


# ---------------------------------------------------------------------------
# build_retriever_from_files — convenience constructor used by __init__.py
# ---------------------------------------------------------------------------

def build_retriever_from_files(
    db_path: "str | Path",
    embedder_paths: dict[str, "str | Path"],
) -> Retriever:
    """
    Construct a Retriever that owns its own SQLite connection.

    The Retriever opens the ChunkStore on construction and closes it when
    garbage-collected.  No context manager needed::

        from rag_pipeline import build_retriever_from_files
        retriever = build_retriever_from_files(
            "data/chunks.db",
            {"PIPEDA": "data/chunks_PIPEDA_embedder.pkl"},
        )
        text = retriever.retrieve_for_prompt("LegalBasis", "PIPEDA", top_k=3)

    Parameters
    ----------
    db_path        : Path to the SQLite chunk database.
    embedder_paths : {LAW: path_to_pkl} mapping, same format as stage_ingest().

    Returns
    -------
    Retriever with an open, owned ChunkStore connection.
    """
    return Retriever(store_or_path=db_path, embedder_paths=embedder_paths)