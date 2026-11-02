"""Stage 2: RAG Retriever with clinically conditional MMR.

Implements Maximal Marginal Relevance with KL-divergence collapse detection
and class-conditional diversification. Uses full embedding vectors for
exact similarity computation.
"""

from typing import Dict, List, Optional

import numpy as np

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)

# KL divergence threshold for collapse detection
# If KL(retrieved_distribution || uniform) > this, collapse is detected
KL_COLLAPSE_THRESHOLD = 1.5


class ClinicalConditionalMMRRetriever:
    """Clinically conditional MMR retriever for mammography RAG.

    Implements the full clinically conditional MMR algorithm from Section 4.7.
    Uses full embedding vectors for exact similarity computation.
    Uses KL divergence for principled collapse detection.
    """

    # Adjacent BI-RADS classes for diversification
    ADJACENCY_MAP = {
        "0A": ["0B", "0C", "1"],
        "0B": ["0A", "0C", "1"],
        "0C": ["0A", "0B", "1", "2"],
        "1": ["0C", "2"],
        "2": ["1", "3"],
        "3": ["2", "4A"],
        "4A": ["3", "4B"],
        "4B": ["4A", "4C"],
        "4C": ["4B", "5"],
        "5": ["4C"],
    }

    def __init__(self, index: any, metadata: List[Dict], embedding_matrix: Optional[np.ndarray] = None, lambda_param: float = 0.7) -> None:
        """
        Args:
            index: FAISS index object.
            metadata: List of metadata dicts mapping index position to patient info.
            embedding_matrix: Full embedding matrix [n, d] for exact similarity computation.
                If provided, used instead of approximate metadata-based similarity.
            lambda_param: MMR trade-off parameter (default 0.7).
        """
        self.index = index
        self.metadata = metadata
        self.embedding_matrix = embedding_matrix
        self.lambda_param = lambda_param

    def retrieve(self, query_embedding: np.ndarray, query_metadata: Optional[Dict] = None, k: int = 5) -> Dict:
        """Retrieve k diverse and relevant cases using clinically conditional MMR.

        Args:
            query_embedding: Embedding vector of shape [d].
            query_metadata: Optional metadata about the query (e.g., known BI-RADS class).
            k: Number of examples to retrieve.

        Returns:
            Dictionary with:
                - retrieved_cases: list of k retrieved case dicts
                - collapse_detected: bool
                - diversity_strategy: str
        """
        query_embedding = query_embedding.reshape(1, -1).astype(np.float32)

        # Step 1: Retrieve top-20 candidates by pure similarity
        top_k = 20
        distances, indices = self.index.search(query_embedding, top_k)
        # FAISS returns L2 distances; convert to similarity scores
        similarities = 1.0 / (1.0 + distances[0])
        candidates = [
            {
                "index": int(idx),
                "similarity": float(sim),
                "metadata": self.metadata[int(idx)] if int(idx) < len(self.metadata) else {},
            }
            for idx, sim in zip(indices[0], similarities)
        ]

        # Step 2: Check for retrieval collapse using KL divergence (Solution #9C)
        collapse_detected = self._check_collapse_kl(candidates)

        if collapse_detected:
            logger.info("Retrieval collapse detected (KL divergence); applying class-conditional diversification.")
            selected = self._conditional_diversify(candidates, k, query_metadata)
            diversity_strategy = "class_conditional"
        else:
            selected = self._mmr(candidates, k)
            diversity_strategy = "standard_mmr"

        return {
            "retrieved_cases": selected,
            "collapse_detected": collapse_detected,
            "diversity_strategy": diversity_strategy,
        }

    def _check_collapse_kl(self, candidates: List[Dict]) -> bool:
        """Check for retrieval collapse using KL divergence from uniform.

        Computes KL(P_retrieved || P_uniform) where P_retrieved is the
        distribution of BI-RADS classes in the top-K candidates.
        High KL divergence means the distribution is far from uniform (collapsed).

        Falls back to heuristic (>= 18/20 same class) if KL is not computable.
        """
        birads_counts = {}
        for cand in candidates:
            b = cand["metadata"].get("birads_class", "UNKNOWN")
            birads_counts[b] = birads_counts.get(b, 0) + 1

        total = len(candidates)
        if total == 0:
            return False

        # Compute KL divergence from uniform
        n_classes = len(birads_counts)
        if n_classes <= 1:
            return True  # All same class = collapsed

        uniform_prob = 1.0 / n_classes
        kl_div = 0.0
        for count in birads_counts.values():
            p = count / total
            if p > 0:
                kl_div += p * np.log(p / uniform_prob)

        # Also keep the original heuristic as a safety net
        heuristic_collapse = any(count >= 18 for count in birads_counts.values())

        return kl_div > KL_COLLAPSE_THRESHOLD or heuristic_collapse

    def _mmr(self, candidates: List[Dict], k: int) -> List[Dict]:
        """Standard MMR selection using full embedding vectors for exact similarity.

        Maximizes: lambda * similarity_to_query - (1 - lambda) * max_similarity_to_selected
        """
        selected = []
        selected_indices = set()

        while len(selected) < k and candidates:
            best_score = -float("inf")
            best_cand = None
            for cand in candidates:
                if cand["index"] in selected_indices:
                    continue
                sim_to_query = cand["similarity"]
                if not selected:
                    div_penalty = 0.0
                else:
                    # Use full embedding vectors for exact similarity (Solution #9A)
                    max_sim_to_selected = max(
                        self._exact_similarity(cand["index"], s["index"]) for s in selected
                    )
                    div_penalty = max_sim_to_selected
                score = self.lambda_param * sim_to_query - (1 - self.lambda_param) * div_penalty
                if score > best_score:
                    best_score = score
                    best_cand = cand

            if best_cand is None:
                break

            selected.append(best_cand)
            selected_indices.add(best_cand["index"])

        return selected

    def _exact_similarity(self, idx1: int, idx2: int) -> float:
        """Compute exact cosine similarity between two candidates using full embedding vectors.

        Falls back to approximate similarity if embedding_matrix is not available.
        """
        if self.embedding_matrix is not None:
            emb1 = self.embedding_matrix[idx1]
            emb2 = self.embedding_matrix[idx2]
            dot = np.dot(emb1, emb2)
            norm1 = np.linalg.norm(emb1)
            norm2 = np.linalg.norm(emb2)
            if norm1 > 0 and norm2 > 0:
                return float(dot / (norm1 * norm2))
            return 0.0
        # Fallback: approximate similarity based on BI-RADS class
        b1 = self.metadata[idx1].get("birads_class", "UNKNOWN") if idx1 < len(self.metadata) else "UNKNOWN"
        b2 = self.metadata[idx2].get("birads_class", "UNKNOWN") if idx2 < len(self.metadata) else "UNKNOWN"
        if b1 == b2:
            return 0.8
        if b2 in self.ADJACENCY_MAP.get(b1, []):
            return 0.4
        return 0.1

    def _conditional_diversify(self, candidates: List[Dict], k: int, query_metadata: Optional[Dict]) -> List[Dict]:
        """Class-conditional diversification when collapse is detected.

        Enforces minimum 3 examples from the primary class and up to 2 from adjacent classes.
        """
        # Determine dominant class
        birads_counts = {}
        for cand in candidates:
            b = cand["metadata"].get("birads_class", "UNKNOWN")
            birads_counts[b] = birads_counts.get(b, 0) + 1
        dominant_class = max(birads_counts, key=birads_counts.get)
        adjacent_classes = self.ADJACENCY_MAP.get(dominant_class, [])

        selected = []
        selected_indices = set()

        # Primary class: minimum 3
        primary_cands = [c for c in candidates if c["metadata"].get("birads_class") == dominant_class]
        for cand in primary_cands[:3]:
            selected.append(cand)
            selected_indices.add(cand["index"])

        # Adjacent classes: up to 2 total
        adj_selected = 0
        for cls in adjacent_classes:
            if len(selected) >= k:
                break
            adj_cands = [c for c in candidates if c["metadata"].get("birads_class") == cls]
            for cand in adj_cands[:2]:
                if adj_selected >= 2 or len(selected) >= k:
                    break
                if cand["index"] not in selected_indices:
                    selected.append(cand)
                    selected_indices.add(cand["index"])
                    adj_selected += 1

        # Fill remaining with standard MMR
        if len(selected) < k:
            remaining = [c for c in candidates if c["index"] not in selected_indices]
            selected += self._mmr(remaining, k - len(selected))

        return selected[:k]
