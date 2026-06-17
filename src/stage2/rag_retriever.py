"""Stage 2: RAG Retriever with clinically conditional MMR.

Implements Maximal Marginal Relevance with collapse detection and
class-conditional diversification.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


class ClinicalConditionalMMRRetriever:
    """Clinically conditional MMR retriever for mammography RAG.

    Implements the full clinically conditional MMR algorithm from Section 4.7.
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

    def __init__(self, index: any, metadata: List[Dict], lambda_param: float = 0.7) -> None:
        """
        Args:
            index: FAISS index object.
            metadata: List of metadata dicts mapping index position to patient info.
            lambda_param: MMR trade-off parameter (default 0.7).
        """
        self.index = index
        self.metadata = metadata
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

        # Step 2: Check for retrieval collapse
        birads_counts = {}
        for cand in candidates:
            b = cand["metadata"].get("birads_class", "UNKNOWN")
            birads_counts[b] = birads_counts.get(b, 0) + 1

        collapse_detected = any(count >= 18 for count in birads_counts.values())

        if collapse_detected:
            logger.info("Retrieval collapse detected; applying class-conditional diversification.")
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

    def _mmr(self, candidates: List[Dict], k: int) -> List[Dict]:
        """Standard MMR selection.

        Maximizes: lambda * similarity_to_query - (1 - lambda) * max_similarity_to_selected
        """
        selected = []
        selected_indices = set()

        # Precompute embeddings from metadata (we'll use a placeholder since we don't store full embeddings)
        # In practice, the full embeddings should be loaded alongside metadata.
        # For this implementation, we use similarity as a proxy for embedding distance.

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
                    # Use similarity as proxy for diversity (higher = less diverse)
                    max_sim_to_selected = max(
                        self._approx_similarity(cand, s) for s in selected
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

    def _approx_similarity(self, cand1: Dict, cand2: Dict) -> float:
        """Approximate similarity between two candidates.

        In a full implementation, this would use the actual embedding vectors.
        Here we use a simple heuristic based on shared metadata.
        """
        # If same BI-RADS class, assume high similarity; otherwise low
        b1 = cand1["metadata"].get("birads_class", "UNKNOWN")
        b2 = cand2["metadata"].get("birads_class", "UNKNOWN")
        if b1 == b2:
            return 0.8
        if b2 in self.ADJACENCY_MAP.get(b1, []):
            return 0.4
        return 0.1
