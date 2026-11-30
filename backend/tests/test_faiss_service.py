import unittest

import numpy as np

from app.services.faiss_service import FaissVectorStore
from app.services.text_chunking import TextChunk


def make_chunk(chunk_id: str, text: str, filename: str, pages: list[int]) -> TextChunk:
    return {
        "chunk_id": chunk_id,
        "text": text,
        "source_filename": filename,
        "page_numbers": pages,
    }


class FaissVectorStoreTests(unittest.TestCase):
    def test_collection_id_changes_when_chunks_are_added(self) -> None:
        store = FaissVectorStore(dimension=3)
        original_collection_id = store.collection_id
        chunk = make_chunk("new", "New document text", "new.pdf", [1])

        store.add_chunks([chunk], np.array([[1, 0, 0]], dtype=np.float32))

        self.assertNotEqual(store.collection_id, original_collection_id)

    def test_empty_store_returns_no_results(self) -> None:
        store = FaissVectorStore(dimension=3)

        self.assertEqual(store.search(np.array([1, 0, 0], dtype=np.float32)), [])

    def test_results_keep_metadata_and_similarity_scores_aligned(self) -> None:
        store = FaissVectorStore(dimension=3, minimum_similarity_score=0.2)
        chunks = [
            make_chunk("fox", "A fox runs quickly", "animals.pdf", [1, 2]),
            make_chunk("ocean", "Ocean currents move water", "earth.pdf", [4]),
        ]
        vectors = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32)
        store.add_chunks(chunks, vectors)

        results = store.search(np.array([1, 0, 0], dtype=np.float32), top_k=2)

        self.assertEqual(results[0]["chunk_id"], "fox")
        self.assertEqual(results[0]["source_filename"], "animals.pdf")
        self.assertEqual(results[0]["page_numbers"], [1, 2])
        self.assertEqual(results[0]["similarity_score"], 1.0)
        self.assertEqual(store.total_vectors, 2)

    def test_low_similarity_is_not_returned(self) -> None:
        store = FaissVectorStore(dimension=3, minimum_similarity_score=0.5)
        store.add_chunks(
            [make_chunk("water", "Water facts", "water.pdf", [1])],
            np.array([[1, 0, 0]], dtype=np.float32),
        )

        results = store.search(np.array([0, 1, 0], dtype=np.float32))

        self.assertEqual(results, [])


if __name__ == "__main__":
    unittest.main()