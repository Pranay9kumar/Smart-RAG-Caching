import unittest

from app.services.text_chunking import create_text_chunks


def make_page(page_number: int, content: str) -> dict[str, int | str]:
    return {"page_number": page_number, "content": content}


class TextChunkingTests(unittest.TestCase):
    def test_short_text_makes_one_chunk(self) -> None:
        chunks = create_text_chunks([make_page(1, "A short document.")], "short.pdf")

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["text"], "A short document.")
        self.assertEqual(chunks[0]["page_numbers"], [1])
        self.assertEqual(chunks[0]["source_filename"], "short.pdf")

    def test_long_text_has_expected_overlap_and_unique_ids(self) -> None:
        pages = [make_page(1, " ".join(f"word{number}" for number in range(1001)))]

        chunks = create_text_chunks(pages, "long.pdf")

        self.assertEqual([len(chunk["text"].split()) for chunk in chunks], [500, 500, 101])
        self.assertEqual(chunks[0]["text"].split()[-50:], chunks[1]["text"].split()[:50])
        self.assertEqual(chunks[1]["text"].split()[-50:], chunks[2]["text"].split()[:50])
        self.assertEqual(len({chunk["chunk_id"] for chunk in chunks}), len(chunks))
        self.assertTrue(all(chunk["text"].strip() for chunk in chunks))

    def test_blank_pages_are_skipped_and_empty_document_has_no_chunks(self) -> None:
        chunks = create_text_chunks(
            [make_page(1, ""), make_page(2, "  \n "), make_page(3, "visible text")],
            "pages.pdf",
        )

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["page_numbers"], [3])
        self.assertEqual(create_text_chunks([make_page(1, "")], "blank.pdf"), [])

    def test_chunk_crossing_pages_reports_both_page_numbers(self) -> None:
        pages = [make_page(1, "alpha beta"), make_page(2, "gamma delta")]

        chunks = create_text_chunks(pages, "cross-page.pdf", chunk_size=3, chunk_overlap=0)

        self.assertEqual(chunks[0]["text"], "alpha beta gamma")
        self.assertEqual(chunks[0]["page_numbers"], [1, 2])
        self.assertEqual(chunks[1]["page_numbers"], [2])

    def test_configurable_overlap_and_invalid_options(self) -> None:
        pages = [make_page(1, "one two three four five six")]
        chunks = create_text_chunks(pages, "custom.pdf", chunk_size=4, chunk_overlap=2)

        self.assertEqual([chunk["text"].split() for chunk in chunks], [
            ["one", "two", "three", "four"],
            ["three", "four", "five", "six"],
        ])
        with self.assertRaises(ValueError):
            create_text_chunks(pages, "custom.pdf", chunk_size=2, chunk_overlap=2)


if __name__ == "__main__":
    unittest.main()