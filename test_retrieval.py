# pathlib locates the sample even if pytest runs from another folder
from pathlib import Path

import pytest

# test the same retrieval functions the streamlit app uses
from retrieval import chunk_pages, extract_text, retrieve_chunks


# check that the original pdf yields readable text in the right page order
def test_extract_sample_pdf():
    sample = Path(__file__).with_name("sample_policy.pdf")
    pages = extract_text(sample)
    assert len(pages) == 2
    assert "Minimum investment amount: INR 5000." in pages[0]
    assert "five business days" in pages[1]


# check that chunks stay within their pages and a blank page keeps its number
def test_chunks_keep_page_numbers():
    pages = ["one two three four five", "", "six seven"]
    assert chunk_pages(pages, size=3) == [
        (1, "one two three"),
        (1, "four five"),
        (3, "six seven"),
    ]


# check that the closest result is first and only three matches are returned
def test_retrieve_best_chunks():
    best = (2, "minimum investment amount")
    chunks = [
        (1, "investment deposits"),
        best,
        (3, "minimum balance"),
        (4, "investment fees"),
    ]
    matches = retrieve_chunks(chunks, "What is the minimum investment amount?")
    assert matches[0] == best
    assert len(matches) == 3


# check that zero scores are ignored even when there is space for more results
def test_retrieve_only_positive_matches():
    matching_chunk = (2, "withdrawal processing")
    chunks = [(1, "investment amount"), matching_chunk]
    assert retrieve_chunks(chunks, "withdrawal") == [matching_chunk]


# check that a question with no shared words returns an empty list
def test_unrelated_question():
    assert retrieve_chunks([(1, "investment policy")], "Where do zebras live?") == []


# check that missing or unusable input never reaches the comparison step
def test_empty_inputs():
    assert chunk_pages([]) == []
    assert retrieve_chunks([], "investment") == []
    assert retrieve_chunks([(1, "investment")], "  ") == []
    assert retrieve_chunks([(1, "the ...")], "investment") == []


def test_overlap_keeps_source_and_stops_at_page_end():
    # The next chunk repeats two words and never includes text from another page.
    first = chunk_pages(["one two three four five six", "", "last page"], 4, 2, "Fund A.pdf")
    second = chunk_pages(["credit terms"], 4, 2, "Fund B.pdf")
    assert first == [
        ("Fund A.pdf", 1, "one two three four"),
        ("Fund A.pdf", 1, "three four five six"),
        ("Fund A.pdf", 3, "last page"),
    ]
    assert retrieve_chunks(first + second, "credit") == [("Fund B.pdf", 1, "credit terms")]


@pytest.mark.parametrize("size, overlap", [(0, 0), (4, 4), (4, -1), (4.5, 2)])
def test_invalid_chunk_settings(size, overlap):
    with pytest.raises(ValueError, match="overlap"):
        chunk_pages(["sample text"], size, overlap)


class ExampleEmbeddings:
    """Provide predictable vectors so ranking tests work without downloading a model."""

    def encode(self, texts, show_progress_bar=False):
        vectors = []
        for text in texts:
            # Treat paraphrases about withdrawing money as the same meaning in this test.
            if text in ("cash out", "redemption request"):
                vectors.append([1.0, 0.0])
            else:
                vectors.append([0.0, 1.0])
        return vectors


def test_semantic_search_finds_paraphrase():
    source = ("Policy.pdf", 4, "redemption request")
    chunks = [("Other.pdf", 1, "deposit limits"), source]
    assert retrieve_chunks(chunks, "cash out") == []
    assert retrieve_chunks(chunks, "cash out", "Semantic", ExampleEmbeddings()) == [source]


def test_hybrid_search_keeps_keyword_and_meaning_matches():
    keyword = ("A.pdf", 3, "cash balance")
    semantic = ("B.pdf", 2, "redemption request")
    chunks = [keyword, semantic, ("C.pdf", 1, "management fee")]
    assert retrieve_chunks(chunks, "cash out", "Hybrid", ExampleEmbeddings()) == [semantic, keyword]
