# pypdf reads the text already stored inside a pdf
from pypdf import PdfReader

# scikit learn turns words into numbers and compares the resulting vectors
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# give this function a path or an uploaded file and get one text string per page
def extract_text(pdf_file):
    reader = PdfReader(pdf_file)
    pages = []
    for page in reader.pages:
        # keep empty pages in the list so later page numbers stay correct
        pages.append(page.extract_text() or "")
    return pages


# give this function page strings and a word limit to get page number and text pairs
def chunk_pages(pages, size=120, overlap=0, document_name=None):
    """Return page/text pairs, or document/page/text triples when a name is supplied."""
    if type(size) is not int or type(overlap) is not int or not 0 <= overlap < size:
        raise ValueError("Chunk size must be positive and overlap must be smaller than size.")

    # With 120 words and 30 words of overlap, the next chunk starts 90 words later.
    chunks = []
    for page_number, text in enumerate(pages, start=1):
        words = text.split()
        for start in range(0, len(words), size - overlap):
            end = start + size
            chunk = " ".join(words[start:end])
            # Page boundaries preserve citations. The original pair still works for older callers.
            if document_name is None:
                chunks.append((page_number, chunk))
            else:
                chunks.append((document_name, page_number, chunk))
            if end >= len(words):
                break  # The previous chunk already covered the remaining words.
    return chunks


def keyword_scores(texts, question):
    """Return one TF-IDF cosine score per text for the question."""
    # TF-IDF weighs terms that distinguish one chunk from the rest of the collection.
    vectorizer = TfidfVectorizer(stop_words="english")
    try:
        chunk_vectors = vectorizer.fit_transform(texts)
    except ValueError:
        return [0.0] * len(texts)  # Punctuation or stop words can leave no vocabulary.

    # The question uses the same vocabulary and weights as the chunks.
    question_vector = vectorizer.transform([question])
    return cosine_similarity(question_vector, chunk_vectors)[0]


def semantic_scores(texts, question, model, chunk_vectors=None):
    """Return one embedding cosine score per text, optionally reusing chunk vectors."""
    # MiniLM turns each text into a dense vector whose numbers represent features of meaning.
    if chunk_vectors is None:
        chunk_vectors = model.encode(texts, show_progress_bar=False)
    question_vector = model.encode([question], show_progress_bar=False)
    return cosine_similarity(question_vector, chunk_vectors)[0]


def retrieve_chunks(chunks, question, method="Keyword", model=None, chunk_vectors=None):
    """Return up to three original chunks ranked by the selected search method."""
    if not chunks or not question.strip():
        return []
    if method not in ("Keyword", "Semantic", "Hybrid"):
        raise ValueError("Choose Keyword, Semantic or Hybrid search.")

    # The text is at the end of both supported chunk formats.
    texts = [chunk[-1] for chunk in chunks]
    if method in ("Keyword", "Hybrid"):
        keyword = keyword_scores(texts, question)
    if method in ("Semantic", "Hybrid"):
        if model is None:
            raise ValueError("Semantic search needs an embedding model.")
        semantic = semantic_scores(texts, question, model, chunk_vectors)

    scores = []
    for index in range(len(chunks)):
        if method == "Keyword":
            score = keyword[index]
        elif method == "Semantic":
            score = semantic[index] if semantic[index] >= 0.20 else 0.0
        else:
            # Cosine scores have a shared maximum of 1. Drop weak/negative semantic signals
            # so both contributions are in [0, 1] and a weak result cannot gain weight by ranking first.
            meaning = semantic[index] if semantic[index] >= 0.20 else 0.0
            score = 0.40 * keyword[index] + 0.60 * meaning
        scores.append(score)

    # Sorting indices keeps the document and page attached to every result.
    ranked = sorted(range(len(chunks)), key=scores.__getitem__, reverse=True)
    matches = []
    for index in ranked[:3]:
        if scores[index] > 0:
            matches.append(chunks[index])
    return matches
