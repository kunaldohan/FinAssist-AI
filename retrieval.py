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
def chunk_pages(pages, size=120):
    chunks = []
    for page_number, text in enumerate(pages, start=1):
        # smaller passages help us search for a specific detail on a page
        words = text.split()
        for start in range(0, len(words), size):
            # move by a full chunk each time so the passages do not overlap
            chunk = " ".join(words[start:start + size])
            chunks.append((page_number, chunk))
    return chunks


# give this function chunk pairs and a question to get up to three matching pairs
def retrieve_chunks(chunks, question):
    if not chunks or not question.strip():
        return []

    texts = []
    for page, text in chunks:
        texts.append(text)

    # tf idf gives weight to words that show up often in a chunk
    # and lowers the weight of words found in many chunks
    # skip common english words so they do not dominate the search
    vectorizer = TfidfVectorizer(stop_words="english")
    try:
        # learn the vocabulary and make a vector of word weights for each chunk
        chunk_vectors = vectorizer.fit_transform(texts)
    except ValueError:
        # text with only punctuation or ignored words has no usable vocabulary
        return []

    # use the same vocabulary so the question and chunks can be compared
    question_vector = vectorizer.transform([question])

    # cosine similarity compares the direction of the word weight vectors
    scores = cosine_similarity(question_vector, chunk_vectors)[0]
    matches = []
    # argsort gives positions from lowest to highest score so reverse that order
    for index in scores.argsort()[::-1][:3]:
        # zero means there were no shared words in the vocabulary
        if scores[index] > 0:
            matches.append(chunks[index])
    return matches
