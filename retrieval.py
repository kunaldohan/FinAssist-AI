"""PDF extraction and simple TF-IDF retrieval."""
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def chunk_pages(pages, size=120, overlap=30):
    """Split each page into overlapping word chunks, preserving page numbers."""
    if not 0 <= overlap < size:
        raise ValueError('Overlap must be smaller than chunk size.')
    chunks = []
    for page_number, text in enumerate(pages, start=1):
        words = text.split()
        for start in range(0, len(words), size - overlap):
            chunks.append((page_number, ' '.join(words[start:start + size])))
            if start + size >= len(words):
                break
    return chunks


def read_pdf(file):
    return chunk_pages([page.extract_text() or '' for page in PdfReader(file).pages])


class SearchIndex:
    def __init__(self, chunks):
        if not chunks:
            raise ValueError('No extractable text found. Scanned PDFs need OCR.')
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(stop_words='english')
        self.matrix = self.vectorizer.fit_transform([text for _, text in chunks])

    def search(self, question, top_k=3):
        query = self.vectorizer.transform([question])
        scores = cosine_similarity(query, self.matrix)[0]
        ranked = scores.argsort()[::-1][:top_k]
        return [(self.chunks[i][0], self.chunks[i][1], float(scores[i]))
                for i in ranked if scores[i] > 0]
