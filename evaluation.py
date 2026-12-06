"""Compare the three search methods on fictional financial passages with known answers."""

from retrieval import retrieve_chunks

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
METHODS = ("Keyword", "Semantic", "Hybrid")

# Each tuple connects the passage, question, and expected page without any model-generated labels.
# Every passage also acts as a distractor for the other questions.
CASES = [
    ("The expense ratio is 0.45% of fund assets annually.", "What is the expense ratio?"),
    ("Shareholders pay an exit load of 1% on redemptions made in the first year.", "Is there a charge for selling early?"),
    ("Investors cannot withdraw for three years after subscription.", "What is the lock-in period?"),
    ("Redemption proceeds are credited within five business days.", "How soon does my cash arrive after I sell?"),
    ("Investors must complete identity verification and provide proof of address.", "Which checks confirm who I am?"),
    ("Market volatility can cause the investment to lose value.", "Can I end up with less than I put in?"),
    ("The fund reported an annualized five-year return of 7.2%.", "What was the annualized five-year return?"),
    ("The minimum initial subscription is INR 5000.", "How much money do I need to get started?"),
    ("Cash distributions are automatically reinvested in additional shares.", "Do payouts buy me more units automatically?"),
    ("The custodian is responsible for safekeeping fund securities.", "Who holds the fund's securities?"),
    ("Account statements are issued every quarter.", "How often do I receive a record of my holdings?"),
    ("Management fees are paid to the portfolio adviser for managing investments.", "Who receives the management fees?"),
]


def load_embedding_model():
    """Load MiniLM for local CPU inference, downloading model files on the first use."""
    # A lazy import keeps the keyword path usable when PyTorch or the model is unavailable.
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(MODEL_NAME, device="cpu")


def evaluate_retrieval(model):
    """Return summary metrics and per-question outcomes for the fixed demo set."""
    chunks = []
    for page, (passage, _) in enumerate(CASES, start=1):
        chunks.append(("Fictional evaluation collection", page, passage))
    # The same passages are reused for every question, so encode them once.
    vectors = model.encode([chunk[-1] for chunk in chunks], show_progress_bar=False)
    totals = {method: 0 for method in METHODS}
    details = []

    for page, (_, question) in enumerate(CASES, start=1):
        row = {"Question": question, "Expected page": page}
        for method in METHODS:
            matches = retrieve_chunks(chunks, question, method, model, vectors)
            retrieved_pages = [match[1] for match in matches]
            if page in retrieved_pages:
                totals[method] += 1
            row[method] = ", ".join(map(str, retrieved_pages)) or "No matches"
        details.append(row)

    # A hit counts once if the known source occurs anywhere in the first three matches.
    summary = []
    for method, hits in totals.items():
        summary.append({"Method": method, "Hits": hits, "Questions": len(CASES), "Hit Rate@3": f"{hits / len(CASES):.1%}"})
    return summary, details


if __name__ == "__main__":
    for result in evaluate_retrieval(load_embedding_model())[0]:
        print(f"{result['Method']}: {result['Hits']}/{result['Questions']} ({result['Hit Rate@3']})")
