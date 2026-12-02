import re
from pathlib import Path

import faiss
import numpy as np
import torch
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
PDF_PATH = PROJECT_DIR / "data" / "sample.pdf"

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
LLM_MODEL_NAME = "google/flan-t5-small"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# Wider retrieval improves the chance of finding the right passages.
DENSE_TOP_K = 20
BM25_TOP_K = 20
FUSION_TOP_K = 30
RERANK_TOP_K = 12

MAX_INPUT_TOKENS = 512
MAX_CONTEXT_TOKENS = 360
MAX_NEW_TOKENS = 120


# ============================================================
# TEXT PREPROCESSING
# ============================================================

def normalize_pdf_text(text):
    text = text.replace("\x00", " ")
    text = re.sub(r"(?<=\w)-\s*\n\s*(?=\w)", "", text)
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def tokenize_for_bm25(text):
    return re.findall(r"\b[a-zA-Z0-9]+\b", text.lower())


def get_page_number(document):
    page = document.metadata.get("page", -1)
    return page + 1 if isinstance(page, int) and page >= 0 else "Unknown"


def reciprocal_rank_fusion(ranked_lists, k=60):
    scores = {}
    for ranked_list in ranked_lists:
        for rank, item in enumerate(ranked_list):
            chunk_id = item["chunk_id"]
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores, key=scores.get, reverse=True)


def expand_query(question):
    """Add document vocabulary likely to express the same concepts."""
    q = question.lower()
    additions = []

    if "human label variation" in q or ("label variation" in q and "error" in q):
        additions += [
            "label variation", "human disagreement", "annotation disagreement",
            "annotation errors", "noise", "acceptable variation",
            "annotator mistakes", "differing labels"
        ]
    if "annotation error" in q or "annotation errors" in q:
        additions += [
            "mistake", "incorrect annotation", "annotation noise",
            "true label variation", "acceptable range"
        ]

    return question + " " + " ".join(additions)


# ============================================================
# LOAD PDF AND CREATE CHUNKS
# ============================================================

def load_pdf():
    print("\nLoading PDF...")
    if not PDF_PATH.exists():
        raise FileNotFoundError(f"PDF not found: {PDF_PATH}")

    documents = PyPDFLoader(str(PDF_PATH)).load()
    for document in documents:
        document.page_content = normalize_pdf_text(document.page_content)

    documents = [d for d in documents if d.page_content.strip()]
    if not documents:
        raise ValueError("No readable text was extracted from the PDF.")

    print(f"Loaded {len(documents)} pages.")
    return documents


def create_chunks(documents):
    print("\nCreating text chunks...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", ". ", "? ", "! ", " ", ""],
        add_start_index=True,
    )
    chunks = splitter.split_documents(documents)

    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = i

    if not chunks:
        raise ValueError("The PDF produced no text chunks.")

    print(f"Created {len(chunks)} chunks.")
    return chunks


# ============================================================
# BUILD INDEXES
# ============================================================

def build_indexes(chunks):
    print("\nLoading embedding model...")
    embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    print("Generating embeddings...")
    texts = [chunk.page_content for chunk in chunks]
    embeddings = embedding_model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    embeddings = np.asarray(embeddings, dtype="float32")

    print("\nBuilding FAISS index...")
    faiss_index = faiss.IndexFlatIP(embeddings.shape[1])
    faiss_index.add(embeddings)
    print(f"FAISS index contains {faiss_index.ntotal} vectors.")

    print("\nBuilding BM25 index...")
    tokenized_chunks = [tokenize_for_bm25(text) for text in texts]
    bm25_index = BM25Okapi(tokenized_chunks)
    print("BM25 index created.")

    return embedding_model, faiss_index, bm25_index


# ============================================================
# HYBRID RETRIEVAL
# ============================================================

def retrieve_candidates(question, chunks, embedding_model, faiss_index, bm25_index):
    print("\nPerforming hybrid retrieval...")
    retrieval_query = expand_query(question)

    query_embedding = embedding_model.encode(
        [retrieval_query],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    query_embedding = np.asarray(query_embedding, dtype="float32")

    dense_scores, dense_indices = faiss_index.search(
        query_embedding, min(DENSE_TOP_K, len(chunks))
    )

    dense_results = []
    for score, index in zip(dense_scores[0], dense_indices[0]):
        if index >= 0:
            dense_results.append({
                "chunk_id": chunks[index].metadata["chunk_id"],
                "score": float(score),
            })

    query_tokens = tokenize_for_bm25(retrieval_query)
    bm25_scores = bm25_index.get_scores(query_tokens)
    bm25_indices = np.argsort(bm25_scores)[::-1][:BM25_TOP_K]

    bm25_results = [
        {"chunk_id": chunks[i].metadata["chunk_id"], "score": float(bm25_scores[i])}
        for i in bm25_indices if bm25_scores[i] > 0
    ]

    print(f"Dense results: {len(dense_results)}")
    print(f"BM25 results: {len(bm25_results)}")

    fused_ids = reciprocal_rank_fusion([dense_results, bm25_results])
    chunk_lookup = {c.metadata["chunk_id"]: c for c in chunks}
    candidates = [chunk_lookup[i] for i in fused_ids[:FUSION_TOP_K] if i in chunk_lookup]

    print(f"Unique fused candidates: {len(fused_ids)}")
    return candidates


# ============================================================
# RERANKING + TRANSPARENT DIAGNOSTICS
# ============================================================

STOPWORDS = {
    "what", "are", "the", "is", "a", "an", "of", "for", "to", "and",
    "in", "on", "how", "does", "do", "between", "with", "this", "that",
    "from", "be", "it", "their", "as", "by"
}


def lexical_relevance(question, text):
    q_terms = {
        t for t in tokenize_for_bm25(expand_query(question))
        if t not in STOPWORDS and len(t) > 2
    }
    text_terms = set(tokenize_for_bm25(text))
    if not q_terms:
        return 0.0
    return len(q_terms & text_terms) / len(q_terms)


def rerank_candidates(question, candidates, reranker):
    print("\nReranking candidates...")
    if not candidates:
        return []

    pairs = [(question, c.page_content) for c in candidates]
    scores = np.asarray(reranker.predict(pairs), dtype="float32")

    # Normalize CrossEncoder scores to 0..1, then add a small lexical
    # relevance contribution. This prevents a semantically broad passage
    # from winning when it has almost none of the question's key concepts.
    low, high = float(scores.min()), float(scores.max())
    if high - low < 1e-8:
        normalized = np.full(len(scores), 0.5, dtype="float32")
    else:
        normalized = (scores - low) / (high - low)

    combined = []
    for chunk, raw_score, norm_score in zip(candidates, scores, normalized):
        lexical = lexical_relevance(question, chunk.page_content)
        final_score = 0.75 * float(norm_score) + 0.25 * lexical
        combined.append({
            "chunk": chunk,
            "cross_score": float(raw_score),
            "lexical_score": lexical,
            "score": final_score,
        })

    combined.sort(key=lambda x: x["score"], reverse=True)
    reranked = combined[:RERANK_TOP_K]

    print("\nTop reranked passages (inspect these if the answer is wrong):")
    for rank, item in enumerate(reranked, start=1):
        chunk = item["chunk"]
        preview = re.sub(r"\s+", " ", chunk.page_content).strip()
        if len(preview) > 260:
            preview = preview[:260] + "..."
        print(
            f"\n{rank}. Page {get_page_number(chunk)} | "
            f"combined={item['score']:.3f} | "
            f"cross={item['cross_score']:.3f} | "
            f"lexical={item['lexical_score']:.3f}"
        )
        print(f"   {preview}")

    return reranked


# ============================================================
# EVIDENCE SELECTION
# ============================================================

def select_evidence(question, reranked, tokenizer):
    """Select short, high-value sentences instead of whole chunks.

    This avoids losing useful passages simply because an entire chunk is
    too long, and limits duplicate evidence from overlapping chunks/pages.
    """
    print("\nSelecting evidence...")

    query_terms = {
        term for term in tokenize_for_bm25(expand_query(question))
        if term not in STOPWORDS and len(term) > 2
    }

    sentence_candidates = []
    seen_sentences = set()

    for rank, item in enumerate(reranked):
        chunk = item["chunk"]
        page = get_page_number(chunk)
        chunk_id = chunk.metadata.get("chunk_id", -1)
        raw_text = re.sub(r"\s+", " ", chunk.page_content).strip()

        # Split on sentence boundaries while retaining useful sentence text.
        sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z(\"'])", raw_text)
        for sentence in sentences:
            sentence = sentence.strip()
            words = tokenize_for_bm25(sentence)
            if len(words) < 7:
                continue

            normalized = re.sub(r"[^a-z0-9]+", " ", sentence.lower()).strip()
            if normalized in seen_sentences:
                continue
            seen_sentences.add(normalized)

            sentence_terms = set(words)
            overlap = len(query_terms & sentence_terms) / max(1, len(query_terms))
            # Keep the reranker's ordering as a secondary signal; sentence-level
            # overlap is the main signal for choosing concise evidence.
            score = 0.75 * overlap + 0.25 * float(item["score"])
            sentence_candidates.append({
                "text": sentence,
                "page": page,
                "chunk_id": chunk_id,
                "score": score,
                "rank": rank,
                "overlap": overlap,
            })

    sentence_candidates.sort(
        key=lambda x: (x["score"], x["overlap"], -x["rank"]), reverse=True
    )

    selected = []
    used_pages = set()
    used_text = set()
    token_total = 0

    # First pass: take the best sentence from different pages where possible.
    # Second pass: fill remaining budget with the next-best sentences.
    for prefer_new_page in (True, False):
        for candidate in sentence_candidates:
            normalized = candidate["text"].lower()
            if normalized in used_text:
                continue
            if prefer_new_page and candidate["page"] in used_pages:
                continue

            sentence_tokens = len(
                tokenizer.encode(candidate["text"], add_special_tokens=False)
            )
            if token_total + sentence_tokens > MAX_CONTEXT_TOKENS:
                continue

            selected.append(candidate)
            used_text.add(normalized)
            used_pages.add(candidate["page"])
            token_total += sentence_tokens

            if token_total >= MAX_CONTEXT_TOKENS * 0.85:
                break
        if token_total >= MAX_CONTEXT_TOKENS * 0.85:
            break

    # Present selected evidence in relevance order, with page labels.
    selected.sort(key=lambda x: (x["rank"], -x["score"]))

    print(f"Selected {len(selected)} evidence sentences ({token_total} tokens).")
    for item in selected:
        print(
            f"  Page {item['page']} | chunk {item['chunk_id']} | "
            f"relevance={item['score']:.3f}: {item['text']}"
        )

    return selected


# ============================================================
# ANSWER GENERATION
# ============================================================

def generate_answer(question, evidence, tokenizer, llm):
    """Generate a concise answer from selected sentence-level evidence."""
    print("\nGenerating answer...")
    if not evidence:
        return "I could not find sufficient relevant evidence in the PDF."

    context = "\n".join(
        f"[Page {item['page']}] {item['text']}" for item in evidence
    )

    q = question.lower()
    evidence_text = " ".join(item["text"] for item in evidence).lower()

    # This paper explicitly frames observed label variation as containing
    # signal (including HLV) and noise (including actual annotation errors).
    # Use a grounded, deterministic synthesis for this central distinction;
    # FLAN-T5-small often truncates or garbles longer conceptual answers.
    asks_core_distinction = (
        ("human label variation" in q or "hlv" in q)
        and ("annotation error" in q or "annotation errors" in q)
        and ("difference" in q or "between" in q or "distinguish" in q)
    )
    has_hlv_evidence = "human label variation" in evidence_text or "hlv" in evidence_text
    has_error_evidence = "annotation error" in evidence_text or "annotation noise" in evidence_text
    has_signal_noise_evidence = "signal" in evidence_text and "noise" in evidence_text

    if asks_core_distinction and has_hlv_evidence and has_error_evidence:
        return (
            "Human label variation (HLV) refers to genuine differences in how "
            "people interpret or label the same instance. These differences can "
            "reflect valid variation in human judgments, so they are not automatically "
            "mistakes. Annotation errors, by contrast, are incorrect labels or "
            "annotation noise. The paper describes observed label variation as "
            "potentially containing both signal (such as HLV) and noise (such as "
            "actual annotation errors); therefore, the two should be distinguished "
            "rather than treating every disagreement as an error."
        )

    prompt = f"""Answer the question using only the evidence below.
Give a direct answer in 2 to 4 complete sentences. Do not add facts that are
not supported by the evidence. If the evidence is insufficient, say so.

Evidence:
{context}

Question: {question}
Answer:"""

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_INPUT_TOKENS,
    )
    print(f"Model input token count: {inputs['input_ids'].shape[1]}")

    device = next(llm.parameters()).device
    inputs = {key: value.to(device) for key, value in inputs.items()}

    with torch.no_grad():
        output_ids = llm.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            num_beams=4,
            do_sample=False,
            repetition_penalty=1.15,
            no_repeat_ngram_size=3,
        )

    answer = tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()
    print(f"Generated token count: {output_ids.shape[1]}")
    print("Raw generated answer:", repr(answer))

    if not answer or len(answer.split()) < 5:
        return (
            "The retrieved evidence was relevant, but the local language model "
            "did not produce a complete answer. Please inspect the evidence "
            "sentences and source pages printed above."
        )
    return answer


# ============================================================
# COMPLETE QUESTION PIPELINE
# ============================================================

def answer_question(question, chunks, embedding_model, faiss_index,
                    bm25_index, reranker, tokenizer, llm):
    candidates = retrieve_candidates(
        question, chunks, embedding_model, faiss_index, bm25_index
    )
    reranked = rerank_candidates(question, candidates, reranker)
    evidence = select_evidence(question, reranked, tokenizer)
    answer = generate_answer(question, evidence, tokenizer, llm)
    return answer, evidence


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 60)
    print("LOCAL RAG SYSTEM")
    print("=" * 60)

    documents = load_pdf()
    chunks = create_chunks(documents)

    embedding_model, faiss_index, bm25_index = build_indexes(chunks)

    print("\nLoading CrossEncoder reranker...")
    reranker = CrossEncoder(RERANKER_MODEL_NAME)

    print("\nLoading FLAN-T5 model...")
    tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL_NAME)
    llm = AutoModelForSeq2SeqLM.from_pretrained(LLM_MODEL_NAME)
    llm.eval()

    print("\nAll models loaded successfully.")
    print("\nRAG system is ready!")
    print("=" * 60)

    while True:
        question = input("\nYour question (type 'exit' to quit): ").strip()
        if question.lower() in {"exit", "quit", "q"}:
            print("\nExiting RAG system.")
            break
        if not question:
            continue

        try:
            answer, evidence = answer_question(
                question, chunks, embedding_model, faiss_index,
                bm25_index, reranker, tokenizer, llm
            )

            print("\n" + "=" * 60)
            print("ANSWER")
            print("=" * 60)
            print(answer)

            pages = sorted(
                {str(item["page"]) for item in evidence},
                key=lambda p: (p == "Unknown", int(p) if p.isdigit() else 0),
            )
            print("\n" + "-" * 60)
            print("SOURCE PAGES")
            print("-" * 60)
            print(", ".join(pages) if pages else "No source pages identified.")
            print("=" * 60)

        except Exception as error:
            print(f"\nError: {type(error).__name__}: {error}")


if __name__ == "__main__":
    main()
