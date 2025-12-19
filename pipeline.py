# pipeline_enhanced.py
"""
Enhanced pipeline for SmartATS+ (Day 1)
- PDF text extraction (PyMuPDF)
- Document & sentence embeddings (sentence-transformers)
- Improved noun-like phrase extraction with blacklist filtering
- Cross sentence matching between resume and JD
- Saves example results to results_examples.json
"""

import re
import tempfile
import json
import fitz  # PyMuPDF
from sentence_transformers import SentenceTransformer, util
import numpy as np
from typing import List

MODEL_NAME = "all-MiniLM-L6-v2"


# ------------------ Text extraction & cleaning ------------------
def extract_text_from_pdf_bytes(file_bytes: bytes) -> str:
    """Return extracted text from PDF bytes (PyMuPDF)."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tf:
        tf.write(file_bytes)
        tf.flush()
        doc = fitz.open(tf.name)
        text = []
        for page in doc:
            text.append(page.get_text())
    return "\n".join(text)


def clean_text(t: str) -> str:
    if not t:
        return ""
    t = re.sub(r"\s+", " ", t).strip()
    return t


# ------------------ Sentence splitting ------------------
def split_sentences(text: str) -> List[str]:
    """
    Simple sentence splitter that keeps reasonably long segments.
    Works well for resumes and JDs for demo purposes.
    """
    if not text:
        return []
    text = text.replace("\r\n", "\n").replace("\n", " ")
    # split on sentence end punctuation followed by spaces
    sentences = re.split(r'(?<=[\.\?\!])\s+', text)
    # filter short or garbage sentences
    sentences = [s.strip() for s in sentences if len(s.strip()) > 10]
    return sentences


# ------------------ Improved noun-like phrase extractor ------------------
def noun_like_phrases(text: str, top_k: int = 12) -> List[str]:
    """
    Heuristic extraction:
    - Keep contiguous runs of non-stopword tokens (letters/digits/hyphens)
    - Filter out filename-like tokens (e.g., 'jd', 'sample', 'pdf', 'resume')
    - Return top_k frequent cleaned phrases
    """
    if not text:
        return []

    text = re.sub(r'[^a-zA-Z0-9\-\s]', ' ', text.lower())
    tokens = text.split()
    stopwords = set([
        "the", "and", "with", "in", "of", "to", "for", "a", "an", "on", "is", "are",
        "as", "by", "be", "from", "using", "that", "this", "it", "we", "our", "i", "my",
        "must", "should", "experience", "years", "year", "responsibilities", "responsibility"
    ])
    # blacklist filename-like or placeholder tokens that can appear from sample files
    blacklist = set(["jd", "job", "sample", "resume", "cv", "pdf", "txt", "doc", "docx"])

    phrases = []
    cur = []
    for t in tokens:
        if t in stopwords or t in blacklist or len(t) < 2:
            if cur:
                phrase = " ".join(cur)
                # require at least one alpha char and moderate length
                if any(c.isalpha() for c in phrase) and len(phrase) >= 3:
                    phrases.append(phrase)
                cur = []
            continue
        cur.append(t)
    if cur:
        phrase = " ".join(cur)
        if any(c.isalpha() for c in phrase) and len(phrase) >= 3:
            phrases.append(phrase)

    # frequency count
    freq = {}
    for p in phrases:
        freq[p] = freq.get(p, 0) + 1

    items = sorted(freq.items(), key=lambda x: x[1], reverse=True)

    cleaned = []
    for p, c in items:
        if p not in cleaned:
            cleaned.append(p)
        if len(cleaned) >= top_k:
            break

    return cleaned


# ------------------ Embeddings & similarity helpers ------------------
def load_model(name=MODEL_NAME):
    """Load and return the sentence-transformer model."""
    return SentenceTransformer(name)


def get_embedding(model, text: str):
    """Return an embedding vector (numpy) for the given text."""
    if not text:
        # Return a zero-vector of model dimension if empty text
        # But sentence-transformers doesn't expose dim easily; handle gracefully:
        # We'll encode a single space to get a valid vector
        text = " "
    emb = model.encode(text, convert_to_numpy=True, show_progress_bar=False)
    return emb


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Return cosine similarity between two vectors (float)."""
    try:
        return float(util.cos_sim(a, b).item())
    except Exception:
        # fallback numeric cosine
        a = np.array(a, dtype=float)
        b = np.array(b, dtype=float)
        if np.linalg.norm(a) == 0 or np.linalg.norm(b) == 0:
            return 0.0
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def similarity_to_0_100(similarity: float) -> int:
    """Map similarity in [-1,1] to int score 0..100."""
    score = int(round(max(0, min(100, (similarity + 1) / 2 * 100))))
    return score


# ------------------ Sentence-level cross matching ------------------
def top_matching_sentence_pairs(model, resume_text: str, jd_text: str, top_k_pairs: int = 4, min_sim: float = 0.05):
    """
    Encode resume sentences and JD sentences, compute pairwise cosine sims,
    return top (resume_sentence, jd_sentence, similarity) dictionaries.
    """
    resume_sents = split_sentences(resume_text)
    jd_sents = split_sentences(jd_text)
    if not resume_sents or not jd_sents:
        return []

    # encode both sets
    r_embs = model.encode(resume_sents, convert_to_numpy=True, show_progress_bar=False)
    jd_embs = model.encode(jd_sents, convert_to_numpy=True, show_progress_bar=False)

    # pairwise similarity matrix
    sims = util.cos_sim(r_embs, jd_embs).cpu().numpy()

    pairs = []
    for i in range(sims.shape[0]):
        for j in range(sims.shape[1]):
            s = float(sims[i, j])
            pairs.append((i, j, s))

    # sort by similarity desc
    pairs_sorted = sorted(pairs, key=lambda x: x[2], reverse=True)

    top = []
    used = set()
    for i, j, s in pairs_sorted:
        if s < min_sim:
            break
        if (i, j) in used:
            continue
        top.append({
            "resume_sentence": resume_sents[i],
            "jd_sentence": jd_sents[j],
            "similarity": s
        })
        used.add((i, j))
        if len(top) >= top_k_pairs:
            break

    return top


# ------------------ Full enhanced match function ------------------
def match_resume_to_jd(model, resume_text: str, jd_text: str, top_k_sentences: int = 3):
    """
    Return a structured dict containing:
    - score (0..100)
    - raw_sim (cosine)
    - resume_phrases, jd_phrases
    - present, missing (from JD phrases)
    - top_sentence_pairs (resume <-> jd)
    """
    resume_text = clean_text(resume_text)
    jd_text = clean_text(jd_text)

    # document-level embeddings
    r_emb = get_embedding(model, resume_text)
    jd_emb = get_embedding(model, jd_text)
    sim = cosine_similarity(r_emb, jd_emb)
    score = similarity_to_0_100(sim)

    # phrases
    r_phrases = noun_like_phrases(resume_text, top_k=12)
    jd_phrases = noun_like_phrases(jd_text, top_k=16)

    # determine present/missing JD phrases
    present = [k for k in jd_phrases if any(k in rp for rp in r_phrases)]
    missing = [k for k in jd_phrases if not any(k in rp for rp in r_phrases)]

    # sentence pairs
    top_pairs = top_matching_sentence_pairs(model, resume_text, jd_text, top_k_pairs=top_k_sentences)

    return {
        "score": score,
        "raw_sim": sim,
        "resume_phrases": r_phrases,
        "jd_phrases": jd_phrases,
        "present": present,
        "missing": missing,
        "top_sentence_pairs": top_pairs
    }


# ------------------ Utility: save examples ------------------
def save_examples(results, path="results_examples.json"):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)


