# pipeline_hf.py

from sentence_transformers import SentenceTransformer, util
import nltk
nltk.download('punkt')
nltk.download('stopwords')
from nltk.tokenize import sent_tokenize
import PyPDF2
import re

# Download punkt tokenizer
nltk.download('punkt', quiet=True)

# Load Hugging Face embedding model
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

# --------------------------
# PDF text extraction
# --------------------------
def extract_text_from_pdf(pdf_path):
    text = ""
    with open(pdf_path, 'rb') as f:
        reader = PyPDF2.PdfReader(f)
        for page in reader.pages:
            text += page.extract_text() + " "
    return text.strip()

# --------------------------
# Keyword extraction helper
# --------------------------
def extract_keywords(text):
    # Simple regex to extract words (can be improved with NLP)
    words = re.findall(r'\b\w+\b', text.lower())
    return set(words)

# --------------------------
# Semantic match function
# --------------------------
def compute_semantic_match(resume_text, jd_text, top_k=3):
    # Split into sentences
    resume_sents = sent_tokenize(resume_text)
    jd_sents = sent_tokenize(jd_text)

    # Compute embeddings
    resume_emb = embedding_model.encode(resume_sents, convert_to_tensor=True)
    jd_emb = embedding_model.encode(jd_sents, convert_to_tensor=True)

    # Cosine similarity
    cosine_scores = util.cos_sim(resume_emb, jd_emb)

    top_sentence_pairs = []
    for i, r_sent in enumerate(resume_sents):
        j = cosine_scores[i].argmax().item()
        score = cosine_scores[i][j].item()
        top_sentence_pairs.append({
            "resume_sentence": r_sent,
            "jd_sentence": jd_sents[j],
            "similarity": score
        })

    # Overall score = average of top similarities
    overall_score = sum([p['similarity'] for p in top_sentence_pairs]) / len(top_sentence_pairs)

    # Keywords
    resume_keywords = extract_keywords(resume_text)
    jd_keywords = extract_keywords(jd_text)
    present_keywords = list(resume_keywords & jd_keywords)
    missing_keywords = list(jd_keywords - resume_keywords)

    return {
        "overall_score": overall_score,
        "resume_keywords": resume_keywords,
        "jd_keywords": jd_keywords,
        "present_keywords": present_keywords,
        "missing_keywords": missing_keywords,
        "top_sentence_pairs": top_sentence_pairs[:top_k]
    }
