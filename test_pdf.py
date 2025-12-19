from pipeline import load_model, extract_text_from_pdf_bytes, match_resume_to_jd

# Load model once
model = load_model()

# --- Load and extract Resume PDF ---
resume_path = "samples/resume_sample.pdf"
with open(resume_path, "rb") as f:
    resume_bytes = f.read()
resume_text = extract_text_from_pdf_bytes(resume_bytes)

# --- Load and extract JD PDF ---
jd_path = "samples/jd_sample.pdf"
with open(jd_path, "rb") as f:
    jd_bytes = f.read()
jd_text = extract_text_from_pdf_bytes(jd_bytes)

# --- Run matcher ---
out = match_resume_to_jd(model, resume_text, jd_text)

# --- Print results ---
print("Score:", out["score"])
print("Raw similarity:", out["raw_sim"])
print("Resume phrases:", out["resume_phrases"])
print("JD phrases:", out["jd_phrases"])
print("Present keywords:", out["present"])
print("Missing keywords:", out["missing"])
print("Top matched sentence pairs:")
for pair in out["top_sentence_pairs"]:
    print(f"RESUME: {pair['resume_sentence']}")
    print(f"JD:     {pair['jd_sentence']}")
    print(f"SIM:    {pair['similarity']:.3f}\n")
