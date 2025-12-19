# test_pipeline_hf.py

from pipeline_hf import extract_text_from_pdf, compute_semantic_match

# Paths to PDFs
resume_pdf = "samples/resume_sample.pdf"
jd_pdf = "samples/jd_sample.pdf"

# Extract text
resume_text = extract_text_from_pdf(resume_pdf)
jd_text = extract_text_from_pdf(jd_pdf)

# Compute semantic match
out = compute_semantic_match(resume_text, jd_text)

# Display results
print(f"Overall Score: {round(out['overall_score']*100, 2)}")
print(f"Present Keywords: {out['present_keywords']}")
print(f"Missing Keywords: {out['missing_keywords']}")
print("Top matched sentences:")
for pair in out["top_sentence_pairs"]:
    print(f"RESUME: {pair['resume_sentence']}")
    print(f"JD:     {pair['jd_sentence']}")
    print(f"SIM:    {pair['similarity']:.3f}\n")
