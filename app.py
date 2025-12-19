import streamlit as st
from pipeline_hf import compute_semantic_match, extract_text_from_pdf_bytes

st.set_page_config(page_title="Smart ATS Dashboard", layout="wide")
st.title("Smart ATS - Resume & JD Matcher")

# Upload JD PDF
jd_file = st.file_uploader("Upload Job Description PDF", type=["pdf"])
if jd_file:
    jd_bytes = jd_file.read()
    jd_text = extract_text_from_pdf_bytes(jd_bytes)
    st.success("JD PDF uploaded and processed!")

# Upload Resume PDFs
resume_files = st.file_uploader("Upload Resume PDFs (Multiple allowed)", type=["pdf"], accept_multiple_files=True)
if resume_files and jd_file:
    results = []
    for resume_file in resume_files:
        resume_bytes = resume_file.read()
        resume_text = extract_text_from_pdf_bytes(resume_bytes)
        
        out = compute_semantic_match(resume_text, jd_text)
        results.append({
            "Resume": resume_file.name,
            "Score": out["score"],
            "Present Keywords": ", ".join(out["present"]),
            "Missing Keywords": ", ".join(out["missing"]),
            "Top Matches": "\n".join([f"{pair['resume_sentence']} -> {pair['jd_sentence']} (SIM: {pair['similarity']:.2f})"
                                      for pair in out["top_sentence_pairs"]])
        })
    
    # Display results as table
    import pandas as pd
    df = pd.DataFrame(results)
    st.subheader("Matching Results")
    st.dataframe(df)

    # Expandable details for each resume
    for res in results:
        with st.expander(f"Details: {res['Resume']}"):
            st.markdown(f"**Overall Score:** {res['Score']}")
            st.markdown(f"**Present Keywords:** {res['Present Keywords']}")
            st.markdown(f"**Missing Keywords:** {res['Missing Keywords']}")
            st.markdown(f"**Top Matched Sentences:**\n{res['Top Matches']}")

    # Option to download results
    csv = df.to_csv(index=False).encode('utf-8')
    st.download_button("Download Results as CSV", data=csv, file_name="ATS_results.csv", mime="text/csv")
