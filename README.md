

# Smart ATS – Resume & Job Description Matcher

Smart ATS is an AI-powered application that parses resumes, compares them with a job description, and generates a match score using semantic similarity.
It helps candidates and recruiters make data-driven decisions by identifying skill alignment, missing keywords, and strong sentence-level matches.

---

## Features

* PDF Resume and Job Description parsing
* Semantic matching using transformer-based embeddings
* Resume–JD match score (0–100)
* Identification of present and missing skill keywords
* Sentence-level similarity analysis
* Interactive Streamlit dashboard
* Downloadable CSV results

---

## Project Structure

```
├── app.py                   # Streamlit web application
├── pipeline.py              # Enhanced semantic matching pipeline
├── pipeline_hf.py           # Hugging Face based matching pipeline
├── requirements.txt         # Project dependencies
├── results_examples.json    # Sample output results
├── test_pdf.py              # Test script for enhanced pipeline
├── test_pipeline_hf.py      # Test script for HF pipeline
```

---

## How It Works

1. Upload resume PDF(s) and a job description PDF
2. Extract text from PDFs
3. Generate sentence and document embeddings
4. Compute cosine similarity between resume and job description
5. Extract keywords and identify matches and gaps
6. Generate a final match score and top sentence matches

---

## Streamlit Application

The Streamlit interface allows users to:

* Upload one job description PDF
* Upload multiple resume PDFs
* View match score, present keywords, missing keywords, and top matched sentences
* Download the results as a CSV file

### Run the Application

```bash
streamlit run app.py
```

---

## Matching Pipelines

### Enhanced Pipeline (pipeline.py)

* Uses PyMuPDF for reliable PDF text extraction
* Extracts noun-like phrases from resumes and job descriptions
* Performs both document-level and sentence-level semantic matching
* Outputs structured results including score, keywords, and matched sentence pairs

### Hugging Face Pipeline (pipeline_hf.py)

* Uses NLTK and Sentence Transformers
* Lightweight semantic matching approach
* Computes average similarity score
* Identifies overlapping and missing keywords
* Returns top matched sentence pairs

---

## Testing

Run enhanced pipeline test:

```bash
python test_pdf.py
```

Run Hugging Face pipeline test:

```bash
python test_pipeline_hf.py
```

---

## Sample Output

Example result format from `results_examples.json`:

```json
{
  "score": 88,
  "present": ["pytorch", "years experience"],
  "missing": ["docker", "model deployment"],
  "top_sentence_pairs": [
    {
      "resume_sentence": "...",
      "jd_sentence": "...",
      "similarity": 0.74
    }
  ]
}
```

---

## Tech Stack

* Python
* Streamlit
* Sentence Transformers (all-MiniLM-L6-v2)
* PyMuPDF, PyPDF2
* NLTK
* NumPy, Pandas
* Hugging Face Transformers

---

## Use Cases

* Resume self-evaluation
* ATS-style resume screening
* Job-fit analysis
* Skill gap identification
* Recruiter shortlisting support

---

## Future Improvements

* Skill weighting and importance scoring
* Role-specific scoring logic
* Multiple job description comparison
* Resume improvement suggestions
* API deployment

---



