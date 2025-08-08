# Candidate Recommendation Engine

Streamlit app that ranks candidates by how well their resumes match a job description, and optionally generates a short paragraph explaining the fit.

## Setup

1. Clone this repository
2. Install dependencies:

```
pip install -r requirements.txt
```

3. Optional: Create a `.env` file in the root directory to tweak summarization behavior:

```
# Override the default HF model for summaries (T5/FLAN text2text recommended)
SUMMARY_MODEL_NAME=google/flan-t5-small
# Optional: input length caps for prompt building (characters)
SUMMARY_PROMPT_JD_CHARS=2000
SUMMARY_PROMPT_RESUME_CHARS=5000
```

4. Run the app:

```
streamlit run app/app.py
```

## Features

- Enter a job description
- Provide resumes via file upload (txt/pdf), direct text input, or use included sample data
- See candidates ranked by cosine similarity of embeddings to the job description
- AI-generated paragraph explaining why each candidate is a fit

## Approach

- Embeddings: sentence-transformers (all-MiniLM-L6-v2) for job description and resumes
- Ranking: cosine similarity of embeddings
- UI: Streamlit
- Summaries: Hugging Face text2text model (default google/flan-t5-small) to produce a short paragraph

## Notes

- Resumes are expected to be text or convertible to text; PDFs are read as text best-effort
- The first time summaries run, the model downloads from Hugging Face (requires internet)
- You can disable summaries by not setting a model or if loading fails; ranking still works
