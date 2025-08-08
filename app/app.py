import os
import streamlit as st
from dotenv import load_dotenv
import tempfile
from pypdf import PdfReader
import sys
import warnings


# Suppress warnings
warnings.filterwarnings("ignore", message="Some weights of")

# Add the parent directory to the path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.embedding_model import EmbeddingModel
from models.summary_generator import SummaryGenerator

load_dotenv()


# Initialize the embedding model
@st.cache_resource
def load_model():
    return EmbeddingModel()


# Initialize the summary generator
@st.cache_resource
def load_summary_generator():
    try:
        return SummaryGenerator()
    except Exception as e:
        st.warning(f"HuggingFace summary generator could not be loaded: {str(e)}")
        return None


def main():
    st.title("Candidate Recommendation Engine")

    # Job Description Input
    st.header("Job Description")
    job_description = st.text_area("Enter the job description", height=200)

    # Candidate Resume Input
    st.header("Candidate Resumes")
    input_method = st.radio(
        "Select input method", ["Upload Files", "Text Input", "Sample Data"]
    )

    candidates = []

    # Select how many top candidates to show
    max_options = 10
    num_display = st.slider(
        "Number of top candidates to display",
        min_value=1,
        max_value=max_options,
        value=min(5, max_options),
    )

    if input_method == "Upload Files":
        uploaded_files = st.file_uploader(
            "Upload resume files (text format preferred)",
            accept_multiple_files=True,
            type=["txt", "pdf"],
        )

        if uploaded_files:
            for file in uploaded_files:
                filename = file.name
                ext = os.path.splitext(filename)[1].lower()
                try:
                    if ext == ".pdf":
                        # Persist to a temp file for pypdf
                        with tempfile.NamedTemporaryFile(
                            delete=False, suffix=".pdf"
                        ) as tmp:
                            tmp.write(file.read())
                            tmp_path = tmp.name
                        try:
                            reader = PdfReader(tmp_path)
                            text = ""
                            for page in reader.pages:
                                page_text = page.extract_text() or ""
                                text += page_text + "\n"
                            if text.strip():
                                candidates.append({"name": filename, "resume": text})
                            else:
                                st.warning(f"No extractable text found in {filename}.")
                        finally:
                            os.unlink(tmp_path)
                    else:
                        # Treat as text
                        with tempfile.NamedTemporaryFile(delete=False) as tmp:
                            tmp.write(file.read())
                            tmp_path = tmp.name
                        try:
                            with open(
                                tmp_path, "r", encoding="utf-8", errors="ignore"
                            ) as f:
                                content = f.read()
                                candidates.append({"name": filename, "resume": content})
                        finally:
                            os.unlink(tmp_path)
                except Exception as e:
                    st.error(f"Error processing file {filename}: {str(e)}")
    elif input_method == "Text Input":
        # Text input for multiple candidates
        num_candidates = st.number_input("Number of candidates", min_value=1, value=3)

        for i in range(num_candidates):
            st.subheader(f"Candidate {i+1}")
            name = st.text_input(f"Name or ID for Candidate {i+1}")
            resume = st.text_area(f"Resume for Candidate {i+1}", height=150)

            if name and resume:
                candidates.append({"name": name, "resume": resume})

    # If Sample Data selected, load job description and resumes from data folder
    if input_method == "Sample Data":
        root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        data_dir = os.path.join(root_dir, "data")
        # Load sample job description
        try:
            with open(
                os.path.join(data_dir, "sample_job_description.txt"),
                "r",
                errors="ignore",
            ) as f:
                job_description = f.read()
            st.subheader("Loaded Sample Job Description")
            st.write(job_description)
        except Exception as e:
            st.error(f"Error loading sample job description: {str(e)}")
        # Load sample resumes
        st.subheader("Loaded Sample Resumes")
        for file_name in sorted(os.listdir(data_dir)):
            if file_name.startswith("sample_resume") and file_name.endswith(".txt"):
                try:
                    with open(
                        os.path.join(data_dir, file_name), "r", errors="ignore"
                    ) as f:
                        content = f.read()
                    candidates.append({"name": file_name, "resume": content})
                    st.write(f"- {file_name}")
                except Exception as e:
                    st.error(f"Error loading sample resume {file_name}: {str(e)}")
        st.markdown("---")

    # Load summary generator
    summary_gen = load_summary_generator()

    # Process button
    if st.button("Find Best Candidates") and job_description and candidates:
        with st.spinner("Processing..."):
            model = load_model()
            job_embedding = model.generate_embedding(job_description)

            results = []
            for candidate in candidates:
                resume_emb = model.generate_embedding(candidate["resume"])
                similarity = model.compute_similarity(job_embedding, resume_emb)
                entry = {"name": candidate["name"], "similarity": similarity}
                if summary_gen:
                    with st.spinner(f"Generating summary for {candidate['name']}..."):
                        entry["summary"] = summary_gen.generate_summary(
                            job_description, candidate["resume"]
                        )
                results.append(entry)

            # Sort and display
            results.sort(key=lambda x: x["similarity"], reverse=True)

            st.header("Top Candidates")
            for i, result in enumerate(results[:num_display]):
                with st.container():
                    st.subheader(f"{i+1}. {result['name']}")
                    st.write(f"Similarity Score: {result['similarity']:.4f}")
                    if "summary" in result:
                        st.write("Why this candidate is a good fit:")
                        st.write(result["summary"])
                    st.markdown("---")


if __name__ == "__main__":
    main()
