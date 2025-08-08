import os
from typing import Optional

from transformers import pipeline


class SummaryGenerator:
    """Minimal paragraph generator explaining candidate-job fit."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        max_length: int = 160,
    ) -> None:
        self.model_name = model_name or os.getenv(
            "SUMMARY_MODEL_NAME", "google/flan-t5-small"
        )
        self.max_length = max_length
        self.pipe = pipeline(
            task="text2text-generation",
            model=self.model_name,
            tokenizer=self.model_name,
            device=-1,
        )

    def _build_prompt(self, job_description: str, resume: str) -> str:
        jd = (job_description or "").strip()
        cv = (resume or "").strip()
        # Truncate to reduce risk of exceeding model context
        jd = jd[:2000]
        cv = cv[:5000]
        return (
            "You are a recruiting assistant.\n"
            "Given a Job Description and a Candidate Resume, write a single concise\n"
            "paragraph explaining why the candidate is a good fit.\n\n"
            f"Job Description:\n{jd}\n\n"
            f"Candidate Resume:\n{cv}\n\n"
        )

    def generate_summary(self, job_description: str, resume: str) -> str:
        if not job_description or not resume:
            return "Insufficient input to generate a summary."
        prompt = self._build_prompt(job_description, resume)
        try:
            outputs = self.pipe(prompt, max_length=self.max_length, do_sample=False)
            return outputs[0]["generated_text"].strip()
        except Exception as e:
            return (
                "Could not generate summary automatically. "
                f"Reason: {type(e).__name__}: {str(e)}"
            )
