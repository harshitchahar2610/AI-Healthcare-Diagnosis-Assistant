"""
AI-Powered Healthcare Diagnosis Assistant
------------------------------------------
Core engine module.

Architecture (RAG + Generative AI):
  1. User describes symptoms in free text.
  2. RETRIEVAL: match the described symptoms against a curated
     disease-symptom knowledge base (grounding context) using
     TF-IDF / token-overlap similarity.
  3. AUGMENTED PROMPT: the top matching conditions are injected into a
     structured prompt template.
  4. GENERATION: a Large Language Model (Hugging Face transformers
     pipeline, e.g. google/flan-t5-large, or IBM watsonx Granite via API)
     generates a natural-language explanation, likely conditions,
     precautions and a recommendation.

This file is self-contained: the retrieval part runs with only
pandas (no internet needed). The generation part will use an LLM if
the `transformers` (or watsonx / OpenAI) library + internet is
available; otherwise it gracefully falls back to a template-based
generator so the assistant still works offline / in restricted
environments.
"""

import os
import re
import pandas as pd

KB_PATH = os.path.join(os.path.dirname(__file__), "data", "disease_symptom_kb.csv")


class KnowledgeBase:
    """Loads and searches the disease-symptom knowledge base."""

    def __init__(self, path: str = KB_PATH):
        self.df = pd.read_csv(path)
        self.df["symptom_list"] = self.df["symptoms"].apply(
            lambda s: [tok.strip().lower() for tok in s.split(",")]
        )

    @staticmethod
    def _tokenize(text: str):
        text = text.lower()
        text = re.sub(r"[^a-z\s]", " ", text)
        return set(t for t in text.split() if len(t) > 2)

    def retrieve(self, user_text: str, top_k: int = 3):
        """Return the top_k most relevant diseases for the given free-text
        symptom description, using simple weighted token/phrase overlap.
        This acts as the 'Retrieval' step of a RAG pipeline."""
        user_tokens = self._tokenize(user_text)
        scores = []
        for _, row in self.df.iterrows():
            kb_symptom_phrases = row["symptom_list"]
            phrase_hits = sum(
                1 for phrase in kb_symptom_phrases if phrase in user_text.lower()
            )
            kb_tokens = self._tokenize(row["symptoms"])
            token_overlap = len(user_tokens & kb_tokens)
            score = phrase_hits * 2 + token_overlap  # weight exact phrase matches higher
            if score > 0:
                scores.append((score, row))

        scores.sort(key=lambda x: x[0], reverse=True)
        top = [row for _, row in scores[:top_k]]
        return top


class GenerativeDiagnosisAssistant:
    """Wraps an LLM (or fallback generator) to turn retrieved context
    into a friendly, structured diagnosis-assistant response."""

    PROMPT_TEMPLATE = """You are a careful, empathetic medical information assistant.
A patient describes these symptoms: "{symptoms}"

Here is reference information retrieved from a verified medical knowledge base
about conditions that share similar symptoms:
{context}

Using ONLY the reference information above, write a helpful response that:
1. Lists the most likely possible conditions (do not claim certainty).
2. Briefly explains why each condition matches the symptoms.
3. Gives clear, practical precautions / self-care steps.
4. States the urgency level (Low / Medium / High) and when to see a doctor.
5. Ends with a clear disclaimer that this is not a medical diagnosis and a
   licensed physician should be consulted.

Keep the tone calm, clear, and non-alarming."""

    def __init__(self, use_llm: bool = True, model_name: str = "google/flan-t5-large"):
        self.kb = KnowledgeBase()
        self.use_llm = use_llm
        self.model_name = model_name
        self.generator = None
        if use_llm:
            self._try_load_llm()

    def _try_load_llm(self):
        """Attempt to load a real Hugging Face generative model.
        Falls back silently to template mode if unavailable
        (e.g. no internet / no GPU in this environment)."""
        try:
            from transformers import pipeline
            self.generator = pipeline("text2text-generation", model=self.model_name)
            print(f"[INFO] Loaded generative model: {self.model_name}")
        except Exception as e:
            print(f"[WARN] Could not load LLM ({e}). Falling back to template mode.")
            self.generator = None

    def build_context(self, matches):
        if not matches:
            return "No closely matching conditions were found in the knowledge base."
        lines = []
        for row in matches:
            lines.append(
                f"- {row['disease']} (severity: {row['severity']}): "
                f"typical symptoms = {row['symptoms']}; "
                f"recommended precautions = {row['precautions']}"
            )
        return "\n".join(lines)

    def diagnose(self, user_symptoms: str) -> dict:
        matches = self.kb.retrieve(user_symptoms)
        context = self.build_context(matches)
        prompt = self.PROMPT_TEMPLATE.format(symptoms=user_symptoms, context=context)

        if self.generator is not None:
            output = self.generator(prompt, max_new_tokens=350)[0]["generated_text"]
        else:
            output = self._template_fallback(user_symptoms, matches)

        return {
            "prompt": prompt,
            "matched_conditions": [row["disease"] for row in matches],
            "response": output,
        }

    def _template_fallback(self, user_symptoms: str, matches) -> str:
        """Deterministic natural-language generator used when no LLM
        backend is reachable, so the assistant remains fully functional
        offline (useful for demos without internet/API access)."""
        if not matches:
            return (
                "I couldn't confidently match your symptoms to a condition in my "
                "knowledge base. Please consult a licensed physician for an accurate "
                "evaluation, especially if symptoms are severe or persistent.\n\n"
                "Disclaimer: This tool provides general information only and is not "
                "a medical diagnosis."
            )

        parts = [f'Based on the symptoms you described ("{user_symptoms}"), here are possible conditions to be aware of:\n']
        for row in matches:
            parts.append(
                f"• {row['disease']} — Urgency: {row['severity']}\n"
                f"   Why it may match: shares symptoms such as {row['symptoms']}.\n"
                f"   Suggested precautions: {row['precautions']}.\n"
            )

        highest = max(matches, key=lambda r: {"Low": 1, "Medium": 2, "High": 3}[r["severity"]])
        if highest["severity"] == "High":
            urgency_note = "Some matched conditions are potentially serious — please seek medical attention promptly."
        elif highest["severity"] == "Medium":
            urgency_note = "Monitor your symptoms closely and consult a doctor if they worsen or persist beyond a couple of days."
        else:
            urgency_note = "Symptoms appear mild; home care is usually sufficient, but consult a doctor if they persist."

        parts.append(f"\n{urgency_note}")
        parts.append(
            "\nDisclaimer: This is an AI-generated informational summary, NOT a "
            "medical diagnosis. Always consult a licensed physician for accurate "
            "diagnosis and treatment."
        )
        return "\n".join(parts)


if __name__ == "__main__":
    assistant = GenerativeDiagnosisAssistant(use_llm=False)  # template mode for offline demo
    demo_input = "I have high fever, severe headache, joint pain and a rash since yesterday"
    result = assistant.diagnose(demo_input)
    print("=" * 70)
    print("USER INPUT:", demo_input)
    print("=" * 70)
    print(result["response"])
