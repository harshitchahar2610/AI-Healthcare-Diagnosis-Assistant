# 🩺 AI-Powered Healthcare Diagnosis Assistant

A Generative AI project built for the **IBM Virtual Internship — Gen AI domain**.

## Overview
This assistant takes a patient's free-text description of symptoms and uses a
**Retrieval-Augmented Generation (RAG)** pipeline to generate a grounded,
structured response: likely conditions, explanations, precautions, and
urgency level — with a clear medical disclaimer.

## Files
| File | Purpose |
|---|---|
| `AI_Healthcare_Diagnosis_Assistant.ipynb` | Main notebook — full pipeline, explanations, and demo runs |
| `diagnosis_engine.py` | Core reusable Python module (retriever + LLM wrapper) |
| `app.py` | Streamlit web app UI |
| `data/disease_symptom_kb.csv` | Curated knowledge base used for grounding |
| `requirements.txt` | Python dependencies |

## How to run
```bash
pip install -r requirements.txt

# Option A: Jupyter notebook
jupyter notebook AI_Healthcare_Diagnosis_Assistant.ipynb

# Option B: Streamlit web app
streamlit run app.py
```

## Gen AI model used
- Default: Hugging Face `google/flan-t5-large` (text2text-generation)
- Easily swappable for **IBM watsonx.ai Granite** or **OpenAI GPT** by editing
  the `_try_load_llm` / `generate_response` functions.

## Disclaimer
This is an educational project only. It is **not** a certified medical device
and must not be used for real clinical decisions. Always consult a licensed
physician.
