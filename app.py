"""
Streamlit UI — AI-Powered Healthcare Diagnosis Assistant
Run with:  streamlit run app.py
"""
import streamlit as st
from diagnosis_engine import GenerativeDiagnosisAssistant

st.set_page_config(page_title="AI Healthcare Diagnosis Assistant", page_icon="🩺", layout="centered")

st.title("🩺 AI-Powered Healthcare Diagnosis Assistant")
st.caption("A Generative AI project — powered by an LLM with a medical knowledge-base "
           "for retrieval-augmented generation (RAG).")

with st.sidebar:
    st.header("⚙️ Settings")
    use_llm = st.toggle("Use real LLM (needs internet)", value=True)
    st.markdown("---")
    st.markdown(
        "**Model used:** `google/flan-t5-large` (Hugging Face)\n\n"
        "Swap in `IBM watsonx.ai Granite` or `OpenAI GPT` by editing "
        "`diagnosis_engine.py`."
    )
    st.markdown("---")
    st.warning("⚠️ Educational project only. Not a substitute for professional "
               "medical advice, diagnosis, or treatment.")


@st.cache_resource(show_spinner="Loading generative model…")
def load_assistant(use_llm: bool):
    return GenerativeDiagnosisAssistant(use_llm=use_llm)


assistant = load_assistant(use_llm)

symptoms = st.text_area(
    "Describe your symptoms in your own words:",
    placeholder="e.g. I've had a high fever, joint pain, and a skin rash since yesterday...",
    height=120,
)

col1, col2 = st.columns([1, 1])
with col1:
    submit = st.button("🔍 Analyze Symptoms", type="primary", use_container_width=True)
with col2:
    clear = st.button("Clear", use_container_width=True)

if submit and symptoms.strip():
    with st.spinner("Analyzing symptoms with Generative AI..."):
        result = assistant.diagnose(symptoms)

    st.subheader("📋 AI Assessment")
    st.markdown(result["response"])

    with st.expander("🔎 Matched conditions (from knowledge base)"):
        st.write(result["matched_conditions"] or "No strong match found.")

    with st.expander("🧠 View the prompt sent to the LLM (for transparency)"):
        st.code(result["prompt"])

elif submit:
    st.error("Please describe your symptoms first.")

st.markdown("---")
st.caption("Built for the IBM Gen AI Virtual Internship • Retrieval-Augmented Generation demo")
