# app/main.py  — add these 4 lines at the very top
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# app/main.py
import streamlit as st
import time
from app.rag import retrieve_evidence, index_medical_knowledge
from app.drug_checker import check_drug_interactions, extract_medications_from_text
from app.reasoning import run_reasoning
from app.critic import run_with_critique

# ── Page config ───────────────────────────────────────────────────────────
st.set_page_config(
    page_title="MediSync AI",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1e3a5f;
        margin-bottom: 0;
    }
    .sub-header {
        font-size: 1rem;
        color: #666;
        margin-bottom: 2rem;
    }
    .diagnosis-card {
        background: #f8f9fa;
        border-left: 4px solid #1e3a5f;
        padding: 1rem 1.2rem;
        border-radius: 0 8px 8px 0;
        margin-bottom: 1rem;
    }
    .diagnosis-card.high {
        border-left-color: #e74c3c;
    }
    .diagnosis-card.medium {
        border-left-color: #f39c12;
    }
    .diagnosis-card.low {
        border-left-color: #27ae60;
    }
    .warning-box {
        background: #fff3cd;
        border: 1px solid #ffc107;
        border-radius: 8px;
        padding: 0.8rem 1rem;
        margin-bottom: 0.5rem;
    }
    .score-badge {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 12px;
        font-size: 0.85rem;
        font-weight: 600;
    }
    .metric-row {
        display: flex;
        gap: 1rem;
        margin-bottom: 1rem;
    }
    .stButton>button {
        background-color: #1e3a5f;
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.6rem 2rem;
        font-size: 1rem;
        font-weight: 600;
        width: 100%;
    }
    .stButton>button:hover {
        background-color: #2980b9;
    }
</style>
""", unsafe_allow_html=True)


# ── Sidebar ───────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## MediSync AI")
    st.markdown("*Clinical Decision Support*")
    st.divider()

    st.markdown("### Model")
    st.info("Mistral Nemo 12B\n(via Ollama)")

    st.markdown("### Knowledge Base")
    if st.button("Index Medical Knowledge", key="index_btn"):
        with st.spinner("Fetching PubMed abstracts..."):
            index_medical_knowledge()
        st.success("Knowledge base ready!")

    st.markdown("### Settings")
    max_retries = st.slider("Max critique retries", 1, 3, 2)
    top_k = st.slider("Evidence documents", 3, 8, 5)

    st.divider()
    st.markdown("### Sample Cases")
    samples = {
        "Heart Attack": """Patient: 67-year-old male
Chief complaint: Sudden onset chest pain radiating to left arm, shortness of breath, sweating for 2 hours.
Vitals: BP 160/95, HR 102, RR 22, SpO2 94%
History: Hypertension, Type 2 diabetes
Medications: aspirin, metformin, lisinopril
Labs: Elevated troponin suspected""",

        "Pneumonia": """Patient: 45-year-old female
Chief complaint: Fever, productive cough, shortness of breath for 3 days.
Vitals: BP 118/76, HR 95, RR 24, SpO2 91%, Temp 38.9C
History: Smoker, no chronic conditions
Medications: ibuprofen for fever
Labs: WBC elevated, chest X-ray shows consolidation""",

        "Stroke": """Patient: 72-year-old male
Chief complaint: Sudden onset right-sided weakness, slurred speech, facial drooping.
Vitals: BP 185/110, HR 88, RR 16, SpO2 98%
History: Atrial fibrillation, hypertension
Medications: warfarin, aspirin, metoprolol
Time since onset: 90 minutes"""
    }

    for name, case in samples.items():
        if st.button(f"Load: {name}", key=f"sample_{name}"):
            st.session_state["patient_case"] = case


# ── Main content ──────────────────────────────────────────────────────────
st.markdown('<p class="main-header">MediSync</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">AI-powered clinical decision support with self-critiquing diagnosis</p>',
            unsafe_allow_html=True)

# Input area
col1, col2 = st.columns([2, 1])

with col1:
    patient_case = st.text_area(
        "Patient Case",
        value=st.session_state.get("patient_case", ""),
        height=220,
        placeholder="""Enter patient details:
- Age, gender
- Chief complaint
- Vitals (BP, HR, RR, SpO2, Temp)
- Medical history
- Current medications
- Lab results / findings""",
        label_visibility="collapsed"
    )

with col2:
    st.markdown("#### How it works")
    st.markdown("""
    1. **RAG** retrieves relevant PubMed evidence
    2. **Drug checker** flags interactions via FDA
    3. **Mistral Nemo** reasons over all evidence
    4. **Critic AI** scores and validates the diagnosis
    5. Auto-retries if quality score < 0.70
    """)

analyze_btn = st.button("Analyze Patient Case", type="primary")

# ── Pipeline execution ────────────────────────────────────────────────────
if analyze_btn and patient_case.strip():
    st.divider()

    # Progress tracking
    progress = st.progress(0)
    status = st.empty()

    # Step 1: RAG
    status.markdown("**Retrieving medical evidence from PubMed...**")
    progress.progress(15)
    evidence = retrieve_evidence(patient_case, top_k=top_k)
    progress.progress(35)

    # Step 2: Drug checker
    status.markdown("**Checking drug interactions via FDA database...**")
    meds = extract_medications_from_text(patient_case)
    drug_result = check_drug_interactions(meds)
    progress.progress(50)

    # Step 3: Reasoning + critique
    status.markdown("**Running Mistral Nemo reasoning engine + self-critique...**")
    start_time = time.time()
    final_diagnosis, critique = run_with_critique(
        patient_case=patient_case,
        evidence=evidence,
        drug_warnings=drug_result["warnings"],
        reasoning_fn=run_reasoning,
        max_retries=max_retries
    )
    elapsed = time.time() - start_time
    progress.progress(100)
    status.markdown(f"**Analysis complete in {elapsed:.1f}s**")

    # ── Results layout ────────────────────────────────────────────────────
    st.markdown("## Differential Diagnosis")

    # Critique score banner
    score = critique.get("overall_score", 0)
    passed = critique.get("passed", False)
    score_color = "#27ae60" if passed else "#e74c3c"
    score_label = "PASSED" if passed else "NEEDS REVIEW"

    st.markdown(
        f'<div style="background:{score_color}15; border:1px solid {score_color}; '
        f'border-radius:8px; padding:0.8rem 1.2rem; margin-bottom:1.5rem;">'
        f'<span style="color:{score_color}; font-weight:700;">AI Quality Score: '
        f'{score:.2f} — {score_label}</span>&nbsp;&nbsp;'
        f'<span style="color:#666; font-size:0.9rem;">{critique.get("critique", "")}</span>'
        f'</div>',
        unsafe_allow_html=True
    )

    # Diagnoses
    diagnoses = final_diagnosis.get("diagnoses", [])
    for i, d in enumerate(diagnoses):
        conf = d.get("confidence", 0)
        if conf >= 0.7:
            card_class = "high"
            conf_color = "#e74c3c"
        elif conf >= 0.4:
            card_class = "medium"
            conf_color = "#f39c12"
        else:
            card_class = "low"
            conf_color = "#27ae60"

        with st.expander(
            f"{'🔴' if conf >= 0.7 else '🟡' if conf >= 0.4 else '🟢'} "
            f"**{d.get('name', 'Unknown')}** — {conf:.0%} confidence",
            expanded=(i == 0)
        ):
            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown("**Clinical Reasoning**")
                st.write(d.get("reasoning", "N/A"))
                st.markdown("**Supporting Symptoms**")
                symptoms = d.get("supporting_symptoms", [])
                if symptoms:
                    st.write(", ".join(symptoms))
            with col_b:
                # st.markdown("**Evidence Sources**")
                # for src in d.get("sources", []):
                #     st.markdown(f"- `{src}`")
                st.markdown("**Evidence Sources**")
                for src in d.get("sources", []):
                    if ":" in src:
                        pubmed_id = src.split(":")[-1].strip()
                        url = f"https://pubmed.ncbi.nlm.nih.gov/{pubmed_id}/"
                        st.markdown(f"- [View on PubMed — {src}]({url})")
                    else:
                        st.markdown(f"- {src}")
                st.markdown("**Recommended Tests**")
                for test in d.get("recommended_tests", []):
                    st.markdown(f"- {test}")

    # Drug warnings
    if final_diagnosis.get("drug_warnings"):
        st.markdown("## Drug Interaction Warnings")
        for w in final_diagnosis["drug_warnings"]:
            st.warning(w)

    # Immediate concerns
    if final_diagnosis.get("immediate_concerns") not in [None, "None identified", "N/A"]:
        st.error(f"**Immediate Concern:** {final_diagnosis['immediate_concerns']}")

    # Two-column bottom section
    st.divider()
    col3, col4 = st.columns(2)

    with col3:
        st.markdown("### Critique Dimensions")
        dims = critique.get("dimensions", {})
        for dim, score_val in dims.items():
            label = dim.replace("_", " ").title()
            st.markdown(f"**{label}**")
            st.progress(score_val)

    with col4:
        st.markdown("### Retrieved Evidence")
        for ev in evidence[:3]:
            st.markdown(
                # f'<div style="background:#f0f4f8; border-radius:6px; '
                # f'padding:0.6rem 0.8rem; margin-bottom:0.5rem; font-size:0.85rem;">'
                # f'<b>{ev["source"]}</b> — relevance: {ev["relevance"]:.2f}<br>'
                # f'{ev["text"][:180]}...'
                # f'</div>',
                f'<div style="background:var(--secondary-background-color); border:1px solid #444; border-radius:6px; '
                f'padding:0.6rem 0.8rem; margin-bottom:0.5rem; font-size:0.85rem; color:var(--text-color);">'
                f'<b>{ev["source"]}</b> — relevance: {ev["relevance"]:.2f}<br>'
                f'{ev["text"][:180]}...'
                f'</div>',
                unsafe_allow_html=True
            )

    # Detected medications
    if meds:
        st.markdown("### Detected Medications")
        cols = st.columns(len(meds))
        for i, med in enumerate(meds):
            cols[i].markdown(
                # f'<div style="background:#e8f4fd; border-radius:6px; '
                # f'padding:0.4rem 0.8rem; text-align:center; font-size:0.9rem;">'
                # f'{med.title()}</div>',
                f'<div style="background:#1e3a5f; border-radius:6px; '
                f'padding:0.4rem 0.8rem; text-align:center; font-size:0.9rem; color:#ffffff; font-weight:600;">'
                f'{med.title()}</div>',
                unsafe_allow_html=True
            )

elif analyze_btn and not patient_case.strip():
    st.warning("Please enter a patient case before analyzing.")