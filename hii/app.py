import streamlit as st
import os
import io
import pandas as pd
import numpy as np

# Import parser functions
from parser.resume_parser import parse_resume
from parser.jd_parser import parse_job_description

# Import RAG and Vector Store functions
from rag.chunker import chunk_segmented_document
from rag.embedder import get_embeddings
from rag.vector_store import LocalFAISSStore

# Import scoring and chatbot agents
from evaluation.scoring import calculate_overall_score
from chatbot.agent import generate_score_explanation, chat_with_agent
from config.settings import DEFAULT_JOB_DESCRIPTIONS

# Set page configurations
st.set_page_config(
    page_title="AI Hiring Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ----------------------------------------------------
# PREMIUM DESIGN CSS INJECTION (HSL, Glassmorphism, Outfit font)
# ----------------------------------------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&display=swap');
    
    /* Global styles */
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Premium Gradient Title */
    .header-gradient {
        background: linear-gradient(90deg, #6366f1 0%, #a855f7 50%, #ec4899 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700;
        font-size: 2.8rem;
        margin-bottom: 5px;
    }
    
    .subheader-text {
        color: #9ca3af;
        font-size: 1.15rem;
        margin-bottom: 30px;
    }

    /* Glassmorphism Metric Cards */
    .glass-card {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 20px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.25);
        backdrop-filter: blur(8px);
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    .glass-card:hover {
        transform: translateY(-4px);
        border-color: rgba(99, 102, 241, 0.4);
    }
    
    .metric-title {
        font-size: 0.9rem;
        color: #9ca3af;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        margin-bottom: 8px;
    }
    
    .metric-value {
        font-size: 2.2rem;
        font-weight: 700;
        color: #ffffff;
    }
    
    /* Pill Badges */
    .badge {
        display: inline-block;
        padding: 6px 14px;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
        margin: 4px;
        text-transform: capitalize;
    }
    .badge-success {
        background-color: rgba(16, 185, 129, 0.12);
        color: #34d399;
        border: 1px solid rgba(16, 185, 129, 0.3);
    }
    .badge-warning {
        background-color: rgba(245, 158, 11, 0.12);
        color: #fbbf24;
        border: 1px solid rgba(245, 158, 11, 0.3);
    }
    .badge-danger {
        background-color: rgba(239, 68, 68, 0.12);
        color: #f87171;
        border: 1px solid rgba(239, 68, 68, 0.3);
    }
    
    /* Chat Bubble Design */
    .chat-bubble {
        padding: 15px;
        border-radius: 12px;
        margin-bottom: 12px;
        line-height: 1.5;
    }
    .user-bubble {
        background: rgba(99, 102, 241, 0.15);
        border: 1px solid rgba(99, 102, 241, 0.3);
        margin-left: 20%;
        color: #e0e7ff;
    }
    .bot-bubble {
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(255, 255, 255, 0.08);
        margin-right: 20%;
        color: #f3f4f6;
    }
    
</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------
# APPLICATION INITIALIZATION & SESSION STATES
# ----------------------------------------------------
if "jd_data" not in st.session_state:
    # Default to Software Engineer initially
    st.session_state.jd_data = parse_job_description(
        "\n".join(DEFAULT_JOB_DESCRIPTIONS["Software Engineer"]["responsibilities"]) + 
        "\nRequired skills: " + ", ".join(DEFAULT_JOB_DESCRIPTIONS["Software Engineer"]["required_skills"])
    )
    st.session_state.jd_title = "Software Engineer"
    st.session_state.jd_raw = "Please write or select a job description..."

if "candidates_data" not in st.session_state:
    st.session_state.candidates_data = []

if "global_store" not in st.session_state:
    # Initialize local vector database
    st.session_state.global_store = LocalFAISSStore()

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Preload local model into RAM
with st.spinner("⚡ Loading Local Semantic Embedding Model (all-MiniLM-L6-v2) into RAM..."):
    # This triggers get_embedding_model inside embedder and caches it
    from rag.embedder import get_embedding_model
    get_embedding_model()

# ----------------------------------------------------
# SIDEBAR NAVIGATION
# ----------------------------------------------------
st.sidebar.markdown("<div style='text-align: center; padding-bottom: 20px;'><h2 style='color:#6366f1;'>🤖 SmartHire</h2><p style='color:#9ca3af;'>Intelligent Hiring Platform</p></div>", unsafe_allow_html=True)

# Role Selector
user_role = st.sidebar.selectbox(
    "Select Interface View",
    ["Recruiter Dashboard", "Candidate Assessment"],
    help="Switch between candidate screening dashboard or individual career assessment reports."
)

# API Configurations
st.sidebar.markdown("---")
st.sidebar.subheader("Configuration")
gemini_api_key = st.sidebar.text_input("Gemini API Key", type="password", help="Enter your Gemini 2.5 API Key to enable explanation highlights and direct conversational chat.")

# Persist API Key in environment if provided
if gemini_api_key:
    os.environ["GEMINI_API_KEY"] = gemini_api_key

st.sidebar.info(
    "💡 **Token-Optimized Design:** Resumes are parsed, cleaned, and semantically compared locally. API token usage is minimized."
)

# ----------------------------------------------------
# MAIN LAYOUT RENDERING
# ----------------------------------------------------
st.markdown("<div class='header-gradient'>AI-Powered Intelligent Hiring Assistant</div>", unsafe_allow_html=True)
st.markdown("<div class='subheader-text'>Analyze profiles, match resumes semantically, and generate explainable feedback using local RAG.</div>", unsafe_allow_html=True)

# ----------------------------------------------------
# 1. RECRUITER DASHBOARD VIEW
# ----------------------------------------------------
if user_role == "Recruiter Dashboard":
    tab_jd, tab_shortlist, tab_compare = st.tabs(["📋 Job Requirements", "📊 Candidate Shortlist", "⚖️ Side-by-Side Comparison"])
    
    # ---- SUB-TAB: JD EDITOR ----
    with tab_jd:
        st.subheader("Configure Target Job Description")
        
        # Select predefined template or write custom
        jd_option = st.selectbox(
            "Select Job Template or Choose Custom",
            list(DEFAULT_JOB_DESCRIPTIONS.keys()) + ["Create Custom JD"]
        )
        
        if jd_option != "Create Custom JD":
            template = DEFAULT_JOB_DESCRIPTIONS[jd_option]
            # Construct a raw text representation of the template
            constructed_jd = f"{template['title']}\n\n"
            constructed_jd += "Responsibilities:\n" + "\n".join([f"- {r}" for r in template['responsibilities']]) + "\n\n"
            constructed_jd += f"Required Experience: {template['min_experience_years']}+ years\n\n"
            constructed_jd += f"Required Education: {template['education_requirements'][0]}\n\n"
            constructed_jd += "Required Skills: " + ", ".join(template['required_skills']) + "\n"
            constructed_jd += "Preferred Skills: " + ", ".join(template['preferred_skills'])
            
            jd_text = st.text_area("Edit Selected Job Details", value=constructed_jd, height=300)
            selected_title = template['title']
        else:
            jd_text = st.text_area("Paste Your Custom Job Description details here", value="", placeholder="Paste standard job post text...", height=300)
            selected_title = "Custom Job Position"
            
        if st.button("Apply Job Requirements", type="primary"):
            if jd_text.strip():
                parsed = parse_job_description(jd_text)
                st.session_state.jd_data = parsed
                st.session_state.jd_title = parsed["title"] if parsed["title"] != "Custom Job Position" else selected_title
                st.session_state.jd_raw = jd_text
                st.success(f"Successfully loaded and structured job details for: **{st.session_state.jd_title}**!")
            else:
                st.warning("Please input job details before applying requirements.")
                
        # Display structured layout of the active JD
        st.markdown("---")
        st.subheader("Structured Active Requirements")
        col_jd1, col_jd2 = st.columns(2)
        with col_jd1:
            st.markdown(f"**Target Role:** {st.session_state.jd_title}")
            st.markdown(f"**Minimum Experience Required:** {st.session_state.jd_data.get('min_experience_years', 2)} years")
            st.markdown(f"**Required Degree Level:** {st.session_state.jd_data.get('education_requirements', ['Bachelor'])[0]}")
        with col_jd2:
            st.write("**Key Required Skills:**")
            skills_pills = "".join([f"<span class='badge badge-success'>{s}</span>" for s in st.session_state.jd_data.get("required_skills", [])])
            st.markdown(skills_pills, unsafe_allow_html=True)
            
            st.write("**Preferred Skills / Extras:**")
            pref_pills = "".join([f"<span class='badge badge-warning'>{s}</span>" for s in st.session_state.jd_data.get("preferred_skills", [])])
            st.markdown(pref_pills, unsafe_allow_html=True)

    # ---- SUB-TAB: CANDIDATE SHORTLIST ----
    with tab_shortlist:
        col_up1, col_up2 = st.columns(2)
        
        with col_up1:
            st.subheader("Upload Custom Resumes")
            uploaded_resumes = st.file_uploader(
                "Select Resume Files (PDF/DOCX/JSONL) to evaluate against active JD",
                type=["pdf", "docx", "jsonl"],
                accept_multiple_files=True
            )
            
            if uploaded_resumes:
                if st.button("Evaluate & Index Custom Batch", type="primary"):
                    # Clear previous candidates
                    st.session_state.candidates_data = []
                    st.session_state.global_store = LocalFAISSStore()
                    
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    from parser.resume_parser import parse_jsonl_dataset
                    
                    for idx, res_file in enumerate(uploaded_resumes):
                        status_text.text(f"Processing candidate {idx+1}/{len(uploaded_resumes)}: {res_file.name}...")
                        
                        try:
                            file_bytes = res_file.read()
                            if res_file.name.endswith(".jsonl"):
                                parsed_list = parse_jsonl_dataset(file_bytes)
                                for parsed in parsed_list:
                                    scores = calculate_overall_score(parsed, st.session_state.jd_data)
                                    parsed["evaluation"] = scores
                                    st.session_state.candidates_data.append(parsed)
                                    
                                    chunks = chunk_segmented_document(parsed["sections"], parsed["candidate_name"])
                                    chunk_texts = [c["text"] for c in chunks]
                                    embeddings = get_embeddings(chunk_texts)
                                    st.session_state.global_store.add_documents(chunks, embeddings)
                            else:
                                parsed = parse_resume(file_bytes, res_file.name)
                                scores = calculate_overall_score(parsed, st.session_state.jd_data)
                                parsed["evaluation"] = scores
                                st.session_state.candidates_data.append(parsed)
                                
                                chunks = chunk_segmented_document(parsed["sections"], parsed["candidate_name"])
                                chunk_texts = [c["text"] for c in chunks]
                                embeddings = get_embeddings(chunk_texts)
                                st.session_state.global_store.add_documents(chunks, embeddings)
                                
                        except Exception as e:
                            st.error(f"Failed to process {res_file.name}: {str(e)}")
                            
                        progress_bar.progress((idx + 1) / len(uploaded_resumes))
                        
                    status_text.text("Custom batch processing complete!")
                    st.success("Successfully processed candidates!")
                    st.rerun()
                    
        with col_up2:
            if os.path.exists("resumes_dataset.jsonl"):
                st.subheader("Load Kaggle Dataset")
                st.markdown("Detected `resumes_dataset.jsonl` in the workspace directory.")
                sample_size = st.number_input("Number of resumes to load for screening:", min_value=1, max_value=1000, value=20)
                
                if st.button("Load & Screen from Kaggle", type="primary"):
                    st.session_state.candidates_data = []
                    st.session_state.global_store = LocalFAISSStore()
                    
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    try:
                        with open("resumes_dataset.jsonl", "rb") as f:
                            file_bytes = f.read()
                        
                        from parser.resume_parser import parse_jsonl_dataset
                        parsed_list = parse_jsonl_dataset(file_bytes)
                        parsed_list = parsed_list[:sample_size]
                        
                        for idx, parsed in enumerate(parsed_list):
                            status_text.text(f"Evaluating candidate {idx+1}/{len(parsed_list)}: {parsed['candidate_name']}...")
                            
                            scores = calculate_overall_score(parsed, st.session_state.jd_data)
                            parsed["evaluation"] = scores
                            st.session_state.candidates_data.append(parsed)
                            
                            chunks = chunk_segmented_document(parsed["sections"], parsed["candidate_name"])
                            chunk_texts = [c["text"] for c in chunks]
                            embeddings = get_embeddings(chunk_texts)
                            st.session_state.global_store.add_documents(chunks, embeddings)
                            
                            progress_bar.progress((idx + 1) / len(parsed_list))
                            
                        status_text.text(f"Successfully loaded and screened {len(st.session_state.candidates_data)} resumes!")
                        st.success("Screening complete!")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Error loading Kaggle dataset: {str(e)}")

                
        # Display Shortlist Table
        if st.session_state.candidates_data:
            st.markdown("---")
            st.subheader("Ranked Candidates Shortlist")
            
            # Format candidate data list for pandas dataframe
            shortlist_rows = []
            for c in st.session_state.candidates_data:
                shortlist_rows.append({
                    "Name": c["candidate_name"],
                    "Email": c["email"],
                    "Overall Match (%)": c["evaluation"]["overall_score"],
                    "Skills Match (%)": c["evaluation"]["breakdown"]["skills_score"],
                    "Experience (Yrs)": c["inferred_metrics"]["experience_years"],
                    "Education Degree": c["inferred_metrics"]["education_level"],
                    "ATS Formatting Score (%)": c["evaluation"]["breakdown"]["ats_score"]
                })
                
            df_candidates = pd.DataFrame(shortlist_rows)
            # Sort by overall score ascending/descending
            df_candidates = df_candidates.sort_values(by="Overall Match (%)", ascending=False).reset_index(drop=True)
            df_candidates.index += 1 # Rank starting from 1
            df_candidates.index.name = "Rank"
            
            st.dataframe(df_candidates, use_container_width=True)
            
            # Export CSV reports
            csv_data = df_candidates.to_csv(index=True)
            st.download_button(
                label="📥 Download Shortlist CSV Report",
                data=csv_data,
                file_name=f"shortlist_{st.session_state.jd_title.lower().replace(' ', '_')}.csv",
                mime="text/csv"
            )
        else:
            st.info("No candidates evaluated yet. Upload resumes and run the evaluator above.")

    # ---- SUB-TAB: SIDE-BY-SIDE COMPARISON ----
    with tab_compare:
        st.subheader("Select Candidates to Compare")
        
        if len(st.session_state.candidates_data) < 2:
            st.info("Please upload and evaluate at least 2 candidate resumes to enable side-by-side comparison.")
        else:
            candidate_names = [c["candidate_name"] for c in st.session_state.candidates_data]
            
            col_sel1, col_sel2 = st.columns(2)
            with col_sel1:
                cand1_name = st.selectbox("Select Candidate 1", candidate_names, index=0)
            with col_sel2:
                cand2_name = st.selectbox("Select Candidate 2", candidate_names, index=min(1, len(candidate_names)-1))
                
            if cand1_name == cand2_name:
                st.warning("Please choose two different candidates for comparison.")
            else:
                c1 = next(c for c in st.session_state.candidates_data if c["candidate_name"] == cand1_name)
                c2 = next(c for c in st.session_state.candidates_data if c["candidate_name"] == cand2_name)
                
                # Render side-by-side comparison cards
                col_c1, col_c2 = st.columns(2)
                
                with col_c1:
                    st.markdown(f"<div class='glass-card'><h3 style='color:#6366f1;'>{c1['candidate_name']}</h3>"
                                f"<p style='color:#9ca3af;'>{c1['email']}</p>"
                                f"<p style='font-size:2rem; font-weight:bold;'>Overall: {c1['evaluation']['overall_score']}%</p>"
                                f"</div>", unsafe_allow_html=True)
                    
                    st.write("📈 **Score Breakdown:**")
                    st.json(c1['evaluation']['breakdown'])
                    
                    st.write("✅ **Matched Skills:**")
                    c1_matched = "".join([f"<span class='badge badge-success'>{s['jd_skill']}</span>" for s in c1['evaluation']['skills_details']['matched']])
                    st.markdown(c1_matched if c1_matched else "*None matched*", unsafe_allow_html=True)
                    
                    st.write("❌ **Missing Skills:**")
                    c1_missing = "".join([f"<span class='badge badge-danger'>{s}</span>" for s in c1['evaluation']['skills_details']['missing']])
                    st.markdown(c1_missing if c1_missing else "*None missing*", unsafe_allow_html=True)
                    
                with col_c2:
                    st.markdown(f"<div class='glass-card'><h3 style='color:#a855f7;'>{c2['candidate_name']}</h3>"
                                f"<p style='color:#9ca3af;'>{c2['email']}</p>"
                                f"<p style='font-size:2rem; font-weight:bold;'>Overall: {c2['evaluation']['overall_score']}%</p>"
                                f"</div>", unsafe_allow_html=True)
                    
                    st.write("📈 **Score Breakdown:**")
                    st.json(c2['evaluation']['breakdown'])
                    
                    st.write("✅ **Matched Skills:**")
                    c2_matched = "".join([f"<span class='badge badge-success'>{s['jd_skill']}</span>" for s in c2['evaluation']['skills_details']['matched']])
                    st.markdown(c2_matched if c2_matched else "*None matched*", unsafe_allow_html=True)
                    
                    st.write("❌ **Missing Skills:**")
                    c2_missing = "".join([f"<span class='badge badge-danger'>{s}</span>" for s in c2['evaluation']['skills_details']['missing']])
                    st.markdown(c2_missing if c2_missing else "*None missing*", unsafe_allow_html=True)

# ----------------------------------------------------
# 2. CANDIDATE ASSESSMENT & Q&A VIEW
# ----------------------------------------------------
else:
    tab_assessment, tab_chat = st.tabs(["📈 Profile Assessment", "💬 RAG Career Chatbot"])
    
    with tab_assessment:
        st.subheader("Upload Single Candidate Resume")
        uploaded_file = st.file_uploader("Upload your resume (PDF/DOCX)", type=["pdf", "docx"], key="cand_uploader")
        
        if uploaded_file:
            # Load candidate details
            file_bytes = uploaded_file.read()
            parsed = parse_resume(file_bytes, uploaded_file.name)
            
            # Recalculate match relative to currently active Job Description
            scores = calculate_overall_score(parsed, st.session_state.jd_data)
            
            # Store in session state for chat and references
            st.session_state.current_candidate = parsed
            st.session_state.current_scores = scores
            
            # Rebuild a single index specifically for this candidate's details
            cand_chunks = chunk_segmented_document(parsed["sections"], parsed["candidate_name"])
            embeddings = get_embeddings([c["text"] for c in cand_chunks])
            
            cand_store = LocalFAISSStore()
            cand_store.add_documents(cand_chunks, embeddings)
            st.session_state.cand_store = cand_store
            
            # Show Metrics Dashboard
            st.markdown("---")
            st.subheader(f"Evaluation Summary for {parsed['candidate_name']} ({st.session_state.jd_title})")
            
            # Glass card layout for metrics
            col_m1, col_m2, col_m3, col_m4 = st.columns(4)
            with col_m1:
                st.markdown(f"""
                <div class='glass-card'>
                    <div class='metric-title'>Overall Match</div>
                    <div class='metric-value'>{scores['overall_score']}%</div>
                </div>
                """, unsafe_allow_html=True)
            with col_m2:
                st.markdown(f"""
                <div class='glass-card'>
                    <div class='metric-title'>Skills Match</div>
                    <div class='metric-value'>{scores['breakdown']['skills_score']}%</div>
                </div>
                """, unsafe_allow_html=True)
            with col_m3:
                st.markdown(f"""
                <div class='glass-card'>
                    <div class='metric-title'>Experience Match</div>
                    <div class='metric-value'>{scores['breakdown']['experience_score']}%</div>
                </div>
                """, unsafe_allow_html=True)
            with col_m4:
                st.markdown(f"""
                <div class='glass-card'>
                    <div class='metric-title'>ATS Score</div>
                    <div class='metric-value'>{scores['breakdown']['ats_score']}%</div>
                </div>
                """, unsafe_allow_html=True)
                
            # Details and gaps
            st.markdown("### Skill Gaps & Strengths")
            col_g1, col_g2 = st.columns(2)
            with col_g1:
                st.markdown("**Matched / Present Technical Skills:**")
                matched_pills = "".join([f"<span class='badge badge-success'>{s['jd_skill']} (Sim: {s['similarity']})</span>" for s in scores["skills_details"]["matched"]])
                if matched_pills:
                    st.markdown(matched_pills, unsafe_allow_html=True)
                else:
                    st.write("*No skills matched. Review requirements or resume text.*")
                    
            with col_g2:
                st.markdown("**Missing Required / Preferred Skills:**")
                missing_pills = "".join([f"<span class='badge badge-danger'>{s}</span>" for s in scores["skills_details"]["missing"]])
                if missing_pills:
                    st.markdown(missing_pills, unsafe_allow_html=True)
                else:
                    st.write("*No missing skills! Excellent profile alignment.*")
                    
            # ATS warnings
            if scores.get("ats_issues"):
                st.markdown("### ATS Optimization Recommendations")
                for issue in scores["ats_issues"]:
                    st.markdown(f"⚠️ {issue}")
                    
            # Explainable AI report block
            st.markdown("---")
            st.subheader("Generate Explainable AI Assessment Report")
            if st.button("Generate Detailed Feedback Report", type="primary"):
                with st.spinner("🧠 Analyzing profile with Gemini 2.5 Flash..."):
                    # Use parsed resume text and JD raw requirements
                    explanation = generate_score_explanation(
                        resume_text=parsed["raw_text"],
                        jd_text=st.session_state.jd_raw,
                        scores_breakdown=scores,
                        api_key=gemini_api_key
                    )
                    st.markdown(explanation)
        else:
            st.info("Please upload a resume file in the dashboard to review alignment.")

    # ---- SUB-TAB: CHAT INTERFACE ----
    with tab_chat:
        st.subheader("Interactive Career Guide Chatbot")
        
        # Check if candidate data loaded
        if "current_candidate" not in st.session_state or "cand_store" not in st.session_state:
            st.info("Please upload your resume in the 'Profile Assessment' tab to enable career queries.")
        else:
            st.write(f"Ask career or screening questions regarding: **{st.session_state.current_candidate['candidate_name']}** vs **{st.session_state.jd_title}**.")
            
            # Preloaded questions suggestions
            st.markdown("**Suggested Questions:**")
            sug_col1, sug_col2 = st.columns(2)
            with sug_col1:
                q1 = st.button("❓ What projects can I build to close my skill gap?")
                q2 = st.button("❓ Why is my experience score low?")
            with sug_col2:
                q3 = st.button("❓ What are the strengths of my resume?")
                q4 = st.button("❓ Which certifications are recommended for this role?")
                
            # Set clicked suggestion
            clicked_query = None
            if q1: clicked_query = "What projects can I build to close my skill gap?"
            if q2: clicked_query = "Why is my experience score low?"
            if q3: clicked_query = "What are the strengths of my resume?"
            if q4: clicked_query = "Which certifications are recommended for this role?"
            
            # Chat messages rendering
            st.markdown("---")
            for chat in st.session_state.chat_history:
                bubble_class = "user-bubble" if chat["role"] == "user" else "bot-bubble"
                st.markdown(f"<div class='chat-bubble {bubble_class}'><strong>{chat['role'].capitalize()}:</strong> {chat['content']}</div>", unsafe_allow_html=True)
                
            # User input box
            user_query = st.chat_input("Enter your career query here...")
            
            # Trigger chatbot response
            active_query = clicked_query or user_query
            if active_query:
                # Add user query to list
                st.session_state.chat_history.append({"role": "user", "content": active_query})
                # Re-render user bubble immediately
                st.markdown(f"<div class='chat-bubble user-bubble'><strong>User:</strong> {active_query}</div>", unsafe_allow_html=True)
                
                with st.spinner("💭 Thinking..."):
                    # Call chatbot
                    bot_resp = chat_with_agent(
                        query=active_query,
                        vector_store=st.session_state.cand_store,
                        parsed_jd=st.session_state.jd_data,
                        chat_history=st.session_state.chat_history,
                        api_key=gemini_api_key
                    )
                    
                st.session_state.chat_history.append({"role": "assistant", "content": bot_resp})
                # Re-render assistant bubble
                st.markdown(f"<div class='chat-bubble bot-bubble'><strong>Assistant:</strong> {bot_resp}</div>", unsafe_allow_html=True)
                
            # Clear chat history button
            if st.button("🗑️ Clear Conversational History"):
                st.session_state.chat_history = []
                st.rerun()
