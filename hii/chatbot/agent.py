import google.generativeai as genai
from config.settings import CHATBOT_SYSTEM_PROMPT, EXPLANATION_SYSTEM_PROMPT, GEMINI_MODEL_NAME
from rag.embedder import get_embeddings
from typing import List, Dict, Any

def get_gemini_client(api_key: str):
    """
    Initializes and returns the GenerativeModel client with the given API key.
    """
    genai.configure(api_key=api_key)
    return genai.GenerativeModel(GEMINI_MODEL_NAME)

def generate_score_explanation(
    resume_text: str,
    jd_text: str,
    scores_breakdown: Dict[str, Any],
    api_key: str
) -> str:
    """
    Invokes Gemini 2.5 Flash to generate a detailed, explainable breakdown of resume scores
    along with actionable career suggestions.
    """
    if not api_key or api_key.strip() == "":
        return "⚠️ Gemini API key is missing. Please enter your API key in the sidebar to generate AI score explanations."
        
    try:
        model = get_gemini_client(api_key)
        
        # Build prompt using configurations
        prompt = EXPLANATION_SYSTEM_PROMPT.format(
            resume_text=resume_text[:2500],  # Keep prompt small
            jd_text=jd_text[:1500],
            overall_score=scores_breakdown.get("overall_score", 0.0),
            skills_score=scores_breakdown.get("breakdown", {}).get("skills_score", 0.0),
            exp_score=scores_breakdown.get("breakdown", {}).get("experience_score", 0.0),
            proj_score=scores_breakdown.get("breakdown", {}).get("projects_score", 0.0),
            edu_score=scores_breakdown.get("breakdown", {}).get("education_score", 0.0),
            ats_score=scores_breakdown.get("breakdown", {}).get("ats_score", 0.0)
        )
        
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"❌ Failed to generate AI score explanation: {str(e)}"

def chat_with_agent(
    query: str,
    vector_store,
    parsed_jd: Dict[str, Any],
    chat_history: List[Dict[str, str]],
    api_key: str
) -> str:
    """
    Executes a semantic vector search on the local store to find matching candidate chunks,
    combines them with the target Job Description, and invokes Gemini 2.5 Flash for Q&A.
    """
    if not api_key or api_key.strip() == "":
        return "⚠️ Gemini API key is missing. Please provide your API key in the sidebar to chat with the assistant."
        
    try:
        model = get_gemini_client(api_key)
        
        # 1. Embed query
        query_embs = get_embeddings([query])
        if not query_embs:
            return "Could not compute embedding for your query."
            
        # 2. Retrieve top matching chunks from local FAISS
        retrieved_docs = vector_store.similarity_search(query_embs[0], k=3)
        
        # 3. Build context blocks
        resume_context_str = "\n\n".join([doc["text"] for doc in retrieved_docs])
        if not resume_context_str.strip():
            resume_context_str = "No specific match found in the candidate resume vectors."
            
        jd_context_str = f"Title: {parsed_jd.get('title', 'Position')}\nRequired Skills: {', '.join(parsed_jd.get('required_skills', []))}\nResponsibilities: {', '.join(parsed_jd.get('responsibilities', []))}"
        
        # 4. Format instructions
        system_instructions = CHATBOT_SYSTEM_PROMPT.format(
            resume_context=resume_context_str,
            jd_context=jd_context_str,
            query=query
        )
        
        # 5. Build conversational message payload
        contents = []
        for chat in chat_history[-6:]:  # Keep only the last 3 exchanges to conserve tokens
            role = "user" if chat["role"] == "user" else "model"
            contents.append({"role": role, "parts": [chat["content"]]})
            
        # Append target instructions as final message
        contents.append({"role": "user", "parts": [system_instructions]})
        
        response = model.generate_content(contents)
        return response.text
    except Exception as e:
        return f"❌ Chatbot error: {str(e)}"
