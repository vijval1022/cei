import numpy as np
from typing import Dict, Any, List
from rag.embedder import get_embeddings
from config.settings import WEIGHT_SKILLS, WEIGHT_EXPERIENCE, WEIGHT_PROJECTS, WEIGHT_EDUCATION, WEIGHT_ATS

def calculate_cosine_similarity(v1: np.ndarray, v2: np.ndarray) -> float:
    """
    Computes cosine similarity between two numpy vectors.
    """
    dot = np.dot(v1, v2)
    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)
    if n1 == 0.0 or n2 == 0.0:
        return 0.0
    return float(dot / (n1 * n2))

def evaluate_skills(candidate_skills_text: str, jd_required_skills: List[str], jd_preferred_skills: List[str]) -> Dict[str, Any]:
    """
    Compares candidate skills with required and preferred skills using local embeddings.
    Allows for semantic synonym matching (e.g. "Artificial Intelligence" ~ "Machine Learning").
    """
    # Clean and split the candidate's skills block by commas/newlines
    raw_phrases = re_split_skills(candidate_skills_text)
    cand_phrases = [p.strip() for p in raw_phrases if p.strip()]
    
    all_jd_skills = jd_required_skills + jd_preferred_skills
    if not all_jd_skills:
        return {"score": 100.0, "matched_skills": [], "missing_skills": []}
        
    if not cand_phrases:
        return {"score": 0.0, "matched_skills": [], "missing_skills": all_jd_skills}
        
    # Get embeddings for candidate and JD skills
    cand_embeddings = get_embeddings(cand_phrases)
    jd_embeddings = get_embeddings(all_jd_skills)
    
    matched_skills = []
    missing_skills = []
    score_sum = 0.0
    
    for i, jd_skill in enumerate(all_jd_skills):
        jd_emb = np.array(jd_embeddings[i])
        max_sim = 0.0
        best_match = ""
        
        for j, cand_phrase in enumerate(cand_phrases):
            cand_emb = np.array(cand_embeddings[j])
            sim = calculate_cosine_similarity(jd_emb, cand_emb)
            if sim > max_sim:
                max_sim = sim
                best_match = cand_phrase
                
        # Semantic thresholds
        if max_sim >= 0.82:
            matched_skills.append({
                "jd_skill": jd_skill,
                "candidate_skill": best_match,
                "type": "exact",
                "similarity": round(max_sim, 2)
            })
            score_sum += 1.0
        elif max_sim >= 0.70:
            matched_skills.append({
                "jd_skill": jd_skill,
                "candidate_skill": best_match,
                "type": "semantic",
                "similarity": round(max_sim, 2)
            })
            score_sum += 0.75
        else:
            missing_skills.append(jd_skill)
            
    skills_score = (score_sum / len(all_jd_skills)) * 100 if all_jd_skills else 100.0
    return {
        "score": round(skills_score, 1),
        "matched_skills": matched_skills,
        "missing_skills": missing_skills
    }

def re_split_skills(skills_text: str) -> List[str]:
    """
    Splits skill texts on common separators like commas, bullets, and newlines.
    """
    # Replace newlines, bullets and pipelines with commas
    text = skills_text.replace('\n', ',').replace('|', ',').replace('•', ',').replace('·', ',')
    return [p.strip() for p in text.split(',') if p.strip()]

def evaluate_experience(candidate_years: float, jd_min_years: int) -> Dict[str, Any]:
    """
    Ramps experience score up to 100% depending on required threshold.
    """
    if jd_min_years <= 0:
        return {"score": 100.0, "years": candidate_years, "required": jd_min_years}
        
    score = (candidate_years / jd_min_years) * 100
    score = min(score, 100.0)
    return {
        "score": round(score, 1),
        "years": candidate_years,
        "required": jd_min_years
    }

def evaluate_education(candidate_level: str, jd_requirements: List[str]) -> Dict[str, Any]:
    """
    Evaluates education matching based on an academic degree hierarchy.
    """
    degree_hierarchy = {
        "High School": 1,
        "Associate": 2,
        "Bachelor": 3,
        "Master": 4,
        "PhD": 5
    }
    
    cand_rank = degree_hierarchy.get(candidate_level, 3)
    
    # Identify the lowest rank among target requirements
    jd_ranks = [degree_hierarchy.get(deg, 3) for deg in jd_requirements if deg in degree_hierarchy]
    min_required_rank = min(jd_ranks) if jd_ranks else 3
    
    if cand_rank >= min_required_rank:
        score = 100.0
    elif cand_rank == min_required_rank - 1:
        score = 75.0
    else:
        score = 50.0
        
    required_name = [d for d, r in degree_hierarchy.items() if r == min_required_rank]
    
    return {
        "score": score,
        "candidate_level": candidate_level,
        "required_level": required_name[0] if required_name else "Bachelor"
    }

def evaluate_projects(projects_text: str, jd_responsibilities: List[str]) -> Dict[str, Any]:
    """
    Measures overlap of projects text vector with individual JD responsibility statements.
    """
    if not projects_text or not jd_responsibilities:
        return {"score": 50.0, "average_similarity": 0.0}
        
    # Get embeddings
    proj_embeddings = get_embeddings([projects_text])
    if not proj_embeddings:
        return {"score": 30.0, "average_similarity": 0.0}
        
    proj_vector = np.array(proj_embeddings[0])
    resp_embeddings = get_embeddings(jd_responsibilities)
    
    similarities = []
    for resp_emb in resp_embeddings:
        sim = calculate_cosine_similarity(proj_vector, np.array(resp_emb))
        similarities.append(sim)
        
    avg_sim = float(np.mean(similarities)) if similarities else 0.0
    
    # Scale: standard similarity values for sentence transformers sit around 0.3 - 0.7.
    # Map range [0.25, 0.75] to [40, 100]
    score = 40.0 + (avg_sim - 0.25) * (60.0 / 0.5)
    score = max(min(score, 100.0), 30.0)
    
    return {
        "score": round(score, 1),
        "average_similarity": round(avg_sim, 3)
    }

def evaluate_ats(resume_sections: Dict[str, str], raw_text: str) -> Dict[str, Any]:
    """
    Verifies typical ATS layout rules, structure completeness, and warning markers.
    """
    score = 100.0
    issues = []
    
    # Sections check
    required = ["skills", "experience", "education"]
    for sec in required:
        if not resume_sections.get(sec) or len(resume_sections[sec].strip()) < 10:
            score -= 15
            issues.append(f"Missing or extremely short section: '{sec.capitalize()}'")
            
    # Word count thresholds
    words = raw_text.split()
    word_count = len(words)
    if word_count < 150:
        score -= 20
        issues.append("Resume length is extremely short (<150 words). Add details to avoid filtering.")
    elif word_count > 1500:
        score -= 10
        issues.append("Resume is very long (>1500 words). Consider simplifying to fit 1-2 pages.")
        
    # Parse encoding character check
    if "" in raw_text or len(re.findall(r'[^\x00-\x7F\s]', raw_text)) / max(len(raw_text), 1) > 0.05:
        score -= 5
        issues.append("Found significant non-ASCII or invalid character segments, indicating possible parsing layout issues.")
        
    return {
        "score": round(max(score, 10.0), 1),
        "issues": issues
    }

def calculate_overall_score(parsed_resume: Dict[str, Any], parsed_jd: Dict[str, Any]) -> Dict[str, Any]:
    """
    Main calculator: aggregates component scores using configured weights.
    """
    sections = parsed_resume.get("sections", {})
    
    skills_text = sections.get("skills", "")
    projects_text = sections.get("projects", "")
    
    # Component matches
    skills_res = evaluate_skills(skills_text, parsed_jd.get("required_skills", []), parsed_jd.get("preferred_skills", []))
    exp_res = evaluate_experience(parsed_resume["inferred_metrics"]["experience_years"], parsed_jd.get("min_experience_years", 2))
    edu_res = evaluate_education(parsed_resume["inferred_metrics"]["education_level"], parsed_jd.get("education_requirements", ["Bachelor"]))
    proj_res = evaluate_projects(projects_text, parsed_jd.get("responsibilities", []))
    ats_res = evaluate_ats(sections, parsed_resume.get("raw_text", ""))
    
    # Weighted aggregation
    overall = (
        (skills_res["score"] * WEIGHT_SKILLS) +
        (exp_res["score"] * WEIGHT_EXPERIENCE) +
        (proj_res["score"] * WEIGHT_PROJECTS) +
        (edu_res["score"] * WEIGHT_EDUCATION) +
        (ats_res["score"] * WEIGHT_ATS)
    )
    
    return {
        "overall_score": round(overall, 1),
        "breakdown": {
            "skills_score": skills_res["score"],
            "experience_score": exp_res["score"],
            "projects_score": proj_res["score"],
            "education_score": edu_res["score"],
            "ats_score": ats_res["score"]
        },
        "skills_details": {
            "matched": skills_res["matched_skills"],
            "missing": skills_res["missing_skills"]
        },
        "ats_issues": ats_res["issues"]
    }
