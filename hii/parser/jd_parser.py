import re
from typing import Dict, Any, List
from parser.text_cleaner import clean_text

def parse_job_description(jd_text: str) -> Dict[str, Any]:
    """
    Parses a raw job description string and extracts key elements:
    Required skills, preferred skills, responsibilities, and experience guidelines.
    """
    cleaned = clean_text(jd_text)
    
    # Extract structural items using heuristics
    # 1. Job Title (typically the first line)
    lines = [l.strip() for l in cleaned.split('\n') if l.strip()]
    title = lines[0] if lines else "Custom Job Position"
    if len(title) > 60 or "description" in title.lower():
        title = "Custom Job Position"
        
    # 2. Required Experience (looking for "X+ years", "min X years", etc.)
    exp_match = re.search(r'\b(\d+)\s*\+?\s*years?\b.*experience', cleaned.lower())
    min_exp = int(exp_match.group(1)) if exp_match else 2 # default fallback to 2 years
    
    # 3. Extract technical terms/keywords (simple skill finder using regex of standard skills)
    # We will build a basic vocabulary of tech terms to search for
    common_skills = [
        "python", "java", "c\\+\\+", "javascript", "typescript", "html", "css", "sql", "nosql",
        "react", "angular", "vue", "node", "django", "flask", "fastapi", "spring", "docker",
        "kubernetes", "aws", "azure", "gcp", "pytorch", "tensorflow", "scikit-learn", "pandas",
        "numpy", "tableau", "powerbi", "git", "ci/cd", "agile", "scrum", "spark", "hadoop",
        "deep learning", "machine learning", "nlp", "computer vision", "llms", "langchain", "rag",
        "vector databases", "faiss", "redis", "postgres", "mongodb", "mysql", "oracle", "graphql"
    ]
    
    skills_found = []
    for skill in common_skills:
        pattern = r'\b' + skill + r'\b'
        if re.search(pattern, cleaned.lower()):
            # Capitalize standard words for display
            display_skill = skill.replace("c\\+\\+", "C++").title()
            if display_skill == "Nlp": display_skill = "NLP"
            if display_skill == "Aws": display_skill = "AWS"
            if display_skill == "Gcp": display_skill = "GCP"
            if display_skill == "Sql": display_skill = "SQL"
            if display_skill == "Nosql": display_skill = "NoSQL"
            if display_skill == "Llms": display_skill = "LLMs"
            if display_skill == "Rag": display_skill = "RAG"
            if display_skill == "Faiss": display_skill = "FAISS"
            if display_skill == "Ci/Cd": display_skill = "CI/CD"
            skills_found.append(display_skill)
            
    # Split skills into required and preferred based on keywords
    # Any skill near "preferred", "plus", "nice to have", "desired" goes to preferred
    required_skills = []
    preferred_skills = []
    
    preferred_sections = re.findall(r'(?:preferred|plus|nice to have|desired|bonus).*?\n(.*?)(?:\n\n|\Z)', cleaned.lower(), re.DOTALL)
    preferred_text = "\n".join(preferred_sections) if preferred_sections else ""
    
    for skill in skills_found:
        if skill.lower() in preferred_text:
            preferred_skills.append(skill)
        else:
            required_skills.append(skill)
            
    # If no preferred skills separated, balance them
    if not preferred_skills and len(required_skills) > 4:
        preferred_skills = required_skills[-2:]
        required_skills = required_skills[:-2]
        
    # Extract responsibilities using list structure
    responsibilities = []
    responsibility_section = False
    for line in lines:
        line_lower = line.lower()
        if any(keyword in line_lower for keyword in ["responsibilities", "what you will do", "duties", "key tasks"]):
            responsibility_section = True
            continue
        if responsibility_section:
            # If we hit another main header, exit responsibilities
            if len(line) < 30 and any(kw in line_lower for kw in ["requirement", "qualification", "benefit", "about us", "skills"]):
                responsibility_section = False
            elif line.strip().startswith(("-", "*", "•", "1.", "2.", "3.")):
                responsibilities.append(re.sub(r'^[-*•\d\.\s]+', '', line).strip())
                
    # Fallback responsibilities if none parsed
    if not responsibilities:
        responsibilities = [
            "Develop features and integrate systems as required.",
            "Write clean code and participate in peer code reviews.",
            "Collaborate with product managers and other engineers."
        ]
        
    # Standard education level parser from JD
    education_level = "Bachelor"
    if re.search(r'\b(phd|ph\.d|doctorate)\b', cleaned.lower()):
        education_level = "PhD"
    elif re.search(r'\b(master|ms|m\.s|m\.tech|mba)\b', cleaned.lower()):
        education_level = "Master"
        
    return {
        "title": title,
        "required_skills": required_skills if required_skills else ["General Technical Ability"],
        "preferred_skills": preferred_skills if preferred_skills else ["Communication Skills"],
        "min_experience_years": min_exp,
        "education_requirements": [education_level, "Master", "PhD"] if education_level == "Bachelor" else ([education_level, "PhD"] if education_level == "Master" else ["PhD"]),
        "responsibilities": responsibilities[:5],  # limit to top 5
        "raw_text": cleaned
    }
