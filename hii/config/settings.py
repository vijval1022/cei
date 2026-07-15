import os

# Model & Embeddings Configuration
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
GEMINI_MODEL_NAME = "gemini-2.5-flash"

# Scoring Weights
WEIGHT_SKILLS = 0.35
WEIGHT_EXPERIENCE = 0.30
WEIGHT_PROJECTS = 0.15
WEIGHT_EDUCATION = 0.10
WEIGHT_ATS = 0.10

# Standard Job Descriptions Templates
DEFAULT_JOB_DESCRIPTIONS = {
    "Software Engineer": {
        "title": "Software Engineer",
        "required_skills": ["Python", "Java", "Data Structures", "Algorithms", "Git", "SQL", "Software Design"],
        "preferred_skills": ["Docker", "AWS", "CI/CD", "Agile", "Clean Code", "Unit Testing"],
        "min_experience_years": 2,
        "education_requirements": ["Bachelor", "Master", "PhD"],
        "education_field": ["Computer Science", "Software Engineering", "Computer Engineering", "Information Technology"],
        "responsibilities": [
            "Design, develop, test, and maintain robust software applications.",
            "Write clean, readable, and highly maintainable code using standard practices.",
            "Collaborate with cross-functional teams to define, design, and ship new features.",
            "Identify and resolve bottlenecks and bugs in the application codebase."
        ],
        "keywords": ["Git", "OOP", "APIs", "Database", "Testing", "Design Patterns"]
    },
    "Data Scientist": {
        "title": "Data Scientist",
        "required_skills": ["Python", "SQL", "Machine Learning", "Statistics", "Pandas", "NumPy", "Scikit-Learn"],
        "preferred_skills": ["Deep Learning", "TensorFlow", "PyTorch", "Tableau", "Big Data", "Spark", "R"],
        "min_experience_years": 3,
        "education_requirements": ["Master", "PhD", "Bachelor"],
        "education_field": ["Data Science", "Statistics", "Mathematics", "Computer Science", "Physics"],
        "responsibilities": [
            "Analyze large, complex datasets to extract actionable insights.",
            "Build, train, validate, and deploy predictive machine learning models.",
            "Design statistical experiments and A/B tests to measure feature impact.",
            "Create dashboard reports and visualize findings for business stakeholders."
        ],
        "keywords": ["Predictive Modeling", "Regression", "Classification", "Clustering", "Data Analysis", "Visualization"]
    },
    "AI Engineer": {
        "title": "AI Engineer",
        "required_skills": ["Python", "PyTorch", "TensorFlow", "Deep Learning", "NLP", "Computer Vision", "Transformers"],
        "preferred_skills": ["LLMs", "LangChain", "RAG", "Vector Databases", "FAISS", "HuggingFace", "FastAPI"],
        "min_experience_years": 3,
        "education_requirements": ["Master", "PhD", "Bachelor"],
        "education_field": ["Artificial Intelligence", "Computer Science", "Data Science", "Computational Linguistics"],
        "responsibilities": [
            "Develop, fine-tune, and deploy generative AI and large language models.",
            "Design and optimize Retrieval-Augmented Generation (RAG) pipelines.",
            "Integrate AI agent capabilities into software applications and APIs.",
            "Research, evaluate, and implement state-of-the-art neural architectures."
        ],
        "keywords": ["Transformers", "Embeddings", "Generative AI", "Neural Networks", "Fine-tuning", "LLM"]
    },
    "Backend Developer": {
        "title": "Backend Developer",
        "required_skills": ["Python", "FastAPI", "Django", "PostgreSQL", "Redis", "REST APIs", "Git", "System Design"],
        "preferred_skills": ["Docker", "Kubernetes", "AWS", "gRPC", "Microservices", "CI/CD", "MongoDB"],
        "min_experience_years": 3,
        "education_requirements": ["Bachelor", "Master"],
        "education_field": ["Computer Science", "Information Technology", "Software Engineering"],
        "responsibilities": [
            "Build and scale secure server-side logic and database schemas.",
            "Design, document, and implement high-performance RESTful or GraphQL APIs.",
            "Optimize backend storage query execution and cache architectures.",
            "Implement security systems, encryption, and authorization protocols (OAuth)."
        ],
        "keywords": ["Database Migrations", "API Gateway", "Caching", "Concurrency", "Microservices", "Docker"]
    },
    "Frontend Developer": {
        "title": "Frontend Developer",
        "required_skills": ["JavaScript", "TypeScript", "React", "HTML5", "CSS3", "Git", "State Management"],
        "preferred_skills": ["Next.js", "Tailwind CSS", "Redux", "Webpack", "Responsive Design", "Jest"],
        "min_experience_years": 2,
        "education_requirements": ["Bachelor", "Master"],
        "education_field": ["Computer Science", "Web Development", "Software Engineering", "Design"],
        "responsibilities": [
            "Develop responsive, user-friendly, and interactive web interfaces.",
            "Optimize UI components for maximum speed, accessibility, and scalability.",
            "Integrate frontend client code with backend REST/GraphQL APIs.",
            "Maintain consistency in visual elements and branding across layouts."
        ],
        "keywords": ["SPA", "DOM", "CSS Grid", "Flexbox", "Component Architecture", "UI/UX"]
    }
}

# Prompt Templates
CHATBOT_SYSTEM_PROMPT = """You are an AI-powered Intelligent Hiring Assistant. 
Your goal is to help candidates improve their resumes, identify their skill gaps, recommend career roadmaps, and assist recruiters in analyzing candidate alignment.
You must answer queries using ONLY the retrieved resume details and Job Description (JD) provided in the context below. 
If the information is not present in the context, state that it is not found. Do not invent details.

Context:
---
RESUME DATA:
{resume_context}
---
JOB DESCRIPTION:
{jd_context}
---

Candidate query: {query}
"""

EXPLANATION_SYSTEM_PROMPT = """You are a strict, objective AI evaluation explainer.
Analyze the candidate's resume match results against the Job Description (JD) provided below.
Explain why the candidate received their match scores and suggest specific improvements.
Only mention skills, technologies, projects, and experiences that are supported by the provided text.

Context:
---
RESUME:
{resume_text}
---
JOB DESCRIPTION:
{jd_text}
---
MATCH METRICS:
Overall Score: {overall_score}%
Skill Match: {skills_score}%
Experience Match: {exp_score}%
Projects Match: {proj_score}%
Education Match: {edu_score}%
ATS Score: {ats_score}%
---

Format your response in Markdown with clear sections:
### Strengths
- [Detail 1 citing specific parts of the resume]
- [Detail 2 citing specific parts of the resume]

### Skill Gaps & Deficiencies
- [Highlight missing required/preferred skills that were in the JD but not the resume]

### Actionable Recommendations
1. [Specific resume improvement step]
2. [Targeted course/certification or project recommendation based on JD gaps]
"""
