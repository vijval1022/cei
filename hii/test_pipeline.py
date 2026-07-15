import sys
import os

# Append current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from parser.resume_parser import segment_resume, parse_resume
from parser.jd_parser import parse_job_description
from rag.chunker import chunk_segmented_document
from rag.embedder import get_embeddings
from rag.vector_store import LocalFAISSStore
from evaluation.scoring import calculate_overall_score

# Mock Job Description Text
mock_jd_text = """
Software Engineer
We are looking for a Software Engineer with experience in Python and SQL.
Responsibilities:
- Design and develop backend web services.
- Write clean code and participate in reviews.
Required experience: 3+ years.
Required education: Bachelor's degree.
Skills: Python, SQL, Git, Docker, REST APIs.
Preferred: AWS, Kubernetes.
"""

# Mock Candidate Resume Text
mock_resume_text = """
Jane Doe
Email: jane.doe@example.com
Phone: (555) 019-2834

Skills
Python, SQL, Git, AWS, HTML, CSS, JavaScript

Experience
Software Engineer at TechCorp (2021 - Present)
- Designed and built backend REST APIs in Python.
- Maintained SQL database systems and wrote optimized queries.
- Utilized Git for version control and AWS for deployment.

Education
Bachelor of Science in Computer Science
University of Science (2017 - 2021)

Projects
E-commerce Platform
Built a custom online store using Python FastAPI and SQL.
"""

def run_test():
    print("=== Testing JD Parser ===")
    parsed_jd = parse_job_description(mock_jd_text)
    print("Parsed Title:", parsed_jd.get("title"))
    print("Required Skills:", parsed_jd.get("required_skills"))
    print("Preferred Skills:", parsed_jd.get("preferred_skills"))
    print("Min Experience (Years):", parsed_jd.get("min_experience_years"))
    
    print("\n=== Testing Resume Segmentation & Metrics ===")
    segmented = segment_resume(mock_resume_text)
    print("Segmented Sections:", list(segmented.keys()))
    
    # Render mock DOCX structure inside memory stream
    import docx
    import io
    doc = docx.Document()
    doc.add_paragraph(mock_resume_text)
    docx_buf = io.BytesIO()
    doc.save(docx_buf)
    docx_bytes = docx_buf.getvalue()
    
    parsed_resume = parse_resume(docx_bytes, "test_resume.docx")
    print("Parsed Candidate Name:", parsed_resume["candidate_name"])
    print("Estimated Experience (Years):", parsed_resume["inferred_metrics"]["experience_years"])
    print("Education Level:", parsed_resume["inferred_metrics"]["education_level"])
    
    print("\n=== Testing Scoring Engine ===")
    scores = calculate_overall_score(parsed_resume, parsed_jd)
    print("Scores Breakdown:", scores["breakdown"])
    print("Overall Match Score:", scores["overall_score"])
    print("Missing Skills:", scores["skills_details"]["missing"])
    print("Matched Skills:", [m["jd_skill"] for m in scores["skills_details"]["matched"]])
    
    print("\n=== Testing FAISS Store & Retrieval ===")
    chunks = chunk_segmented_document(parsed_resume["sections"], parsed_resume["candidate_name"])
    print(f"Generated {len(chunks)} chunks.")
    
    print("Generating embeddings locally...")
    embeddings = get_embeddings([c["text"] for c in chunks])
    print(f"Generated {len(embeddings)} vectors of dimension {len(embeddings[0])}.")
    
    store = LocalFAISSStore()
    store.add_documents(chunks, embeddings)
    print(f"Indexed document count: {store.index.ntotal}")
    
    query = "Python database experience"
    query_emb = get_embeddings([query])[0]
    hits = store.similarity_search(query_emb, k=2)
    print(f"\nQuery: '{query}'")
    for hit in hits:
        print(f"- [Score: {hit['score']:.3f}] Section: {hit['metadata']['section']}")
        print(f"  Snippet: {hit['text'].replace(chr(10), ' ')[:100]}...")
        
    print("\nPipeline verification successfully completed!")

if __name__ == "__main__":
    run_test()
