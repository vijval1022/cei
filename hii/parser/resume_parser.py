import re
import fitz  # PyMuPDF
import docx
import json
from typing import Dict, Any, List
from parser.text_cleaner import clean_text, mask_pii

def extract_text_from_pdf(file_bytes: bytes) -> str:
    """
    Extracts raw text from a PDF file using PyMuPDF (fitz) with a pdfplumber fallback.
    """
    text = ""
    try:
        # Open PDF from byte stream
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        for page in doc:
            text += page.get_text() + "\n"
        doc.close()
    except Exception as e:
        # Fallback to pdfplumber if pdfplumber is installed
        try:
            import pdfplumber
            import io
            with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
                for page in pdf.pages:
                    extracted = page.extract_text()
                    if extracted:
                        text += extracted + "\n"
        except Exception as fallback_err:
            raise RuntimeError(f"PDF parsing failed on all engines. Error: {str(e)} | Fallback: {str(fallback_err)}")
            
    return text

def extract_text_from_docx(file_bytes: bytes) -> str:
    """
    Extracts raw text from a DOCX file using python-docx.
    """
    import io
    doc = docx.Document(io.BytesIO(file_bytes))
    full_text = []
    for para in doc.paragraphs:
        full_text.append(para.text)
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                full_text.append(cell.text)
    return "\n".join(full_text)

# Define section header keywords for segmentation
SECTION_KEYWORDS = {
    "skills": r'\b(?:skills|technical skills|technologies|expertise|core competencies|tools|languages)\b',
    "experience": r'\b(?:experience|work experience|professional experience|employment history|work history|professional background|career history)\b',
    "education": r'\b(?:education|academic background|qualifications|academic credentials|degrees)\b',
    "projects": r'\b(?:projects|academic projects|professional projects|key projects|personal projects)\b',
    "certifications": r'\b(?:certifications|licenses|certifications & training|courses|accreditations)\b',
    "contact": r'\b(?:contact|contact info|personal information|links|about me|summary|profile|objective)\b'
}

def segment_resume(text: str) -> Dict[str, str]:
    """
    Segments the resume into standard sections using regular expressions based on section headers.
    """
    lines = text.split('\n')
    sections = {k: [] for k in SECTION_KEYWORDS.keys()}
    sections["other"] = []
    
    current_section = "contact"  # Default start section typically contains contact/summary info
    
    for line in lines:
        cleaned_line = line.strip()
        if not cleaned_line:
            continue
        
        # Check if line is a section header (usually short, uppercase or matches keyword exactly)
        is_header = False
        if len(cleaned_line) < 40:
            for sec_name, pattern in SECTION_KEYWORDS.items():
                if re.search(pattern, cleaned_line.lower()):
                    current_section = sec_name
                    is_header = True
                    break
        
        if not is_header:
            sections[current_section].append(line)
            
    # Join list of lines to build final strings
    segmented = {}
    for sec, lines_list in sections.items():
        segmented[sec] = "\n".join(lines_list).strip()
        
    return segmented

def parse_resume(file_bytes: bytes, file_name: str) -> Dict[str, Any]:
    """
    High-level resume parser. Extracts raw text, cleans it, extracts contact info,
    and returns a structured representation of the resume.
    """
    file_type = file_name.split(".")[-1].lower()
    
    if file_type == "pdf":
        raw_text = extract_text_from_pdf(file_bytes)
    elif file_type in ["docx", "doc"]:
        raw_text = extract_text_from_docx(file_bytes)
    else:
        raise ValueError(f"Unsupported file format: {file_type}")
    
    cleaned = clean_text(raw_text)
    masked = mask_pii(cleaned)
    
    # Extract structural contact details before masking
    email_match = re.search(r'[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+', cleaned)
    phone_match = re.search(r'\b(?:\+?\d{1,3}[-.\s]?)?\(?\d{2,4}\)?[-.\s]?\d{2,4}[-.\s]?\d{3,9}\b', cleaned)
    
    email = email_match.group(0) if email_match else "N/A"
    phone = phone_match.group(0) if phone_match else "N/A"
    
    # Attempt to extract candidate name (usually the first non-empty line of the resume)
    lines = [l.strip() for l in cleaned.split('\n') if l.strip()]
    candidate_name = lines[0] if lines else "Candidate"
    # Basic sanitize check on candidate name (if it's too long, it's not a name)
    if len(candidate_name) > 50 or any(kw in candidate_name.lower() for kw in ["resume", "curriculum", "cv"]):
        candidate_name = "Candidate"
        
    # Segment resume sections based on masked text (for LLM security)
    segmented_data = segment_resume(masked)
    
    # Parse education level and experience years
    experience_years = estimate_experience_years(segmented_data.get("experience", ""))
    education_level = extract_education_level(segmented_data.get("education", ""))
    
    return {
        "file_name": file_name,
        "candidate_name": candidate_name,
        "email": email,
        "phone": phone,
        "raw_text": masked,  # Masked text is safe to send to local FAISS / API
        "sections": segmented_data,
        "inferred_metrics": {
            "experience_years": experience_years,
            "education_level": education_level
        }
    }

def estimate_experience_years(experience_text: str) -> float:
    """
    Estimates the number of years of experience based on year ranges found in experience text.
    E.g. "2018 - 2021" -> 3 years, "2020 - Present" -> (current year - 2020)
    """
    if not experience_text:
        return 0.0
        
    import datetime
    current_year = datetime.datetime.now().year
    
    # Look for patterns like "2018 - 2021", "2015 to 2019", "2021-Present", "2022 - current"
    date_ranges = re.findall(r'\b(20\d{2})\b\s*(?:-|to|until)\s*\b(20\d{2}|present|current|now)\b', experience_text.lower())
    
    total_years = 0.0
    for start, end in date_ranges:
        start_yr = int(start)
        if end in ["present", "current", "now"]:
            end_yr = current_year
        else:
            end_yr = int(end)
            
        diff = end_yr - start_yr
        if 0 < diff < 20: # Sanity check for reasonable range
            total_years += diff
            
    # Secondary check: If no date ranges were matched but text is not empty, check for keywords like "X years of experience"
    if total_years == 0.0:
        match = re.search(r'(\d+(?:\.\d+)?)\s*\+?\s*years?\s*(?:of)?\s*experience', experience_text.lower())
        if match:
            total_years = float(match.group(1))
            
    return max(total_years, 0.5) if total_years > 0 else 1.0 # Default fallback to 1 year if experiences listed but no years found

def extract_education_level(education_text: str) -> str:
    """
    Determines the highest degree level mentioned in the education text.
    """
    if not education_text:
        return "High School"
        
    text_lower = education_text.lower()
    
    if re.search(r'\b(phd|ph\.d|doctor of philosophy|doctorate)\b', text_lower):
        return "PhD"
    if re.search(r'\b(master|ms|m\.s|m\.tech|mba|m\.b\.a|m\.sc)\b', text_lower):
        return "Master"
    if re.search(r'\b(bachelor|bs|b\.s|b\.tech|b\.a|b\.sc|bba|degree)\b', text_lower):
        return "Bachelor"
    if re.search(r'\b(diploma|associate)\b', text_lower):
        return "Associate"
        
    return "Bachelor" # Default assumption

def parse_jsonl_dataset(file_bytes: bytes) -> List[Dict[str, Any]]:
    """
    Parses a JSONL tech resume dataset file. Each line is loaded as a json object
    and transformed into our standard resume parsing format.
    """
    parsed_resumes = []
    try:
        lines = file_bytes.decode("utf-8", errors="ignore").splitlines()
    except Exception as e:
        raise ValueError(f"Failed to read JSONL file content: {str(e)}")
        
    for idx, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            data = json.loads(line)
            candidate_name = data.get("Name", f"Candidate {idx+1}")
            email = data.get("Email", "N/A")
            phone = data.get("Phone", "N/A")
            skills = data.get("Skills", "")
            experience = data.get("Experience", "")
            education = data.get("Education", "")
            summary = data.get("Summary", "")
            
            raw_text = f"Name: {candidate_name}\nSummary: {summary}\nSkills: {skills}\nExperience: {experience}\nEducation: {education}"
            cleaned = clean_text(raw_text)
            masked = mask_pii(cleaned)
            
            # Sub-parsing characteristics
            experience_years = estimate_experience_years(experience)
            education_level = extract_education_level(education)
            
            parsed_resumes.append({
                "file_name": f"{candidate_name.lower().replace(' ', '_')}_resume.json",
                "candidate_name": candidate_name,
                "email": email,
                "phone": phone,
                "raw_text": masked,
                "sections": {
                    "skills": skills,
                    "experience": experience,
                    "education": education,
                    "projects": summary,
                    "contact": f"Email: {email}\nPhone: {phone}"
                },
                "inferred_metrics": {
                    "experience_years": experience_years,
                    "education_level": education_level
                }
            })
        except Exception:
            # Skip any corrupt or unparseable lines quietly
            continue
            
    return parsed_resumes

