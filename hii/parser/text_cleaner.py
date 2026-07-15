import re

def clean_text(text: str) -> str:
    """
    Cleans raw text extracted from documents.
    Removes duplicate whitespace, standardizes spacing, and strips control characters.
    """
    if not text:
        return ""
    
    # Replace carriage returns and tabs with spaces
    text = text.replace("\r", " ").replace("\t", " ")
    
    # Replace multiple newlines with a single newline
    text = re.sub(r'\n+', '\n', text)
    
    # Replace multiple spaces with a single space
    text = re.sub(r' +', ' ', text)
    
    # Normalize unicode quotes and dashes
    text = text.replace('\u201c', '"').replace('\u201d', '"')
    text = text.replace('\u2018', "'").replace('\u2019', "'")
    text = text.replace('\u2013', '-').replace('\u2014', '-')
    
    return text.strip()

def mask_pii(text: str) -> str:
    """
    Masks typical email addresses and phone numbers to respect privacy and optimize tokens.
    """
    if not text:
        return ""
    
    # Email regex pattern
    email_pattern = r'[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+'
    
    # Phone number regex pattern (supports common formats, extension suffixes, etc.)
    phone_pattern = r'\b(?:\+?\d{1,3}[-.\s]?)?\(?\d{2,4}\)?[-.\s]?\d{2,4}[-.\s]?\d{3,9}\b'
    
    # Mask values
    text = re.sub(email_pattern, "[EMAIL_REDACTED]", text)
    text = re.sub(phone_pattern, "[PHONE_REDACTED]", text)
    
    return text
