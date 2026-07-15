import re
from typing import List, Dict, Any

def recursive_character_splitter(text: str, chunk_size: int = 400, overlap: int = 50) -> List[str]:
    """
    Splits text into chunks of maximum size, trying to break on newlines, sentences, or word boundaries.
    """
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = start + chunk_size
        if end >= text_len:
            chunks.append(text[start:].strip())
            break

        # Try splitting at newline first
        split_idx = text.rfind('\n', start, end)
        # If newline isn't in the second half of the chunk, try space
        if split_idx == -1 or split_idx < start + (chunk_size // 2):
            split_idx = text.rfind(' ', start, end)

        # Fallback to hard split
        if split_idx == -1 or split_idx < start + (chunk_size // 2):
            split_idx = end

        chunks.append(text[start:split_idx].strip())
        start = split_idx - overlap
        if start <= split_idx - chunk_size:  # Guard against infinite loop
            start = split_idx

    return [c for c in chunks if c]

def chunk_segmented_document(segmented_doc: Dict[str, str], file_name: str) -> List[Dict[str, Any]]:
    """
    Takes a segmented resume dictionary and splits sections into annotated vector chunks.
    Skills section is kept as a single chunk to avoid losing technical stack context.
    """
    chunks = []
    
    for section_name, text in segmented_doc.items():
        if not text:
            continue
            
        if section_name == "skills":
            # Keep skills intact
            chunks.append({
                "text": f"Candidate Technical Skills:\n{text}",
                "metadata": {
                    "source": file_name,
                    "section": "skills"
                }
            })
        else:
            # Chunk other sections recursively
            sub_chunks = recursive_character_splitter(text, chunk_size=400, overlap=50)
            for i, chunk in enumerate(sub_chunks):
                chunks.append({
                    "text": f"Candidate {section_name.capitalize()} (Part {i+1}):\n{chunk}",
                    "metadata": {
                        "source": file_name,
                        "section": section_name
                    }
                })
                
    return chunks
