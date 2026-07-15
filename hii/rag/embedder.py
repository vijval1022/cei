import streamlit as st
from sentence_transformers import SentenceTransformer
from config.settings import EMBEDDING_MODEL_NAME

@st.cache_resource
def get_embedding_model():
    """
    Loads the sentence-transformer model from disk or downloads it.
    Decorated with @st.cache_resource to persist the weights in memory across Streamlit refreshes.
    """
    try:
        model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        return model
    except Exception as e:
        raise RuntimeError(f"Error loading local embedding model {EMBEDDING_MODEL_NAME}: {str(e)}")

def get_embeddings(texts: list[str]) -> list[list[float]]:
    """
    Generates dense embeddings for a list of texts using the cached model.
    """
    if not texts:
        return []
    model = get_embedding_model()
    # model.encode returns a numpy array, convert it to a list of lists of floats
    embeddings = model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
    return embeddings.tolist()
