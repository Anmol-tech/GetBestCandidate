from sentence_transformers import SentenceTransformer
import numpy as np

class EmbeddingModel:
    def __init__(self, model_name='all-MiniLM-L6-v2'):
        """
        Initialize the embedding model.
        
        Args:
            model_name (str): Name of the sentence-transformers model to use
        """
        self.model = SentenceTransformer(model_name)
    
    def generate_embedding(self, text):
        """
        Generate embedding for the given text.
        
        Args:
            text (str): Input text
            
        Returns:
            numpy.ndarray: Embedding vector
        """
        return self.model.encode(text)
    
    @staticmethod
    def compute_similarity(embedding1, embedding2):
        """
        Compute cosine similarity between two embeddings.
        
        Args:
            embedding1 (numpy.ndarray): First embedding vector
            embedding2 (numpy.ndarray): Second embedding vector
            
        Returns:
            float: Cosine similarity score
        """
        # Normalize the embeddings
        embedding1_norm = embedding1 / np.linalg.norm(embedding1)
        embedding2_norm = embedding2 / np.linalg.norm(embedding2)
        
        # Compute cosine similarity
        return np.dot(embedding1_norm, embedding2_norm)
