"""Text similarity module for MoodFlix AI.

This module implements TF-IDF Vectorization and Cosine Similarity to compare
user queries or target movies against the movie dataset's metadata soup.
"""

import logging
from typing import List, Union
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)


class MovieSimilarityCalculator:
    """Calculates text similarity between movie soups and queries or other movies."""

    def __init__(self, stop_words: str = "english") -> None:
        """Initializes the similarity calculator with a TfidfVectorizer."""
        self.vectorizer = TfidfVectorizer(
            stop_words=stop_words,
            ngram_range=(1, 2),
            min_df=1,
            max_df=0.8
        )
        self.tfidf_matrix = None
        self._fitted = False

    def fit(self, df: pd.DataFrame, text_column: str = "soup") -> None:
        """Fits the TF-IDF Vectorizer on the dataset's soup text column.

        Args:
            df: The preprocessed DataFrame.
            text_column: Column name containing the text soup.
        """
        logger.info(f"Fitting TF-IDF Vectorizer on column '{text_column}'...")
        if text_column not in df.columns:
            raise KeyError(f"Column '{text_column}' not found in the DataFrame.")
        
        # Ensure all values are strings
        corpus = df[text_column].fillna("").astype(str).tolist()
        self.tfidf_matrix = self.vectorizer.fit_transform(corpus)
        self._fitted = True
        logger.info(f"TF-IDF Matrix fitted with shape: {self.tfidf_matrix.shape}")

    def calculate_query_similarity(self, query: str) -> np.ndarray:
        """Computes cosine similarity between a search query and the dataset.

        Args:
            query: The natural language string to match.

        Returns:
            A 1D numpy array of similarity scores corresponding to each movie row.
        """
        if not self._fitted or self.tfidf_matrix is None:
            raise RuntimeError("Calculator has not been fitted yet. Call fit() first.")
        
        logger.debug(f"Calculating similarity for query: '{query}'")
        # Transform query text to TF-IDF vector
        query_vector = self.vectorizer.transform([query])
        
        # Compute cosine similarity (shape: 1 x N)
        similarity = cosine_similarity(query_vector, self.tfidf_matrix)
        
        # Return flattened array (shape: N,)
        return similarity.flatten()

    def calculate_movie_to_movie_similarity(self, idx: int) -> np.ndarray:
        """Computes cosine similarity between a specific movie (by row index) and all movies.

        Args:
            idx: The integer row index of the target movie.

        Returns:
            A 1D numpy array of similarity scores.
        """
        if not self._fitted or self.tfidf_matrix is None:
            raise RuntimeError("Calculator has not been fitted yet. Call fit() first.")
        
        logger.debug(f"Calculating similarity for movie index: {idx}")
        # Get target movie vector
        target_vector = self.tfidf_matrix[idx]
        
        # Compute cosine similarity
        similarity = cosine_similarity(target_vector, self.tfidf_matrix)
        
        return similarity.flatten()
