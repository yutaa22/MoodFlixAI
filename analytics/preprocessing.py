"""Data preprocessing module for TMDB 5000 Movies & Credits datasets.

This module provides classes and functions to load, merge, clean, parse,
and normalize dataset features, preparing them for similarity calculations
and recommendation ranking.
"""

import json
import logging
from typing import List, Dict, Any, Union
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

logger = logging.getLogger(__name__)


class MoviePreprocessor:
    """Preprocesses the TMDB 5000 movies and credits datasets for recommendation."""

    def __init__(self) -> None:
        self.scaler = MinMaxScaler()

    def merge_datasets(self, movies_df: pd.DataFrame, credits_df: pd.DataFrame) -> pd.DataFrame:
        """Merges the movies and credits dataframes.

        Args:
            movies_df: The movies DataFrame containing movie metadata.
            credits_df: The credits DataFrame containing cast/crew details.

        Returns:
            A merged pandas DataFrame.
        """
        logger.info("Merging movies and credits datasets...")
        
        # Check and align column names for merge
        # credits_df usually has 'movie_id' or 'id'
        if "movie_id" in credits_df.columns:
            credits_df = credits_df.rename(columns={"movie_id": "id"})
        
        # Merge on 'id'
        merged_df = pd.merge(movies_df, credits_df, on="id", suffixes=("", "_credits"))
        
        # If there are duplicate titles, keep the primary one
        if "title_credits" in merged_df.columns:
            merged_df = merged_df.drop(columns=["title_credits"])
            
        logger.info(f"Merged dataset shape: {merged_df.shape}")
        return merged_df

    def safe_parse_json(self, val: Union[str, float]) -> List[Dict[str, Any]]:
        """Safely parses JSON strings from columns, handling NaNs and errors.

        Args:
            val: The string or float representing the JSON array.

        Returns:
            A list of parsed dictionaries, or an empty list.
        """
        if pd.isna(val) or not isinstance(val, str):
            return []
        try:
            return json.loads(val)
        except (json.JSONDecodeError, TypeError) as e:
            logger.warning(f"Error parsing JSON: {e}")
            return []

    def extract_names(self, val: Union[str, float], key: str = "name") -> List[str]:
        """Extracts values corresponding to a key from a JSON list of dicts.

        Args:
            val: The JSON string or list.
            key: The key in the JSON objects to extract.

        Returns:
            A list of string values.
        """
        parsed = self.safe_parse_json(val)
        return [item[key] for item in parsed if key in item]

    def extract_director(self, crew_val: Union[str, float]) -> str:
        """Extracts the director's name from the crew list.

        Args:
            crew_val: The JSON string of crew details.

        Returns:
            The name of the director, or an empty string.
        """
        parsed = self.safe_parse_json(crew_val)
        for member in parsed:
            if member.get("job") == "Director":
                return member.get("name", "")
        return ""

    def clean_text_feature(self, text_list: List[str]) -> str:
        """Converts strings in a list to lowercase and removes spaces.

        This is crucial for similarity searches (e.g. converting 'Science Fiction'
        to 'sciencefiction' so TF-IDF treats it as a single token).

        Args:
            text_list: List of string elements.

        Returns:
            A space-separated string of cleaned tokens.
        """
        return " ".join([str(text).replace(" ", "").lower() for text in text_list])

    def create_metadata_soup(self, row: pd.Series) -> str:
        """Combines genres, keywords, top cast, director, and overview into a single text.

        Args:
            row: A row from the preprocessed DataFrame.

        Returns:
            A string containing all metadata tokens combined.
        """
        genres = self.clean_text_feature(row["parsed_genres"])
        keywords = self.clean_text_feature(row["parsed_keywords"])
        
        # Top 3 cast members
        cast = self.clean_text_feature(row["parsed_cast"][:3])
        
        # Director (make it a single word token)
        director = str(row["director"]).replace(" ", "").lower() if row["director"] else ""
        
        overview = str(row["overview"]).lower() if pd.notna(row["overview"]) else ""
        tagline = str(row["tagline"]).lower() if pd.notna(row["tagline"]) else ""
        
        # Combine everything
        soup = f"{overview} {tagline} {genres} {keywords} {cast} {director}"
        return soup.strip()

    def process(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        """Processes the merged dataframe, transforming and parsing fields.

        Args:
            raw_df: The raw merged DataFrame.

        Returns:
            The preprocessed DataFrame with parsed columns, text soups,
            and normalized values.
        """
        logger.info("Preprocessing dataset...")
        df = raw_df.copy()

        # Fill NAs
        df["overview"] = df["overview"].fillna("")
        df["tagline"] = df["tagline"].fillna("")
        df["runtime"] = df["runtime"].fillna(0)
        df["vote_average"] = df["vote_average"].fillna(0.0)
        df["vote_count"] = df["vote_count"].fillna(0)
        df["popularity"] = df["popularity"].fillna(0.0)

        # Parse JSON columns into lists of strings
        df["parsed_genres"] = df["genres"].apply(lambda x: self.extract_names(x))
        df["parsed_keywords"] = df["keywords"].apply(lambda x: self.extract_names(x))
        df["parsed_cast"] = df["cast"].apply(lambda x: self.extract_names(x))
        df["director"] = df["crew"].apply(self.extract_director)
        
        # Extract languages (original_language is a 2-char code, spoken_languages is JSON)
        df["parsed_languages"] = df["spoken_languages"].apply(lambda x: self.extract_names(x, key="iso_639_1"))

        # Create soup of features for similarity vectorization
        df["soup"] = df.apply(self.create_metadata_soup, axis=1)

        # Normalize ratings & popularity using MinMaxScaler
        # Use reshape(-1, 1) as required by sklearn Scaler
        df["normalized_popularity"] = self.scaler.fit_transform(df[["popularity"]])
        df["normalized_vote"] = self.scaler.fit_transform(df[["vote_average"]])

        logger.info("Preprocessing complete.")
        return df
