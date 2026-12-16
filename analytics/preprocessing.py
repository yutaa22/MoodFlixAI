"""Data preprocessing module for TMDB 5000 Movies & Credits datasets.

Cleans, parses JSON fields, computes Bayesian weighted ratings, log-scaled
popularity, release years, and builds metadata soups for TF-IDF similarity.
"""

import json
import logging
from typing import Any, Dict, List, Union
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

logger = logging.getLogger(__name__)


class MoviePreprocessor:
    """Preprocesses the TMDB 5000 movies and credits datasets for recommendation."""

    def __init__(self) -> None:
        self.popularity_scaler = MinMaxScaler()
        self.vote_scaler = MinMaxScaler()

    def merge_datasets(self, movies_df: pd.DataFrame, credits_df: pd.DataFrame) -> pd.DataFrame:
        """Merge the movies and credits DataFrames on movie ID."""
        logger.info("Merging movies and credits datasets...")
        credits_clean = credits_df.copy()
        if "movie_id" in credits_clean.columns:
            credits_clean = credits_clean.rename(columns={"movie_id": "id"})

        merged_df = pd.merge(movies_df, credits_clean, on="id", suffixes=("", "_credits"))
        if "title_credits" in merged_df.columns:
            merged_df = merged_df.drop(columns=["title_credits"])

        merged_df = merged_df.drop_duplicates(subset=["id"]).reset_index(drop=True)
        logger.info("Merged dataset shape: %s", merged_df.shape)
        return merged_df

    def safe_parse_json(self, val: Union[str, float, Any]) -> List[Dict[str, Any]]:
        """Safely parse JSON array strings from dataset columns."""
        if val is None or (isinstance(val, float) and np.isnan(val)) or not isinstance(val, str):
            return []
        try:
            parsed = json.loads(val)
            return parsed if isinstance(parsed, list) else []
        except (json.JSONDecodeError, TypeError) as exc:
            logger.warning("Error parsing JSON: %s", exc)
            return []

    def extract_names(self, val: Union[str, float, Any], key: str = "name") -> List[str]:
        """Extract values corresponding to a key from a JSON list of dicts."""
        parsed = self.safe_parse_json(val)
        return [str(item[key]) for item in parsed if isinstance(item, dict) and key in item and item[key]]

    def extract_director(self, crew_val: Union[str, float, Any]) -> str:
        """Extract the director's name from the crew JSON list."""
        parsed = self.safe_parse_json(crew_val)
        for member in parsed:
            if isinstance(member, dict) and member.get("job") == "Director":
                return str(member.get("name", "") or "")
        return ""

    @staticmethod
    def clean_text_feature(text_list: List[str]) -> str:
        """Normalize multi-word feature tokens so TF-IDF treats each entity cleanly."""
        return " ".join(str(text).replace(" ", "").lower() for text in text_list if text)

    def create_metadata_soup(self, row: pd.Series) -> str:
        """Combine overview, tagline, genres, keywords, cast, and director into a soup."""
        genres_tokens = self.clean_text_feature(row["parsed_genres"])
        genres_words = " ".join(str(g).lower() for g in row["parsed_genres"])
        keywords_tokens = self.clean_text_feature(row["parsed_keywords"])
        keywords_words = " ".join(str(k).lower() for k in row["parsed_keywords"])
        cast = self.clean_text_feature(row["parsed_cast"][:4])
        director_token = str(row["director"]).replace(" ", "").lower() if row["director"] else ""
        director_words = str(row["director"]).lower() if row["director"] else ""
        overview = str(row["overview"]).lower() if pd.notna(row["overview"]) else ""
        tagline = str(row["tagline"]).lower() if pd.notna(row["tagline"]) else ""

        soup = (
            f"{overview} {tagline} {genres_words} {genres_tokens} "
            f"{keywords_words} {keywords_tokens} {cast} {director_words} {director_token}"
        )
        return " ".join(soup.split())

    def process(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        """Clean, parse, normalize, and enrich the merged dataset."""
        logger.info("Preprocessing dataset...")
        df = raw_df.copy()

        df["overview"] = df["overview"].fillna("").astype(str)
        df["tagline"] = df["tagline"].fillna("").astype(str)
        df["original_language"] = df["original_language"].fillna("en").astype(str)
        df["runtime"] = pd.to_numeric(df["runtime"], errors="coerce").fillna(0).astype(float)
        df["vote_average"] = pd.to_numeric(df["vote_average"], errors="coerce").fillna(0.0).astype(float)
        df["vote_count"] = pd.to_numeric(df["vote_count"], errors="coerce").fillna(0).astype(int)
        df["popularity"] = pd.to_numeric(df["popularity"], errors="coerce").fillna(0.0).astype(float)
        df["budget"] = pd.to_numeric(df.get("budget", 0), errors="coerce").fillna(0).astype(float)
        df["revenue"] = pd.to_numeric(df.get("revenue", 0), errors="coerce").fillna(0).astype(float)

        # Numeric release year for filtering & trend analytics
        df["release_year"] = (
            pd.to_numeric(df["release_date"].fillna("").astype(str).str[:4], errors="coerce")
            .fillna(0)
            .astype(int)
        )

        # Parse JSON columns
        df["parsed_genres"] = df["genres"].apply(self.extract_names)
        df["parsed_keywords"] = df["keywords"].apply(self.extract_names)
        df["parsed_cast"] = df["cast"].apply(self.extract_names)
        df["director"] = df["crew"].apply(self.extract_director)
        df["parsed_languages"] = df["spoken_languages"].apply(
            lambda x: self.extract_names(x, key="iso_639_1")
        )
        df["primary_genre"] = df["parsed_genres"].apply(
            lambda g: g[0] if isinstance(g, list) and g else "Other"
        )

        # Build rich TF-IDF soup
        df["soup"] = df.apply(self.create_metadata_soup, axis=1)

        # Log-scale popularity so blockbuster outliers do not crush 99% of films near zero
        log_pop = np.log1p(df[["popularity"]].clip(lower=0.0))
        df["normalized_popularity"] = self.popularity_scaler.fit_transform(log_pop).ravel()

        # IMDb Bayesian Weighted Rating prevents 1-vote 10.0 anomalies from dominating top ranks
        valid_votes = df.loc[df["vote_count"] > 0, "vote_average"]
        c_mean = float(valid_votes.mean()) if not valid_votes.empty else 6.0
        m_min_votes = 60.0
        v = df["vote_count"].astype(float)
        r = df["vote_average"].astype(float)
        df["weighted_rating"] = (v / (v + m_min_votes)) * r + (m_min_votes / (v + m_min_votes)) * c_mean
        df["normalized_vote"] = self.vote_scaler.fit_transform(df[["weighted_rating"]]).ravel()

        logger.info("Preprocessing complete (%d rows).", df.shape[0])
        return df
