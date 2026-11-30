"""Movie dataset loader module for MoodFlix AI.

This module is responsible for loading the TMDB 5000 Movies & Credits datasets.
If the datasets are missing locally, it automatically downloads them from a
public GitHub mirror to ensure seamless setup.
"""

import logging
import os
from pathlib import Path
import pandas as pd
import requests

import config

logger = logging.getLogger(__name__)

# Fallback public GitHub mirror URLs for TMDB 5000 datasets
MOVIES_URL = "https://raw.githubusercontent.com/masumhasan/Movie-Recommender-AI/main/tmdb_5000_movies.csv"
CREDITS_URL = "https://raw.githubusercontent.com/masumhasan/Movie-Recommender-AI/main/tmdb_5000_credits.csv"


class MovieDatasetLoader:
    """Handles checking, downloading, and loading the movie datasets."""

    def __init__(
        self,
        movies_path: Path = config.MOVIES_CSV,
        credits_path: Path = config.CREDITS_CSV
    ) -> None:
        self.movies_path = Path(movies_path)
        self.credits_path = Path(credits_path)
        
        # Ensure parent directories exist
        self.movies_path.parent.mkdir(parents=True, exist_ok=True)

    def _download_file(self, url: str, destination: Path) -> None:
        """Downloads a file from a URL to a local destination.

        Args:
            url: Remote file URL.
            destination: Local file path where it will be saved.
        """
        logger.info(f"Downloading dataset from {url} to {destination}...")
        response = requests.get(url, stream=True)
        response.raise_for_status()
        
        total_size = int(response.headers.get("content-length", 0))
        block_size = 1024 * 1024  # 1MB chunks
        
        downloaded = 0
        with open(destination, "wb") as f:
            for chunk in response.iter_content(chunk_size=block_size):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total_size > 0:
                        percent = (downloaded / total_size) * 100
                        logger.info(f"Download Progress: {percent:.1f}% ({downloaded}/{total_size} bytes)")
                    else:
                        logger.info(f"Downloaded {downloaded} bytes")
                        
        logger.info(f"File downloaded successfully to {destination}")

    def ensure_datasets_exist(self) -> None:
        """Verifies if CSV files exist, and downloads them if missing."""
        if not self.movies_path.exists():
            logger.warning(f"Movies dataset not found at {self.movies_path}. Downloading...")
            try:
                self._download_file(MOVIES_URL, self.movies_path)
            except Exception as e:
                logger.error(f"Failed to download movies dataset: {e}")
                raise FileNotFoundError(
                    f"Movies CSV is missing at {self.movies_path} and download failed. "
                    "Please download it manually from Kaggle (TMDB 5000 Movie Dataset) and place it there."
                ) from e

        if not self.credits_path.exists():
            logger.warning(f"Credits dataset not found at {self.credits_path}. Downloading...")
            try:
                self._download_file(CREDITS_URL, self.credits_path)
            except Exception as e:
                logger.error(f"Failed to download credits dataset: {e}")
                # Remove movies dataset if credits download failed to keep workspace clean
                if self.movies_path.exists():
                    os.remove(self.movies_path)
                raise FileNotFoundError(
                    f"Credits CSV is missing at {self.credits_path} and download failed. "
                    "Please download it manually from Kaggle (TMDB 5000 Movie Dataset) and place it there."
                ) from e

    def load_data(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Ensures datasets exist, then loads and returns them.

        Returns:
            A tuple of (movies_dataframe, credits_dataframe).
        """
        # Trigger download if needed
        self.ensure_datasets_exist()
        
        # Load CSVs
        logger.info(f"Loading {self.movies_path}...")
        movies_df = pd.read_csv(self.movies_path)
        logger.info(f"Loaded movies dataset. Shape: {movies_df.shape}")
        
        logger.info(f"Loading {self.credits_path}...")
        credits_df = pd.read_csv(self.credits_path)
        logger.info(f"Loaded credits dataset. Shape: {credits_df.shape}")
        
        return movies_df, credits_df
