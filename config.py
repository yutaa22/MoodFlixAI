"""Configuration settings and constants for MoodFlix AI.

This module handles loading environment variables and defines constants
used across the system for LLM clients, datasets, and TMDB API.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Base directories
BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
ASSETS_DIR = BASE_DIR / "assets"

# Ensure directories exist
DATASET_DIR.mkdir(parents=True, exist_ok=True)
ASSETS_DIR.mkdir(parents=True, exist_ok=True)

# Dataset file paths
MOVIES_CSV = DATASET_DIR / "tmdb_5000_movies.csv"
CREDITS_CSV = DATASET_DIR / "tmdb_5000_credits.csv"

# API keys and endpoints
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# Suggested models
DEFAULT_LLM_MODEL = os.getenv("LLM_MODEL", "google/gemma-3-27b-it:free")
FALLBACK_LLM_MODEL = "meta-llama/llama-3-8b-instruct:free"

# TMDB API
TMDB_API_KEY = os.getenv("TMDB_API_KEY", "")
TMDB_BASE_URL = "https://api.themoviedb.org/3"
TMDB_IMAGE_BASE_URL = "https://image.tmdb.org/t/p/w500"

# Application Settings
MAX_RECOMMENDATIONS = 10
DEFAULT_LANGUAGE = "en"
DEFAULT_MIN_RATING = 6.0

# Logging Configuration
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
