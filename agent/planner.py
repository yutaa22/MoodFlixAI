"""LLM Planner module for MoodFlix AI.

Translates a natural language mood/film query into structured search parameters
using OpenRouter LLMs with resilient multi-model fallback and local rule-based
heuristic parsing when offline.
"""

import logging
import re
from typing import Any, Dict, List, Optional

from .llm_client import OpenRouterJSONClient
from .prompts import PLANNER_SYSTEM_PROMPT, PLANNER_USER_TEMPLATE, TMDB_GENRES

logger = logging.getLogger(__name__)

_GENRE_CANONICAL_MAP: Dict[str, str] = {g.lower(): g for g in TMDB_GENRES}
_GENRE_CANONICAL_MAP.update(
    {
        "sci-fi": "Science Fiction",
        "scifi": "Science Fiction",
        "sci fi": "Science Fiction",
        "rom-com": "Romance",
        "romcom": "Romance",
        "animated": "Animation",
        "kids": "Family",
        "biopic": "History",
        "musical": "Music",
    }
)

_LANGUAGE_MAP: Dict[str, str] = {
    "english": "en",
    "french": "fr",
    "france": "fr",
    "spanish": "es",
    "spain": "es",
    "espanol": "es",
    "japanese": "ja",
    "japan": "ja",
    "anime": "ja",
    "korean": "ko",
    "korea": "ko",
    "hindi": "hi",
    "bollywood": "hi",
    "indian": "hi",
    "german": "de",
    "germany": "de",
    "italian": "it",
    "italy": "it",
    "chinese": "zh",
    "mandarin": "zh",
    "cantonese": "cn",
}

_STOPWORDS = {
    "i", "me", "my", "we", "you", "the", "a", "an", "and", "or", "but", "want",
    "need", "just", "like", "something", "movie", "movies", "film", "films",
    "watch", "watching", "feel", "feeling", "today", "tonight", "night", "day",
    "had", "have", "after", "good", "great", "really", "very", "some", "for",
    "with", "about", "that", "this", "from", "into", "please", "recommend",
}


class MoviePlanner:
    """Uses OpenRouter LLM or local heuristics to plan recommendation searches."""

    def __init__(self, llm_client: Optional[OpenRouterJSONClient] = None) -> None:
        self.llm = llm_client or OpenRouterJSONClient()
        if not self.llm.is_available:
            logger.warning(
                "No OpenRouter API key detected. LLM Planner will use local heuristic parsing."
            )

    @staticmethod
    def _normalize_genres(raw_genres: Any) -> List[str]:
        """Validate and canonicalize genres against TMDB_GENRES."""
        if isinstance(raw_genres, str):
            raw_list = [g.strip() for g in raw_genres.split(",") if g.strip()]
        elif isinstance(raw_genres, list):
            raw_list = [str(g).strip() for g in raw_genres if str(g).strip()]
        else:
            raw_list = []

        normalized: List[str] = []
        for item in raw_list:
            canonical = _GENRE_CANONICAL_MAP.get(item.lower())
            if canonical and canonical not in normalized:
                normalized.append(canonical)
        return normalized[:4]

    @staticmethod
    def _normalize_language(raw_lang: Any) -> str:
        """Normalize language output to ISO 639-1 two-letter code or empty string."""
        if not raw_lang:
            return ""
        val = str(raw_lang).strip().lower()
        if val in {"any", "all", "none", "n/a", ""}:
            return ""
        if val in _LANGUAGE_MAP:
            return _LANGUAGE_MAP[val]
        if len(val) == 2 and val.isalpha():
            return val
        return ""

    @staticmethod
    def _normalize_min_rating(raw_rating: Any) -> float:
        """Clamp minimum rating safely into [0.0, 9.0]."""
        try:
            rating = float(raw_rating)
        except (TypeError, ValueError):
            return 6.0
        return round(max(0.0, min(9.0, rating)), 1)

    @staticmethod
    def _extract_query_keywords(query: str) -> List[str]:
        """Extract salient non-stopword tokens from the user query."""
        tokens = re.findall(r"[a-zA-Z0-9'-]+", query.lower())
        keywords: List[str] = []
        for tok in tokens:
            cleaned = tok.strip("'-")
            if len(cleaned) >= 3 and cleaned not in _STOPWORDS and cleaned not in keywords:
                keywords.append(cleaned)
        return keywords[:8]

    def _heuristic_parse(self, query: str) -> Dict[str, Any]:
        """Fallback local parser extracting mood, intent, genres, and keywords via rules."""
        logger.info("Executing local heuristic planner...")
        q_lower = query.lower()

        def has_word(terms: List[str]) -> bool:
            pattern = r"\b(?:" + "|".join(re.escape(t) for t in terms) + r")\b"
            return bool(re.search(pattern, q_lower))

        mood = "curious / open-minded"
        intent = "discover engaging, well-matched cinema"
        genres: List[str] = []
        language = ""
        minimum_rating = 6.0

        keyword_rules = [
            (["comedy", "funny", "laugh", "humor", "hilarious", "romcom", "rom-com", "witty"], ["Comedy"]),
            (["scary", "horror", "creepy", "spooky", "ghost", "haunted", "slasher"], ["Horror"]),
            (["love", "romantic", "romance", "date night", "heartbreak"], ["Romance"]),
            (["space", "future", "futuristic", "sci-fi", "scifi", "alien", "cyberpunk", "time travel"], ["Science Fiction"]),
            (["action", "fight", "explosive", "superhero", "martial", "spy"], ["Action"]),
            (["adventure", "quest", "journey", "expedition", "treasure"], ["Adventure"]),
            (["magic", "fantasy", "wizard", "mythical", "dragon"], ["Fantasy"]),
            (["drama", "emotional", "tearjerker", "moving", "touching"], ["Drama"]),
            (["thriller", "suspense", "tense", "heist", "psychological", "dark", "gritty"], ["Thriller"]),
            (["mystery", "detective", "whodunit", "enigma", "twist"], ["Mystery"]),
            (["crime", "mafia", "gangster", "noir", "cartel"], ["Crime"]),
            (["family", "kids", "children", "cozy", "heartwarming", "wholesome", "feel-good"], ["Family", "Comedy"]),
            (["animation", "animated", "cartoon", "pixar", "ghibli", "anime"], ["Animation"]),
            (["war", "battlefield", "soldier", "wwii", "military"], ["War"]),
            (["history", "historical", "period", "biopic", "true story"], ["History"]),
            (["western", "cowboy", "frontier"], ["Western"]),
            (["music", "musical", "concert", "band", "singer"], ["Music"]),
            (["documentary", "docuseries", "real life"], ["Documentary"]),
        ]

        for terms, mapped in keyword_rules:
            if has_word(terms):
                for mg in mapped:
                    if mg not in genres:
                        genres.append(mg)

        if has_word(["stressed", "terrible", "exhausted", "bad", "tired", "burnout", "exams", "overwhelmed"]):
            mood = "stressed & fatigued"
            intent = "decompress, lift spirits, and unwind effortlessly"
            for g in ["Comedy", "Family"]:
                if g not in genres and len(genres) < 3:
                    genres.append(g)
        elif has_word(["sad", "lonely", "heartbroken", "down", "blue"]):
            mood = "melancholic / reflective"
            intent = "find emotional comfort and warm catharsis"
            for g in ["Drama", "Comedy"]:
                if g not in genres and len(genres) < 3:
                    genres.append(g)
        elif has_word(["excited", "happy", "energetic", "pumped", "adrenaline", "friday"]):
            mood = "high-energy & upbeat"
            intent = "enjoy fast-paced, thrilling entertainment"
            for g in ["Action", "Adventure"]:
                if g not in genres and len(genres) < 3:
                    genres.append(g)
        elif has_word(["mind-bending", "smart", "deep", "clever", "philosophical", "thought-provoking", "twist"]):
            mood = "intellectually curious"
            intent = "engage with clever storytelling and unexpected twists"
            for g in ["Mystery", "Science Fiction", "Thriller"]:
                if g not in genres and len(genres) < 3:
                    genres.append(g)
        elif has_word(["cozy", "rainy", "chill", "relaxing", "warm", "comfort"]):
            mood = "cozy & relaxed"
            intent = "settle into comforting, atmospheric storytelling"
            for g in ["Comedy", "Romance", "Animation"]:
                if g not in genres and len(genres) < 3:
                    genres.append(g)

        if not genres:
            genres = ["Drama", "Comedy"]

        for lang_name, lang_code in _LANGUAGE_MAP.items():
            if has_word([lang_name]):
                language = lang_code
                break

        if has_word(["critically acclaimed", "acclaimed", "masterpiece", "classic", "best", "top rated", "oscar"]):
            minimum_rating = 7.4
        elif has_word(["great", "solid", "quality"]):
            minimum_rating = 6.8

        return {
            "mood": mood,
            "intent": intent,
            "genres": genres[:3],
            "search_keywords": self._extract_query_keywords(query),
            "language": language,
            "minimum_rating": minimum_rating,
            "reason": "Structured via local rule-based heuristic analyzer.",
            "source": "heuristic",
            "model_used": "Local Heuristic Engine",
        }

    def plan(self, user_query: str) -> Dict[str, Any]:
        """Plan recommendation search criteria from a natural-language query."""
        if not self.llm.is_available:
            return self._heuristic_parse(user_query)

        try:
            user_prompt = PLANNER_USER_TEMPLATE.format(user_query=user_query)
            parsed_plan, used_model = self.llm.complete_json(
                system_prompt=PLANNER_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                temperature=0.1,
                max_tokens=1600,
            )

            genres = self._normalize_genres(parsed_plan.get("genres", []))
            if not genres:
                genres = self._heuristic_parse(user_query)["genres"]

            raw_kw = parsed_plan.get("search_keywords", [])
            if isinstance(raw_kw, str):
                keywords = [k.strip() for k in raw_kw.split(",") if k.strip()]
            elif isinstance(raw_kw, list):
                keywords = [str(k).strip() for k in raw_kw if str(k).strip()]
            else:
                keywords = []
            if not keywords:
                keywords = self._extract_query_keywords(user_query)

            return {
                "mood": str(parsed_plan.get("mood") or "reflective").strip(),
                "intent": str(parsed_plan.get("intent") or "find matching movies").strip(),
                "genres": genres,
                "search_keywords": keywords[:8],
                "language": self._normalize_language(parsed_plan.get("language", "")),
                "minimum_rating": self._normalize_min_rating(parsed_plan.get("minimum_rating", 6.0)),
                "reason": str(parsed_plan.get("reason") or "Planned via OpenRouter AI.").strip(),
                "source": "openrouter",
                "model_used": used_model,
            }

        except Exception as exc:
            logger.warning("OpenRouter Planner unavailable (%s). Falling back to heuristics.", exc)
            return self._heuristic_parse(user_query)
