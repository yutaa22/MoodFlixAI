"""LLM Planner module for MoodFlix AI.

This module calls the OpenRouter API using the OpenAI SDK to translate the
user's natural language query into structured JSON parameters for movie filtering
and similarity searches. Includes a local heuristic parser fallback if the API is offline.
"""

import json
import logging
import re
from typing import Dict, Any, List
from openai import OpenAI

import config
from .prompts import PLANNER_SYSTEM_PROMPT, PLANNER_USER_TEMPLATE, TMDB_GENRES

logger = logging.getLogger(__name__)


class MoviePlanner:
    """Uses LLM (OpenRouter) or local heuristics to plan recommendation searches."""

    def __init__(self) -> None:
        self.api_key = config.OPENROUTER_API_KEY.strip() if config.OPENROUTER_API_KEY else ""
        self.model = config.DEFAULT_LLM_MODEL
        self.fallback_model = config.FALLBACK_LLM_MODEL
        
        # Initialize OpenAI client if key exists
        if self.api_key and self.api_key != "your_openrouter_api_key_here":
            self.client = OpenAI(
                base_url=config.OPENROUTER_BASE_URL,
                api_key=self.api_key
            )
        else:
            self.client = None
            logger.warning("No OpenRouter API key detected. LLM Planner will fall back to Heuristic Rule-Based Parsing.")

    def _parse_json_robustly(self, text: str) -> Dict[str, Any]:
        """Extracts and parses JSON from LLM output, handling markdown blocks.

        Args:
            text: The raw LLM string response.

        Returns:
            A parsed dictionary.
        """
        # Remove markdown code blocks if present
        clean_text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.MULTILINE)
        clean_text = re.sub(r"\s*```$", "", clean_text, flags=re.MULTILINE)
        clean_text = clean_text.strip()
        
        # Find first '{' and last '}'
        start_idx = clean_text.find("{")
        end_idx = clean_text.rfind("}")
        
        if start_idx != -1 and end_idx != -1:
            clean_text = clean_text[start_idx : end_idx + 1]
            
        return json.loads(clean_text)

    def _heuristic_parse(self, query: str) -> Dict[str, Any]:
        """Fallback local parser that extracts basic query parameters using keyword rules.

        Args:
            query: The user's natural language request.

        Returns:
            A dictionary matching the structured planner schema.
        """
        logger.info("Executing Heuristic Rule-Based Parser fallback...")
        q_lower = query.lower()
        
        # Initialize defaults
        mood = "unknown"
        intent = "recommend movies matching input terms"
        genres: List[str] = []
        language = ""
        minimum_rating = 6.0
        
        # Heuristic Genre and Mood Matching
        keyword_genres = {
            "comedy": ["Comedy"], "funny": ["Comedy"], "laugh": ["Comedy"], "humor": ["Comedy"], "hilarious": ["Comedy"],
            "scary": ["Horror"], "horror": ["Horror"], "creepy": ["Horror"], "spooky": ["Horror"],
            "love": ["Romance"], "romantic": ["Romance"], "romance": ["Romance"],
            "space": ["Science Fiction"], "future": ["Science Fiction"], "sci-fi": ["Science Fiction"], "scifi": ["Science Fiction"],
            "action": ["Action"], "fight": ["Action"], "explosive": ["Action"], "adventure": ["Adventure"],
            "magic": ["Fantasy"], "fantasy": ["Fantasy"],
            "drama": ["Drama"], "emotional": ["Drama"], "sad": ["Drama"], "cry": ["Drama"],
            "thriller": ["Thriller"], "suspense": ["Thriller"], "mysterious": ["Mystery"], "mystery": ["Mystery"],
            "family": ["Family"], "kids": ["Family"], "children": ["Family"], "animation": ["Animation"], "cartoon": ["Animation"],
            "war": ["War"], "history": ["History"], "historical": ["History"], "cowboy": ["Western"], "western": ["Western"]
        }
        
        for keyword, mapped_genres in keyword_genres.items():
            if keyword in q_lower:
                for mg in mapped_genres:
                    if mg not in genres:
                        genres.append(mg)
                        
        # Default genre if none matched
        if not genres:
            genres = ["Drama"]
            
        # Detect mood / intent
        if any(w in q_lower for w in ["stressed", "terrible", "exhausted", "bad", "tired", "sad"]):
            mood = "stressed / fatigued"
            intent = "unwind, relax, and escape reality"
            if "Comedy" not in genres and len(genres) < 3:
                genres.append("Comedy")
        elif any(w in q_lower for w in ["excited", "happy", "energetic"]):
            mood = "happy / upbeat"
            intent = "maintain high energy and have fun"
        elif any(w in q_lower for w in ["thought", "smart", "deep", "mind", "clever"]):
            mood = "reflective / intellectual"
            intent = "intellectual stimulation and mystery solving"
            if "Mystery" not in genres and "Drama" not in genres:
                genres.append("Mystery")

        # Detect languages
        if "french" in q_lower or "france" in q_lower:
            language = "fr"
        elif "spanish" in q_lower or "spain" in q_lower or "espanol" in q_lower:
            language = "es"
        elif "japanese" in q_lower or "japan" in q_lower or "anime" in q_lower:
            language = "ja"
        elif "english" in q_lower:
            language = "en"
            
        # Detect rating preferences
        if any(w in q_lower for w in ["critically acclaimed", "acclaimed", "masterpiece", "top rating", "best", "high rated"]):
            minimum_rating = 7.5
        elif "good" in q_lower:
            minimum_rating = 6.8

        return {
            "mood": mood,
            "intent": intent,
            "genres": genres[:3],  # cap at 3 genres
            "language": language,
            "minimum_rating": minimum_rating,
            "reason": "Parsed locally via text matching heuristics due to empty/missing LLM API key configuration."
        }

    def plan(self, user_query: str) -> Dict[str, Any]:
        """Plans the recommendation parameters based on the query.

        Args:
            user_query: User input text.

        Returns:
            Structured planner instructions dictionary.
        """
        # If no client (no API key), use Heuristics
        if not self.client:
            return self._heuristic_parse(user_query)

        try:
            logger.info("Calling OpenRouter LLM Planner...")
            user_prompt = PLANNER_USER_TEMPLATE.format(user_query=user_query)
            
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": PLANNER_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.1,
                response_format={"type": "json_object"}
            )
            
            response_text = response.choices[0].message.content
            if not response_text:
                raise ValueError("Received empty response from OpenRouter.")
                
            logger.debug(f"Planner LLM Response: {response_text}")
            parsed_plan = self._parse_json_robustly(response_text)
            
            # Post-validate genres to ensure they belong to TMDB standard genres
            validated_genres = [
                g for g in parsed_plan.get("genres", [])
                if g in TMDB_GENRES
            ]
            parsed_plan["genres"] = validated_genres
            
            # Set defaults for key elements if missing
            parsed_plan.setdefault("mood", "neutral")
            parsed_plan.setdefault("intent", "general search")
            parsed_plan.setdefault("language", "")
            parsed_plan.setdefault("minimum_rating", 6.0)
            parsed_plan.setdefault("reason", "Parsed via OpenRouter LLM.")
            
            return parsed_plan
            
        except Exception as e:
            logger.error(f"Error calling OpenRouter LLM Planner: {e}. Falling back to Heuristics.")
            # Graceful fallback on network/API failure
            return self._heuristic_parse(user_query)
