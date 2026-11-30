"""LLM Responder module for MoodFlix AI.

This module calls the OpenRouter API using the OpenAI SDK to generate a overall recommendation
summary and tailored justifications ("why recommended") for every recommended movie.
Includes a local template-based text generator fallback.
"""

import json
import logging
import re
from typing import Dict, Any, List
import pandas as pd
from openai import OpenAI

import config
from .prompts import RESPONDER_SYSTEM_PROMPT, RESPONDER_USER_TEMPLATE

logger = logging.getLogger(__name__)


class MovieResponder:
    """Uses LLM (OpenRouter) or local heuristics to explain recommendation choices."""

    def __init__(self) -> None:
        self.api_key = config.OPENROUTER_API_KEY.strip() if config.OPENROUTER_API_KEY else ""
        self.model = config.DEFAULT_LLM_MODEL
        
        # Initialize OpenAI client if key exists
        if self.api_key and self.api_key != "your_openrouter_api_key_here":
            self.client = OpenAI(
                base_url=config.OPENROUTER_BASE_URL,
                api_key=self.api_key
            )
        else:
            self.client = None
            logger.warning("No OpenRouter API key detected. LLM Responder will fall back to Heuristic Template-Based Explanations.")

    def _parse_json_robustly(self, text: str) -> Dict[str, Any]:
        """Extracts and parses JSON from LLM output, handling markdown blocks."""
        clean_text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.MULTILINE)
        clean_text = re.sub(r"\s*```$", "", clean_text, flags=re.MULTILINE)
        clean_text = clean_text.strip()
        
        start_idx = clean_text.find("{")
        end_idx = clean_text.rfind("}")
        
        if start_idx != -1 and end_idx != -1:
            clean_text = clean_text[start_idx : end_idx + 1]
            
        return json.loads(clean_text)

    def _heuristic_respond(
        self,
        user_query: str,
        planner_intent: str,
        movies: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Local template-based explanation generator in case LLM is unavailable.

        Args:
            user_query: User's search query.
            planner_intent: Planner's mapped intent.
            movies: List of retrieved movie dictionaries.

        Returns:
            A dictionary matching the structured responder schema.
        """
        logger.info("Executing Heuristic Explanation Generator fallback...")
        
        # Overall Summary fallback
        overall_summary = (
            f"Based on your mood query '{user_query}', I scanned the TMDB database for films matching "
            f"your intent to '{planner_intent}'. Here are the top matches, ranked by a combination of "
            f"textual relevance, ratings, and genre alignment."
        )
        
        explanations = {}
        for movie in movies:
            title = movie.get("title", "Unknown Movie")
            genres = ", ".join(movie.get("parsed_genres", []))
            rating = movie.get("vote_average", 0.0)
            confidence = movie.get("confidence_score", 0.0)
            similarity = movie.get("similarity_score", 0.0)
            
            # Formulate structural justification
            reason_parts = []
            if similarity > 0.15:
                reason_parts.append("its storyline and description strongly resonate with your request")
            if movie.get("genre_match_score", 0.0) > 0.5:
                reason_parts.append(f"it aligns with your desired genres ({genres})")
            if rating >= 7.5:
                reason_parts.append(f"it is a critically acclaimed title with an average rating of {rating}/10")
            elif movie.get("popularity", 0) > 100:
                reason_parts.append("it is a highly popular, widely appreciated favorite")
            
            # Combine parts
            if reason_parts:
                if len(reason_parts) > 1:
                    reasons = f"{', '.join(reason_parts[:-1])}, and because {reason_parts[-1]}"
                else:
                    reasons = reason_parts[0]
                justification = f"This movie ranks highly (Confidence: {confidence}%) because {reasons}."
            else:
                justification = f"This title aligns well with your preferences, showing solid ratings ({rating}/10) and genre compatibility."
                
            explanations[title] = justification

        return {
            "overall_summary": overall_summary,
            "explanations": explanations
        }

    def generate_explanations(
        self,
        user_query: str,
        planner_intent: str,
        movies_df: pd.DataFrame
    ) -> Dict[str, Any]:
        """Generates explanations for recommended movies.

        Args:
            user_query: User search query.
            planner_intent: Mapped query intent.
            movies_df: DataFrame containing the top movies.

        Returns:
            Dictionary containing overall summary and movie-specific explanations.
        """
        # Convert df to dictionary records
        if movies_df.empty:
            return {
                "overall_summary": "No movies found matching your criteria. Try adjusting your filters.",
                "explanations": {}
            }
            
        movies = movies_df.to_dict(orient="records")
        
        # If client not initialized, use heuristics
        if not self.client:
            return self._heuristic_respond(user_query, planner_intent, movies)

        try:
            logger.info("Calling OpenRouter LLM Responder...")
            
            # Build clean list of movies for LLM context to avoid exceeding token limits
            movies_context = []
            for m in movies:
                movies_context.append({
                    "title": m.get("title"),
                    "genres": m.get("parsed_genres", []),
                    "vote_average": m.get("vote_average"),
                    "popularity": m.get("popularity"),
                    "overview": m.get("overview"),
                    "confidence_score": m.get("confidence_score")
                })
                
            movies_data_str = json.dumps(movies_context, indent=2)
            user_prompt = RESPONDER_USER_TEMPLATE.format(
                user_query=user_query,
                planner_intent=planner_intent,
                movies_data=movies_data_str
            )
            
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": RESPONDER_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.3,
                response_format={"type": "json_object"}
            )
            
            response_text = response.choices[0].message.content
            if not response_text:
                raise ValueError("Received empty response from OpenRouter.")
                
            logger.debug(f"Responder LLM Response: {response_text}")
            parsed_response = self._parse_json_robustly(response_text)
            
            # Double check all recommended movie titles exist in explanations
            # If any are missing, fill them in using local heuristic fallback
            explanations = parsed_response.setdefault("explanations", {})
            for m in movies:
                title = m["title"]
                if title not in explanations:
                    fallback_single = self._heuristic_respond(user_query, planner_intent, [m])
                    explanations[title] = fallback_single["explanations"][title]
                    
            return parsed_response
            
        except Exception as e:
            logger.error(f"Error calling OpenRouter LLM Responder: {e}. Falling back to Heuristics.")
            return self._heuristic_respond(user_query, planner_intent, movies)
