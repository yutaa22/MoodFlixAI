"""AI Agent Coordination module for MoodFlix AI.

This module implements the MoodFlixAgent which orchestrates the entire agentic loop:
Perceive (user query) -> Plan (planner) -> Call Tool (recommender tool) ->
Observe Results (movies) -> Respond (responder).
"""

import logging
from typing import Dict, Any, Tuple
import pandas as pd

from .planner import MoviePlanner
from .responder import MovieResponder
from tools.recommender import RecommenderTool

logger = logging.getLogger(__name__)


class MoodFlixAgent:
    """The central orchestrator representing the MoodFlix Tool-Using AI Agent."""

    def __init__(self, recommender_tool: RecommenderTool) -> None:
        """Initializes the MoodFlix Agent.

        Args:
            recommender_tool: The unified recommendation tool instance.
        """
        self.recommender_tool = recommender_tool
        self.planner = MoviePlanner()
        self.responder = MovieResponder()

    def process_query(self, user_query: str) -> Dict[str, Any]:
        """Runs the complete AI Agent recommendation loop.

        Steps:
        1. Perceive: Receive and log the user's natural language request.
        2. Plan: Call MoviePlanner to extract parameters and plan search criteria.
        3. Call Tool: Invoke RecommenderTool to fetch and score candidate movies.
        4. Observe: Process the retrieved movies.
        5. Respond: Call MovieResponder to generate overall greetings and explanations.

        Args:
            user_query: The natural language string from the user.

        Returns:
            A dictionary containing:
                - 'planner_params': Structured JSON plan parameters.
                - 'overall_summary': Personalized text summary explaining the recommendation.
                - 'recommendations': A pandas DataFrame containing Top 10 enriched recommendations,
                                     including 'why_recommended' justification column.
        """
        logger.info(f"Agent perceived new request: '{user_query}'")
        
        # Step 1 & 2: Reason and Plan
        plan_params = self.planner.plan(user_query)
        logger.info(f"Agent formulated search plan: {plan_params}")
        
        # Step 3 & 4: Call Tool & Observe
        try:
            recommended_movies_df = self.recommender_tool.execute_recommendation(plan_params)
        except Exception as e:
            logger.error(f"Error calling Recommender Tool: {e}")
            # Return empty structure rather than crashing the UI
            return {
                "planner_params": plan_params,
                "overall_summary": "I encountered an issue searching our movie collection. Please try again.",
                "recommendations": pd.DataFrame()
            }
            
        if recommended_movies_df.empty:
            logger.warning("Agent retrieved 0 search results.")
            return {
                "planner_params": plan_params,
                "overall_summary": "I couldn't find any movies matching those exact criteria. Try adjusting your preferences or query.",
                "recommendations": pd.DataFrame()
            }
            
        # Step 5: Respond (Generate explanations for recommended movies)
        logger.info("Agent generating natural language justifications...")
        explanation_data = self.responder.generate_explanations(
            user_query=user_query,
            planner_intent=plan_params.get("intent", "find matching movies"),
            movies_df=recommended_movies_df
        )
        
        overall_summary = explanation_data.get("overall_summary", "")
        explanations_dict = explanation_data.get("explanations", {})
        
        # Map movie-specific explanations back into the DataFrame
        def get_justification(title: str) -> str:
            return explanations_dict.get(title, "This movie fits your request criteria.")
            
        # Create a new column in recommendations for visual display
        recommended_movies_df["why_recommended"] = recommended_movies_df["title"].apply(get_justification)
        
        logger.info("Agentic execution loop complete.")
        return {
            "planner_params": plan_params,
            "overall_summary": overall_summary,
            "recommendations": recommended_movies_df
        }
