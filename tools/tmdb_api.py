"""TMDB API integration client for MoodFlix AI.

This module fetches:
- Movie runtime
- Trailer links
- Backdrop information
- General TMDB metadata

Poster functionality has intentionally been removed.
"""

import json
import logging
import urllib.parse

from typing import Dict, Any, Optional

import requests

import config


logger = logging.getLogger(__name__)


class TMDBApiClient:
    """Client for TMDB API interactions with local caching."""

    def __init__(
        self,
        api_key: str = config.TMDB_API_KEY
    ) -> None:

        self.api_key = (
            api_key.strip()
            if api_key
            else ""
        )

        self.base_url = (
            config.TMDB_BASE_URL
            .rstrip("/")
        )

        self.cache_file = (
            config.ASSETS_DIR
            / "tmdb_cache.json"
        )

        self.cache = (
            self._load_cache()
        )


    # =====================================================
    # CACHE
    # =====================================================

    def _load_cache(
        self
    ) -> Dict[str, Dict[str, Any]]:
        """Load TMDB metadata cache."""

        if self.cache_file.exists():

            try:

                with open(
                    self.cache_file,
                    "r",
                    encoding="utf-8"
                ) as f:

                    data = json.load(f)

                    if isinstance(
                        data,
                        dict
                    ):

                        return data

            except Exception as e:

                logger.warning(
                    f"Failed to read TMDB cache: {e}"
                )

        return {}


    def _save_cache(self) -> None:
        """Save TMDB metadata cache."""

        try:

            self.cache_file.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            with open(
                self.cache_file,
                "w",
                encoding="utf-8"
            ) as f:

                json.dump(
                    self.cache,
                    f,
                    ensure_ascii=False,
                    indent=2
                )

        except Exception as e:

            logger.warning(
                f"Failed to save TMDB cache: {e}"
            )


    # =====================================================
    # FALLBACK
    # =====================================================

    def _get_fallback_metadata(
        self,
        title: str,
        release_year: Optional[str] = None
    ) -> Dict[str, Any]:
        """Return safe fallback metadata.

        No poster URL is generated.
        """

        escaped_title = (
            urllib.parse.quote_plus(
                title
            )
        )


        trailer_url = (
            "https://www.youtube.com/results"
            f"?search_query="
            f"{escaped_title}"
            "+official+trailer"
        )


        return {
            "backdrop_url": "",
            "trailer_url": trailer_url,
            "runtime": None,
            "api_source": "fallback"
        }


    # =====================================================
    # SEARCH MOVIE
    # =====================================================

    def _search_movie(
        self,
        title: str,
        release_year: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        """Search TMDB for a movie."""

        search_url = (
            f"{self.base_url}/search/movie"
        )


        params = {
            "api_key": self.api_key,
            "query": title,
            "language": "en-US",
            "include_adult": False
        }


        if release_year:

            params["year"] = release_year


        try:

            response = requests.get(
                search_url,
                params=params,
                timeout=10,
                headers={
                    "User-Agent":
                        "MoodFlixAI/1.0"
                }
            )


            response.raise_for_status()


            data = response.json()


            results = data.get(
                "results",
                []
            )


            if not results:

                logger.warning(
                    f"No TMDB results for '{title}'"
                )

                return None


            title_lower = (
                title
                .strip()
                .lower()
            )


            # Prefer exact title match.
            exact_matches = [

                movie

                for movie in results

                if str(
                    movie.get(
                        "title",
                        ""
                    )
                )
                .strip()
                .lower()
                == title_lower
            ]


            if exact_matches:

                return exact_matches[0]


            return results[0]


        except requests.exceptions.HTTPError as e:

            logger.error(
                f"TMDB HTTP error for "
                f"'{title}': {e}"
            )

            return None


        except requests.exceptions.RequestException as e:

            logger.error(
                f"TMDB connection error for "
                f"'{title}': {e}"
            )

            return None


        except Exception as e:

            logger.error(
                f"TMDB search error for "
                f"'{title}': {e}"
            )

            return None


    # =====================================================
    # MAIN METADATA FUNCTION
    # =====================================================

    def fetch_movie_metadata(
        self,
        title: str,
        release_year: Optional[str] = None
    ) -> Dict[str, Any]:
        """Fetch TMDB runtime, trailer and metadata.

        Poster processing has been removed.
        """

        cache_key = (
            f"{title.lower().strip()}_"
            f"{release_year or ''}"
        )


        # =================================================
        # CACHE
        # =================================================

        if cache_key in self.cache:

            cached_data = (
                self.cache[cache_key]
            )


            # Return cached TMDB data.
            if (
                cached_data.get(
                    "api_source"
                )
                == "tmdb"
            ):

                return cached_data


            # Return fallback when API key
            # is unavailable.
            if (
                not self.api_key
                or self.api_key
                == "your_tmdb_api_key_here"
            ):

                return cached_data


        # =================================================
        # NO API KEY
        # =================================================

        if (
            not self.api_key
            or self.api_key
            == "your_tmdb_api_key_here"
        ):

            logger.warning(
                "TMDB API key is missing. "
                f"Using fallback for '{title}'."
            )


            fallback = (
                self._get_fallback_metadata(
                    title,
                    release_year
                )
            )


            self.cache[cache_key] = (
                fallback
            )


            self._save_cache()


            return fallback


        # =================================================
        # SEARCH TMDB
        # =================================================

        try:

            logger.info(
                f"Searching TMDB: "
                f"{title} "
                f"({release_year or 'N/A'})"
            )


            movie = self._search_movie(
                title,
                release_year
            )


            if not movie:

                fallback = (
                    self._get_fallback_metadata(
                        title,
                        release_year
                    )
                )


                self.cache[cache_key] = (
                    fallback
                )


                self._save_cache()


                return fallback


            movie_id = movie.get(
                "id"
            )


            if not movie_id:

                return (
                    self._get_fallback_metadata(
                        title,
                        release_year
                    )
                )


            # =================================================
            # MOVIE DETAILS
            # =================================================

            details_url = (
                f"{self.base_url}/movie/"
                f"{movie_id}"
            )


            details_response = requests.get(
                details_url,

                params={
                    "api_key": self.api_key,
                    "language": "en-US"
                },

                timeout=10,

                headers={
                    "User-Agent":
                        "MoodFlixAI/1.0"
                }
            )


            details_response.raise_for_status()


            details = (
                details_response.json()
            )


            # =================================================
            # BACKDROP
            # =================================================

            backdrop_path = (
                details.get(
                    "backdrop_path"
                )
            )


            if backdrop_path:

                backdrop_url = (
                    "https://image.tmdb.org/t/p/"
                    f"w1280{backdrop_path}"
                )

            else:

                backdrop_url = ""


            # =================================================
            # TRAILER
            # =================================================

            trailer_url = (
                "https://www.youtube.com/results"
                "?search_query="
                f"{urllib.parse.quote_plus(title)}"
                "+official+trailer"
            )


            try:

                videos_url = (
                    f"{self.base_url}/movie/"
                    f"{movie_id}/videos"
                )


                videos_response = requests.get(
                    videos_url,

                    params={
                        "api_key": self.api_key,
                        "language": "en-US"
                    },

                    timeout=10,

                    headers={
                        "User-Agent":
                            "MoodFlixAI/1.0"
                    }
                )


                videos_response.raise_for_status()


                videos = (
                    videos_response
                    .json()
                    .get(
                        "results",
                        []
                    )
                )


                # Prefer official YouTube trailers.
                for video in videos:

                    if (
                        video.get("site")
                        == "YouTube"

                        and video.get("type")
                        == "Trailer"

                        and video.get("key")
                    ):

                        trailer_url = (
                            "https://www.youtube.com/watch?v="
                            f"{video['key']}"
                        )

                        break


            except Exception as e:

                logger.warning(
                    f"Could not fetch trailer "
                    f"for '{title}': {e}"
                )


            # =================================================
            # FINAL METADATA
            # =================================================

            metadata = {

                "backdrop_url":
                    backdrop_url,

                "trailer_url":
                    trailer_url,

                "runtime":
                    details.get(
                        "runtime"
                    ),

                "api_source":
                    "tmdb"
            }


            # Save cache.
            self.cache[cache_key] = (
                metadata
            )


            self._save_cache()


            logger.info(
                f"TMDB metadata loaded: "
                f"{title}"
            )


            return metadata


        except Exception as e:

            logger.error(
                f"TMDB metadata error "
                f"for '{title}': {e}"
            )


            return (
                self._get_fallback_metadata(
                    title,
                    release_year
                )
            )