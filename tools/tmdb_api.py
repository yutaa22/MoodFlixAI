"""TMDB API integration client for MoodFlix AI.

Fetches movie runtime, official YouTube trailer links, poster art, and backdrop art
with thread-safe local JSON caching and local disk poster asset lookup.
"""

import base64
from concurrent.futures import ThreadPoolExecutor
import json
import logging
from pathlib import Path
import re
import threading
import urllib.parse
from typing import Any, Dict, List, Optional, Tuple
import requests

import config

logger = logging.getLogger(__name__)


def _slugify_title(title: str) -> str:
    """Create a filename slug matching existing assets/posters convention."""
    return re.sub(r"[^a-z0-9]", "_", title.strip().lower())


class TMDBApiClient:
    """Thread-safe client for TMDB API interactions with local caching."""

    def __init__(self, api_key: str = config.TMDB_API_KEY) -> None:
        self.api_key = api_key.strip() if api_key else ""
        self.base_url = config.TMDB_BASE_URL.rstrip("/")
        self.cache_file = config.ASSETS_DIR / "tmdb_cache.json"
        self.posters_dir = config.ASSETS_DIR / "posters"
        self._lock = threading.Lock()
        self.cache: Dict[str, Dict[str, Any]] = self._load_cache()
        self._b64_cache: Dict[str, str] = {}

    def _has_valid_key(self) -> bool:
        return bool(self.api_key and self.api_key != "your_tmdb_api_key_here")

    def _load_cache(self) -> Dict[str, Dict[str, Any]]:
        """Load TMDB metadata cache from disk."""
        if self.cache_file.exists():
            try:
                with open(self.cache_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if isinstance(data, dict):
                        return data
            except Exception as exc:
                logger.warning("Failed to read TMDB cache: %s", exc)
        return {}

    def _save_cache(self) -> None:
        """Persist TMDB metadata cache to disk safely."""
        with self._lock:
            try:
                self.cache_file.parent.mkdir(parents=True, exist_ok=True)
                with open(self.cache_file, "w", encoding="utf-8") as f:
                    json.dump(self.cache, f, ensure_ascii=False, indent=2)
            except Exception as exc:
                logger.warning("Failed to save TMDB cache: %s", exc)

    def _file_to_data_uri(self, path: Path) -> str:
        """Read a verified local image file into a base64 data URI."""
        key = str(path)
        if key in self._b64_cache:
            return self._b64_cache[key]
        try:
            raw = path.read_bytes()
            # Reject HTML error pages / corrupt placeholders saved with .jpg extension
            if raw.startswith(b"\xff\xd8\xff"):
                mime = "image/jpeg"
            elif raw.startswith(b"\x89PNG\r\n\x1a\n"):
                mime = "image/png"
            elif raw.startswith(b"RIFF") and b"WEBP" in raw[:16]:
                mime = "image/webp"
            else:
                return ""
            encoded = base64.b64encode(raw).decode("ascii")
            uri = f"data:{mime};base64,{encoded}"
            self._b64_cache[key] = uri
            return uri
        except Exception:
            return ""

    def get_local_poster_uri(self, title: str, release_year: Optional[str] = None) -> str:
        """Return a data URI if a matching poster exists in assets/posters."""
        if not self.posters_dir.exists():
            return ""
        slug = _slugify_title(title)
        candidates: List[Path] = []
        if release_year and str(release_year).isdigit():
            candidates.append(self.posters_dir / f"{slug}_{release_year}.jpg")
        candidates.extend(sorted(self.posters_dir.glob(f"{slug}_[0-9][0-9][0-9][0-9].jpg")))
        for path in candidates:
            if path.is_file():
                uri = self._file_to_data_uri(path)
                if uri:
                    return uri
        return ""

    def _get_fallback_metadata(
        self,
        title: str,
        release_year: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Return safe fallback metadata with YouTube trailer search URL."""
        escaped_title = urllib.parse.quote_plus(
            f"{title} {release_year}".strip() if release_year else title
        )
        trailer_url = f"https://www.youtube.com/results?search_query={escaped_title}+official+trailer"
        return {
            "poster_url": "",
            "backdrop_url": "",
            "trailer_url": trailer_url,
            "runtime": None,
            "api_source": "fallback",
        }

    def _search_movie(
        self,
        title: str,
        release_year: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Search TMDB for a movie by title and optional year."""
        params: Dict[str, Any] = {
            "api_key": self.api_key,
            "query": title,
            "language": "en-US",
            "include_adult": False,
        }
        if release_year:
            params["year"] = release_year

        try:
            response = requests.get(
                f"{self.base_url}/search/movie",
                params=params,
                timeout=5,
                headers={"User-Agent": "MoodFlixAI/2.0"},
            )
            response.raise_for_status()
            results = response.json().get("results", [])
            if not results:
                return None

            title_lower = title.strip().lower()
            exact_matches = [
                m for m in results if str(m.get("title", "")).strip().lower() == title_lower
            ]
            return exact_matches[0] if exact_matches else results[0]
        except Exception as exc:
            logger.debug("TMDB search error for '%s': %s", title, exc)
            return None

    def fetch_movie_metadata(
        self,
        title: str,
        release_year: Optional[str] = None,
        persist_cache: bool = True,
    ) -> Dict[str, Any]:
        """Fetch TMDB poster, backdrop, runtime, and YouTube trailer for a movie."""
        cache_key = f"{title.lower().strip()}_{release_year or ''}"
        local_poster_uri = self.get_local_poster_uri(title, release_year)

        with self._lock:
            cached = self.cache.get(cache_key)
        if cached and (cached.get("api_source") == "tmdb" or not self._has_valid_key()):
            result = dict(cached)
            if local_poster_uri:
                result["local_poster_uri"] = local_poster_uri
            return result

        if not self._has_valid_key():
            fallback = self._get_fallback_metadata(title, release_year)
            with self._lock:
                self.cache[cache_key] = fallback
            if persist_cache:
                self._save_cache()
            if local_poster_uri:
                fallback["local_poster_uri"] = local_poster_uri
            return fallback

        try:
            movie = self._search_movie(title, release_year)
            if not movie or not movie.get("id"):
                fallback = self._get_fallback_metadata(title, release_year)
                with self._lock:
                    self.cache[cache_key] = fallback
                if persist_cache:
                    self._save_cache()
                if local_poster_uri:
                    fallback["local_poster_uri"] = local_poster_uri
                return fallback

            movie_id = movie["id"]
            details_resp = requests.get(
                f"{self.base_url}/movie/{movie_id}",
                params={"api_key": self.api_key, "language": "en-US"},
                timeout=5,
                headers={"User-Agent": "MoodFlixAI/2.0"},
            )
            details_resp.raise_for_status()
            details = details_resp.json()

            poster_path = details.get("poster_path") or movie.get("poster_path")
            backdrop_path = details.get("backdrop_path") or movie.get("backdrop_path")
            poster_url = f"{config.TMDB_IMAGE_BASE_URL}{poster_path}" if poster_path else ""
            backdrop_url = f"https://image.tmdb.org/t/p/w1280{backdrop_path}" if backdrop_path else ""

            trailer_url = self._get_fallback_metadata(title, release_year)["trailer_url"]
            try:
                videos_resp = requests.get(
                    f"{self.base_url}/movie/{movie_id}/videos",
                    params={"api_key": self.api_key, "language": "en-US"},
                    timeout=5,
                    headers={"User-Agent": "MoodFlixAI/2.0"},
                )
                videos_resp.raise_for_status()
                videos = videos_resp.json().get("results", [])
                # Prefer official trailers, then any YouTube trailer/teaser
                yt_videos = [v for v in videos if v.get("site") == "YouTube" and v.get("key")]
                trailers = [v for v in yt_videos if v.get("type") == "Trailer"]
                chosen = trailers[0] if trailers else (yt_videos[0] if yt_videos else None)
                if chosen:
                    trailer_url = f"https://www.youtube.com/watch?v={chosen['key']}"
            except Exception as exc:
                logger.debug("Trailer fetch skipped for '%s': %s", title, exc)

            metadata = {
                "poster_url": poster_url,
                "backdrop_url": backdrop_url,
                "trailer_url": trailer_url,
                "runtime": details.get("runtime"),
                "api_source": "tmdb",
            }
            with self._lock:
                self.cache[cache_key] = metadata
            if persist_cache:
                self._save_cache()

            result = dict(metadata)
            if local_poster_uri:
                result["local_poster_uri"] = local_poster_uri
            return result

        except Exception as exc:
            logger.warning("TMDB enrichment fallback for '%s': %s", title, exc)
            fallback = self._get_fallback_metadata(title, release_year)
            if local_poster_uri:
                fallback["local_poster_uri"] = local_poster_uri
            return fallback

    def _cached_artwork(self, movie_id: int) -> Optional[Dict[str, Any]]:
        cached = self.cache.get(f"id:{int(movie_id)}")
        if isinstance(cached, dict) and cached.get("api_source") == "tmdb":
            return cached
        return None

    def missing_artwork_ids(self, movies: List[Dict[str, Any]]) -> List[int]:
        """Ids on this page that do not yet have a cached TMDB poster lookup."""
        missing: List[int] = []
        seen: set[int] = set()
        for movie in movies:
            try:
                movie_id = int(movie.get("id"))
            except (TypeError, ValueError):
                continue
            if movie_id in seen:
                continue
            seen.add(movie_id)
            if self._cached_artwork(movie_id) is None:
                missing.append(movie_id)
        return missing

    def ensure_artwork(
        self,
        movies: List[Dict[str, Any]],
        max_workers: int = 8,
    ) -> Dict[int, Dict[str, Any]]:
        """Resolve poster and backdrop URLs for known TMDB ids, using the disk cache."""
        resolved: Dict[int, Dict[str, Any]] = {}
        missing = self.missing_artwork_ids(movies)
        for movie in movies:
            try:
                movie_id = int(movie.get("id"))
            except (TypeError, ValueError):
                continue
            cached = self._cached_artwork(movie_id)
            if cached is not None:
                resolved[movie_id] = cached

        if not missing or not self._has_valid_key():
            return resolved

        def fetch_one(movie_id: int) -> Tuple[int, Dict[str, Any]]:
            try:
                response = requests.get(
                    f"{self.base_url}/movie/{movie_id}",
                    params={"api_key": self.api_key, "language": "en-US"},
                    timeout=8,
                    headers={"User-Agent": "MoodFlix/1.0"},
                )
                if response.status_code == 429:
                    response = requests.get(
                        f"{self.base_url}/movie/{movie_id}",
                        params={"api_key": self.api_key, "language": "en-US"},
                        timeout=8,
                        headers={"User-Agent": "MoodFlix/1.0"},
                    )
                if response.status_code == 404:
                    return movie_id, {
                        "poster_url": "",
                        "backdrop_url": "",
                        "api_source": "tmdb",
                    }
                response.raise_for_status()
                details = response.json()
                poster_path = details.get("poster_path") or ""
                backdrop_path = details.get("backdrop_path") or ""
                return movie_id, {
                    "poster_url": f"https://image.tmdb.org/t/p/w342{poster_path}" if poster_path else "",
                    "backdrop_url": f"https://image.tmdb.org/t/p/w780{backdrop_path}" if backdrop_path else "",
                    "api_source": "tmdb",
                }
            except Exception as exc:
                logger.warning("Poster lookup failed for movie %s: %s", movie_id, exc.__class__.__name__)
                return movie_id, {}

        with ThreadPoolExecutor(max_workers=min(max_workers, len(missing))) as executor:
            for movie_id, meta in executor.map(fetch_one, missing):
                if meta.get("api_source") == "tmdb":
                    with self._lock:
                        self.cache[f"id:{movie_id}"] = meta
                    resolved[movie_id] = meta

        self._save_cache()
        return resolved

    def fetch_batch_metadata(
        self,
        items: List[Tuple[str, Optional[str]]],
        max_workers: int = 6,
    ) -> Dict[Tuple[str, Optional[str]], Dict[str, Any]]:
        """Enrich multiple `(title, release_year)` tuples concurrently and save cache once."""
        if not items:
            return {}

        results: Dict[Tuple[str, Optional[str]], Dict[str, Any]] = {}
        with ThreadPoolExecutor(max_workers=min(max_workers, len(items))) as executor:
            future_map = {
                executor.submit(self.fetch_movie_metadata, title, year, False): (title, year)
                for title, year in items
            }
            for future, key in future_map.items():
                try:
                    results[key] = future.result(timeout=12)
                except Exception:
                    results[key] = self._get_fallback_metadata(key[0], key[1])

        self._save_cache()
        return results
