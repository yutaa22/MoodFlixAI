"""MoodFlix — a movie recommender you can browse and deploy.

Home is a featured title plus poster rails. Search matches titles and a mood,
Movies filters the catalog, and My List keeps picks for the session.
"""

import html
import logging

import streamlit as st

import config
from agent.planner import MoviePlanner
from analytics.analytics_engine import AnalyticsEngine
from tools.catalog import HOME_GENRES, Catalog
from tools.movie_loader import MovieDatasetLoader
from tools.tmdb_api import TMDBApiClient
from ui_components import (
    CUSTOM_CSS,
    browse_href,
    chips_html,
    detail_html,
    footer_html,
    grid_html,
    hero_html,
    nav_html,
    rail_html,
    sort_chips_html,
    trailer_href,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("MoodFlix")

st.set_page_config(
    page_title="MoodFlix",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed",
)
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading the catalog…")
def load_catalog():
    """Load the movie table once per server process."""
    config.apply_runtime_secrets()
    movies_df, credits_df = MovieDatasetLoader().load_data()
    engine = AnalyticsEngine()
    engine.initialize(movies_df, credits_df)
    return Catalog(engine), TMDBApiClient(), MoviePlanner(), int(len(engine.processed_df))


def query_value(name: str, default: str = "") -> str:
    raw = st.query_params.get(name, default)
    if isinstance(raw, list):
        raw = raw[0] if raw else default
    return str(raw or default)


def remember_art(client: TMDBApiClient, movies):
    """Attach posters already stored in the local TMDB cache. No network."""
    painted = []
    for movie in movies:
        if not movie:
            continue
        item = dict(movie)
        year = str(item["year"]) if item.get("year") else ""
        cache_key = f"{item['title'].lower().strip()}_{year}"
        cached = client.cache.get(cache_key) or {}
        poster = str(cached.get("poster_url") or "")
        backdrop = str(cached.get("backdrop_url") or "")
        if not poster:
            poster = client.get_local_poster_uri(item["title"], year or None)
        item["poster_url"] = poster
        item["backdrop_url"] = backdrop
        trailer = str(cached.get("trailer_url") or "")
        if "youtube.com/watch" in trailer or "youtu.be/" in trailer:
            item["trailer_url"] = trailer
        painted.append(item)
    return painted


def paint_one(client: TMDBApiClient, movie):
    """Paint one title, and fetch its artwork when a TMDB key is configured."""
    if not movie:
        return None
    item = remember_art(client, [movie])[0]
    if item.get("poster_url") or not client._has_valid_key():
        return item
    year = str(item["year"]) if item.get("year") else None
    meta = client.fetch_movie_metadata(item["title"], year)
    item["poster_url"] = str(meta.get("poster_url") or "")
    item["backdrop_url"] = str(meta.get("backdrop_url") or "")
    trailer = str(meta.get("trailer_url") or "")
    if trailer:
        item["trailer_url"] = trailer
    return item


try:
    catalog, tmdb, planner, catalog_size = load_catalog()
except Exception as exc:
    logger.exception("Startup failed")
    st.error(f"Could not load the movie catalog. {exc}")
    st.stop()

if "my_list" not in st.session_state:
    st.session_state.my_list = []

view = query_value("view", "home")
movie_id = query_value("movie")
if movie_id:
    view = "movie"
elif view not in {"home", "browse", "search", "list"}:
    view = "home"

active_nav = {"browse": "browse", "list": "list"}.get(view, "home")
st.markdown(nav_html(active_nav), unsafe_allow_html=True)

search_default = query_value("q") if view == "search" else ""
with st.form("search", border=False):
    search_col, button_col = st.columns([8, 1.2])
    with search_col:
        typed = st.text_input(
            "Search",
            value=search_default,
            placeholder="Search a title or describe a mood — funny, tense, cozy…",
            label_visibility="collapsed",
        )
    with button_col:
        submitted = st.form_submit_button("Search", use_container_width=True)

if submitted and typed.strip():
    st.query_params.clear()
    st.query_params["view"] = "search"
    st.query_params["q"] = typed.strip()
    st.rerun()


def show_footer():
    st.markdown(footer_html(catalog_size), unsafe_allow_html=True)


if view == "home":
    featured = paint_one(tmdb, catalog.featured())
    st.markdown(hero_html(featured), unsafe_allow_html=True)
    blocks = [
        ("Top rated", catalog.top_rated(), browse_href(sort="rating")),
        ("Popular now", catalog.popular(), browse_href(sort="popular")),
    ]
    for genre in HOME_GENRES:
        blocks.append((genre, catalog.by_genre(genre), browse_href(genre=genre)))
    html_rows = []
    for title, movies, href in blocks:
        html_rows.append(rail_html(title, remember_art(tmdb, movies), href))
    st.markdown("".join(html_rows), unsafe_allow_html=True)
    show_footer()

elif view == "browse":
    genre = query_value("genre")
    sort = query_value("sort", "rating")
    if sort not in {"rating", "popular", "newest"}:
        sort = "rating"
    try:
        page = max(1, int(query_value("page", "1")))
    except ValueError:
        page = 1
    st.markdown(
        f'<div class="page-head"><h2>{genre or "Movies"}</h2></div>',
        unsafe_allow_html=True,
    )
    st.markdown(sort_chips_html(sort, genre), unsafe_allow_html=True)
    st.markdown(chips_html(catalog.genres(), genre, sort), unsafe_allow_html=True)
    movies, total = catalog.browse(genre=genre, sort=sort, page=page, page_size=24)
    if not movies:
        st.markdown('<div class="empty">Nothing in this shelf yet.</div>', unsafe_allow_html=True)
    else:
        st.markdown(grid_html(remember_art(tmdb, movies)), unsafe_allow_html=True)
        pages = max(1, (total + 23) // 24)
        prev_link = browse_href(genre, sort, page - 1) if page > 1 else ""
        next_link = browse_href(genre, sort, page + 1) if page < pages else ""
        prev_html = f'<a href="{html.escape(prev_link, quote=True)}">Previous</a>' if prev_link else "<span></span>"
        next_html = f'<a href="{html.escape(next_link, quote=True)}">Next</a>' if next_link else "<span></span>"
        st.markdown(
            f'<div class="pager">{prev_html}<span>{page} / {pages}</span>{next_html}</div>',
            unsafe_allow_html=True,
        )
    show_footer()

elif view == "search":
    text = query_value("q").strip()
    st.markdown(f'<div class="page-head"><h2>Results</h2></div>', unsafe_allow_html=True)
    if not text:
        st.markdown(
            '<div class="empty">Search a title, or tell MoodFlix what you feel like watching.</div>',
            unsafe_allow_html=True,
        )
    else:
        titles = remember_art(tmdb, catalog.search_titles(text))
        plan = planner._heuristic_parse(text)
        picks = remember_art(tmdb, catalog.recommend(plan, text, limit=12))
        if titles:
            st.markdown(rail_html("Matching titles", titles), unsafe_allow_html=True)
        mood = str(plan.get("mood") or "").strip()
        genres = plan.get("genres") if isinstance(plan.get("genres"), list) else []
        genre_text = ", ".join(str(item) for item in genres[:3])
        blurb = f"Picked for a {mood} mood"
        if genre_text:
            blurb += f" · {genre_text}"
        if picks:
            st.markdown(f'<p class="lede">{html.escape(blurb)}</p>', unsafe_allow_html=True)
            st.markdown(rail_html("Recommended for you", picks), unsafe_allow_html=True)
        elif not titles:
            st.markdown(
                '<div class="empty">No close title or mood match. Try a genre, a feeling, or a shorter title.</div>',
                unsafe_allow_html=True,
            )
    show_footer()

elif view == "movie":
    try:
        selected_id = int(movie_id)
    except ValueError:
        selected_id = -1
    movie = paint_one(tmdb, catalog.by_id(selected_id))
    if not movie:
        st.markdown('<div class="empty">That title is not in the catalog.</div>', unsafe_allow_html=True)
        st.markdown('<a class="cta ghost" href="?">Back home</a>', unsafe_allow_html=True)
    else:
        st.markdown(detail_html(movie), unsafe_allow_html=True)
        saved = movie["id"] in st.session_state.my_list
        trailer_col, list_col, _rest = st.columns([1.3, 1.3, 3])
        with trailer_col:
            st.link_button("Watch trailer", trailer_href(movie), use_container_width=True)
        with list_col:
            if saved:
                if st.button("Remove from list", use_container_width=True):
                    st.session_state.my_list = [
                        item for item in st.session_state.my_list if item != movie["id"]
                    ]
                    st.rerun()
            elif st.button("Add to My List", use_container_width=True):
                st.session_state.my_list.append(movie["id"])
                st.rerun()
        similar = remember_art(tmdb, catalog.similar(movie["title"]))
        if similar:
            st.markdown(rail_html("More like this", similar), unsafe_allow_html=True)
    show_footer()

else:
    saved = remember_art(tmdb, catalog.by_ids(st.session_state.my_list))
    st.markdown('<div class="page-head"><h2>My List</h2></div>', unsafe_allow_html=True)
    if not saved:
        st.markdown(
            '<div class="empty">Your list is empty. Open a movie and save it for this session.</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(grid_html(saved), unsafe_allow_html=True)
    show_footer()
