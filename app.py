"""Streamlit Application for MoodFlix AI.

MoodFlix AI is an agentic movie recommendation system that:
- Accepts natural-language mood queries
- Uses an AI Agent to interpret mood and intent
- Uses TF-IDF/content similarity for recommendations
- Uses genre, rating and popularity for ranking
- Uses TMDB for runtime, trailer and metadata
- Provides Big Data analytics dashboards
- Supports search history and favorites

Poster/image functionality has intentionally been removed.
"""

import logging

import pandas as pd
import streamlit as st


# =========================================================
# LOGGING
# =========================================================

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("MoodFlixApp")


# =========================================================
# STREAMLIT CONFIG
# =========================================================

st.set_page_config(
    page_title="MoodFlix AI - Agentic Recommendation System",
    page_icon="M",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =========================================================
# IMPORT PROJECT MODULES
# =========================================================

import config

from tools.movie_loader import MovieDatasetLoader
from tools.tmdb_api import TMDBApiClient
from tools.recommender import RecommenderTool
from analytics.analytics_engine import AnalyticsEngine
from agent.agent import MoodFlixAgent


# =========================================================
# PREMIUM DARK THEME
# =========================================================

st.markdown(
    """
    <style>

    /* =====================================================
       GLOBAL
       ===================================================== */

    .stApp {
        background: #0a0e1a;
        color: #e2e8f0;
        font-family:
            'Inter',
            -apple-system,
            BlinkMacSystemFont,
            sans-serif;
    }

    h1, h2, h3, h4, h5, h6 {
        font-family: 'Inter', sans-serif !important;
        font-weight: 700 !important;
        letter-spacing: -0.02em;
    }


    /* =====================================================
       SIDEBAR
       ===================================================== */

    section[data-testid="stSidebar"] {
        background:
            linear-gradient(
                180deg,
                #0f1629 0%,
                #111827 100%
            ) !important;

        border-right:
            1px solid rgba(99, 102, 241, 0.15) !important;
    }

    section[data-testid="stSidebar"] .stMarkdown h2 {
        font-size: 1.3rem !important;
    }


    /* =====================================================
       TABS
       ===================================================== */

    .stTabs [data-baseweb="tab-list"] {
        gap: 4px;
        background: rgba(15, 23, 42, 0.6);
        border-radius: 12px;
        padding: 4px;
        border: 1px solid rgba(99, 102, 241, 0.1);
    }

    .stTabs [data-baseweb="tab"] {
        border-radius: 10px;
        padding: 10px 24px;
        font-family: 'Inter', sans-serif;
        font-weight: 500;
        font-size: 0.9rem;
        transition: all 0.25s ease;
    }

    .stTabs [aria-selected="true"] {
        background:
            linear-gradient(
                135deg,
                #4338ca 0%,
                #6366f1 100%
            ) !important;

        color: #ffffff !important;

        box-shadow:
            0 4px 15px
            rgba(99, 102, 241, 0.3);
    }


    /* =====================================================
       BUTTONS
       ===================================================== */

    .stButton > button {
        font-family: 'Inter', sans-serif !important;
        font-weight: 600 !important;
        border-radius: 10px !important;
        padding: 0.6rem 1.5rem !important;

        transition:
            all 0.3s
            cubic-bezier(0.4, 0, 0.2, 1) !important;

        border:
            1px solid
            rgba(99, 102, 241, 0.3) !important;
    }

    .stButton > button:hover {
        transform: translateY(-1px) !important;

        box-shadow:
            0 6px 20px
            rgba(99, 102, 241, 0.25) !important;

        border-color: #6366f1 !important;
    }

    .stButton > button[kind="primary"],
    div[data-testid="stHorizontalBlock"]
    .stButton > button {
        background:
            linear-gradient(
                135deg,
                #4338ca 0%,
                #6366f1 100%
            ) !important;

        color: #ffffff !important;
    }


    /* =====================================================
       LINK BUTTONS
       ===================================================== */

    .stLinkButton > a {
        font-family: 'Inter', sans-serif !important;
        font-weight: 600 !important;
        border-radius: 10px !important;
        transition: all 0.3s ease !important;
    }


    /* =====================================================
       TEXT INPUT
       ===================================================== */

    .stTextInput > div > div > input {
        font-family: 'Inter', sans-serif !important;

        border-radius: 10px !important;

        border:
            1px solid
            rgba(99, 102, 241, 0.2) !important;

        background:
            rgba(15, 23, 42, 0.8) !important;

        padding: 12px 16px !important;

        font-size: 0.95rem !important;
    }

    .stTextInput > div > div > input:focus {
        border-color: #6366f1 !important;

        box-shadow:
            0 0 0 3px
            rgba(99, 102, 241, 0.15) !important;
    }


    /* =====================================================
       MOVIE CARD
       ===================================================== */

    .movie-card {
        background:
            linear-gradient(
                145deg,
                rgba(30, 41, 59, 0.7) 0%,
                rgba(15, 23, 42, 0.9) 100%
            );

        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);

        border-radius: 16px;

        padding: 24px;

        margin-bottom: 20px;

        border:
            1px solid
            rgba(99, 102, 241, 0.12);

        box-shadow:
            0 4px 24px
            rgba(0, 0, 0, 0.2);

        transition: all 0.35s ease;
    }

    .movie-card:hover {
        transform: translateY(-3px);

        border-color:
            rgba(99, 102, 241, 0.35);

        box-shadow:
            0 12px 40px
            rgba(99, 102, 241, 0.12);
    }


    /* =====================================================
       REASONING BOX
       ===================================================== */

    .reasoning-box {
        background:
            linear-gradient(
                135deg,
                rgba(15, 23, 42, 0.9) 0%,
                rgba(30, 27, 75, 0.4) 100%
            );

        border-left: 3px solid #6366f1;

        padding: 16px 20px;

        margin-bottom: 16px;

        border-radius: 0 10px 10px 0;

        font-family: 'JetBrains Mono', monospace;

        font-size: 0.85em;

        line-height: 1.7;
    }

    .reasoning-box b {
        color: #a5b4fc;
    }


    /* =====================================================
       SUMMARY
       ===================================================== */

    .summary-callout {
        background:
            linear-gradient(
                135deg,
                rgba(30, 27, 75, 0.8) 0%,
                rgba(49, 16, 66, 0.6) 100%
            );

        border:
            1px solid
            rgba(139, 92, 246, 0.25);

        padding: 20px 24px;

        border-radius: 14px;

        font-size: 1.05em;

        margin-bottom: 28px;

        color: #e9d5ff;

        line-height: 1.65;
    }

    .summary-callout .label {
        display: block;

        font-weight: 600;

        font-size: 0.85em;

        text-transform: uppercase;

        letter-spacing: 0.08em;

        color: #a78bfa;

        margin-bottom: 8px;
    }


    /* =====================================================
       BADGES
       ===================================================== */

    .badge {
        display: inline-block;

        padding: 5px 12px;

        border-radius: 20px;

        font-size: 0.75em;

        font-weight: 600;

        margin-right: 6px;

        margin-bottom: 8px;
    }

    .badge-genre {
        background:
            rgba(67, 56, 202, 0.2);

        color: #c7d2fe;

        border:
            1px solid
            rgba(99, 102, 241, 0.3);
    }

    .badge-rating {
        background:
            rgba(180, 83, 9, 0.2);

        color: #fde68a;

        border:
            1px solid
            rgba(217, 119, 6, 0.3);
    }

    .badge-confidence {
        background:
            rgba(5, 150, 105, 0.2);

        color: #a7f3d0;

        border:
            1px solid
            rgba(16, 185, 129, 0.3);
    }


    /* =====================================================
       JUSTIFICATION
       ===================================================== */

    .justification-box {
        border-left: 3px solid #818cf8;

        color: #c7d2fe;

        background:
            linear-gradient(
                135deg,
                rgba(15, 23, 42, 0.8) 0%,
                rgba(49, 46, 129, 0.15) 100%
            );

        padding: 12px 18px;

        margin-top: 16px;

        border-radius: 0 8px 8px 0;

        font-size: 0.92em;

        line-height: 1.6;
    }

    .justification-box .label {
        display: block;

        font-weight: 600;

        font-size: 0.8em;

        text-transform: uppercase;

        letter-spacing: 0.06em;

        color: #818cf8;

        margin-bottom: 4px;
    }


    /* =====================================================
       METRICS
       ===================================================== */

    [data-testid="stMetric"] {
        background:
            rgba(30, 41, 59, 0.5);

        border:
            1px solid
            rgba(99, 102, 241, 0.1);

        border-radius: 12px;

        padding: 12px 16px;
    }


    /* =====================================================
       HEADER
       ===================================================== */

    .app-header {
        text-align: center;

        padding:
            20px 0 10px 0;
    }

    .app-header h1 {
        font-size: 2.8rem !important;

        font-weight: 800 !important;

        background:
            linear-gradient(
                135deg,
                #e0e7ff 0%,
                #a5b4fc 40%,
                #c4b5fd 70%,
                #e9d5ff 100%
            );

        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;

        background-clip: text;

        letter-spacing: -0.03em;

        margin-bottom: 0 !important;
    }

    .app-subtitle {
        text-align: center;

        color: #94a3b8;

        font-size: 1.05rem;

        margin-bottom: 32px;
    }


    /* =====================================================
       SIDEBAR BRAND
       ===================================================== */

    .sidebar-brand {
        text-align: center;

        padding:
            8px 0 4px 0;
    }

    .sidebar-brand h2 {
        font-size: 1.4rem !important;

        background:
            linear-gradient(
                135deg,
                #e0e7ff,
                #a5b4fc
            );

        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;

        background-clip: text;
    }

    .sidebar-brand p {
        color: #64748b;

        font-size: 0.82rem;
    }


    /* =====================================================
       SECTION HEADERS
       ===================================================== */

    .section-header {
        font-size: 1.25rem;

        font-weight: 700;

        color: #e2e8f0;

        margin:
            24px 0 12px 0;

        padding-bottom: 8px;

        border-bottom:
            1px solid
            rgba(99, 102, 241, 0.15);
    }


    /* =====================================================
       DIVIDERS
       ===================================================== */

    hr {
        border-color:
            rgba(99, 102, 241, 0.1) !important;
    }


    /* =====================================================
       BOTTOM PADDING
       ===================================================== */

    .block-container {
        padding-bottom: 2rem !important;
    }


    /* =====================================================
       SIDEBAR HISTORY BUTTONS
       ===================================================== */

    section[data-testid="stSidebar"]
    .stButton > button {
        background: transparent !important;

        border:
            1px solid
            rgba(99, 102, 241, 0.15) !important;

        color: #94a3b8 !important;

        font-size: 0.85rem !important;

        text-align: left !important;

        padding:
            0.4rem 0.8rem !important;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# INITIALIZE APPLICATION
# =========================================================

@st.cache_resource(
    show_spinner=(
        "Initializing AI Agent and loading dataset "
        "(this may take a minute)..."
    )
)
def get_agent_and_engine():
    """Initialize dataset, analytics engine, TMDB client and agent."""

    loader = MovieDatasetLoader()

    movies_df, credits_df = loader.load_data()

    engine = AnalyticsEngine()

    engine.initialize(
        movies_df,
        credits_df
    )

    tmdb_client = TMDBApiClient()

    recommender_tool = RecommenderTool(
        engine,
        tmdb_client
    )

    agent = MoodFlixAgent(
        recommender_tool
    )

    return (
        agent,
        engine,
        tmdb_client
    )


# =========================================================
# LOAD CORE COMPONENTS
# =========================================================

try:

    (
        agent,
        engine,
        tmdb_client
    ) = get_agent_and_engine()

except Exception as e:

    logger.exception(
        "Fatal application startup error"
    )

    st.error(
        f"Fatal Startup Error: {e}"
    )

    st.info(
        "Check your internet connection or "
        "place the dataset in the dataset/ directory."
    )

    st.stop()


# =========================================================
# SESSION STATE
# =========================================================

if "search_history" not in st.session_state:
    st.session_state.search_history = []

if "favorites" not in st.session_state:
    st.session_state.favorites = []

if "last_results" not in st.session_state:
    st.session_state.last_results = None


# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.markdown(
    """
    <div class="sidebar-brand">
        <h2>MoodFlix AI</h2>
        <p>Big Data & AI Agent Recommendation Dashboard</p>
    </div>
    """,
    unsafe_allow_html=True
)

st.sidebar.divider()


# =========================================================
# SIDEBAR - DATASET METRICS
# =========================================================

st.sidebar.subheader(
    "Descriptive Analytics Summary"
)

metrics = engine.get_summary_metrics()

if metrics:

    col1, col2 = st.sidebar.columns(2)

    with col1:

        st.metric(
            label="Total Movies",
            value=f"{metrics['total_movies']:,}"
        )

        st.metric(
            label="Unique Genres",
            value=metrics["genres_count"]
        )

    with col2:

        st.metric(
            label="Avg IMDb Rating",
            value=f"{metrics['average_rating']}/10"
        )

        st.metric(
            label="Unique Languages",
            value=metrics["unique_languages"]
        )

else:

    st.sidebar.warning(
        "Analytics metrics unavailable."
    )


st.sidebar.divider()


# =========================================================
# SIDEBAR - SEARCH HISTORY
# =========================================================

st.sidebar.subheader(
    "Search History"
)

if st.session_state.search_history:

    recent_history = (
        st.session_state.search_history[-5:]
    )

    for i, hist_query in enumerate(
        reversed(recent_history)
    ):

        label = hist_query

        if len(label) > 30:
            label = label[:30] + "..."

        if st.sidebar.button(
            label,
            key=f"history_{i}"
        ):

            st.session_state.selected_history_query = (
                hist_query
            )

            st.rerun()

else:

    st.sidebar.caption(
        "No searches run yet."
    )


st.sidebar.divider()


# =========================================================
# SIDEBAR - FAVORITES
# =========================================================

st.sidebar.subheader(
    "Favorites List"
)

if st.session_state.favorites:

    for fav_index, fav_title in enumerate(
        st.session_state.favorites
    ):

        col_title, col_delete = (
            st.sidebar.columns([4, 1])
        )

        with col_title:

            st.write(
                f"- {fav_title}"
            )

        with col_delete:

            if st.button(
                "×",
                key=f"delete_favorite_{fav_index}"
            ):

                st.session_state.favorites.remove(
                    fav_title
                )

                st.rerun()

else:

    st.sidebar.caption(
        "No movies favorited yet."
    )


# =========================================================
# MAIN HEADER
# =========================================================

st.markdown(
    """
    <div class="app-header">
        <h1>MoodFlix AI</h1>
    </div>

    <p class="app-subtitle">
        Agentic Movie Recommendation System
        powered by Big Data Analytics
    </p>
    """,
    unsafe_allow_html=True
)


# =========================================================
# TABS
# =========================================================

tab_engine, tab_dashboard, tab_insights = st.tabs(
    [
        "Recommendation Engine",
        "Big Data Dashboard",
        "Analytics Insights"
    ]
)


# =========================================================
# TAB 1 - RECOMMENDATION ENGINE
# =========================================================

with tab_engine:

    default_input = ""

    if "selected_history_query" in st.session_state:

        default_input = (
            st.session_state.selected_history_query
        )

        del st.session_state.selected_history_query


    st.markdown(
        """
        <div class="section-header">
            🎭 How are you feeling today?
        </div>
        """,
        unsafe_allow_html=True
    )

    st.caption(
        "Tell the AI Agent about your mood, your day, "
        "or what you feel like watching."
    )


    # -----------------------------------------------------
    # USER INPUT
    # -----------------------------------------------------

    user_query = st.text_input(
        label=(
            "Describe your mood, vibe, "
            "or search preferences:"
        ),

        value=default_input,

        placeholder=(
            "E.g. I had a terrible day after exams "
            "and just want something funny."
        ),

        key="query_input"
    )


    run_clicked = st.button(
        "Generate Recommendations",
        use_container_width=True
    )


    # -----------------------------------------------------
    # RUN AGENT
    # -----------------------------------------------------

    if run_clicked:

        if not user_query.strip():

            st.warning(
                "Please describe your mood or "
                "what you want to watch."
            )

        else:

            if (
                user_query
                not in st.session_state.search_history
            ):

                st.session_state.search_history.append(
                    user_query
                )

            with st.spinner(
                "AI Agent is planning, calling analytics "
                "tools, and ranking results..."
            ):

                try:

                    results = agent.process_query(
                        user_query
                    )

                    st.session_state.last_results = (
                        results
                    )

                except Exception as e:

                    logger.exception(
                        "Recommendation generation failed"
                    )

                    st.error(
                        f"Recommendation Error: {e}"
                    )


    # -----------------------------------------------------
    # DISPLAY RESULTS
    # -----------------------------------------------------

    if st.session_state.last_results:

        res = st.session_state.last_results

        planner_params = res.get(
            "planner_params",
            {}
        )

        overall_summary = res.get(
            "overall_summary",
            ""
        )

        recommendations_df = res.get(
            "recommendations",
            pd.DataFrame()
        )


        # -------------------------------------------------
        # AI REASONING
        # -------------------------------------------------

        st.markdown(
            """
            <div class="section-header">
                🧠 AI Agent Reasoning Panel
            </div>
            """,
            unsafe_allow_html=True
        )

        with st.expander(
            "Show AI Planner Search Design",
            expanded=True
        ):

            genres = planner_params.get(
                "genres",
                []
            )

            if not isinstance(genres, list):
                genres = [str(genres)]

            genre_text = (
                ", ".join(map(str, genres))
                if genres
                else "Any Genre"
            )

            st.markdown(
                f"""
                <div class="reasoning-box">

                <b>Parsed Mood:</b>
                {planner_params.get('mood', 'N/A')}
                <br>

                <b>Mapped Intent:</b>
                {planner_params.get('intent', 'N/A')}
                <br>

                <b>Targeted Genres:</b>
                {genre_text}
                <br>

                <b>Filter Language:</b>
                {planner_params.get('language') or 'Any Language'}
                <br>

                <b>Filter Min Rating:</b>
                {planner_params.get('minimum_rating', 0)}
                <br>

                <b>Planner Rationale:</b>
                {planner_params.get('reason', 'N/A')}

                </div>
                """,
                unsafe_allow_html=True
            )


        # -------------------------------------------------
        # OVERALL SUMMARY
        # -------------------------------------------------

        if overall_summary:

            st.markdown(
                f"""
                <div class="summary-callout">

                    <span class="label">
                        AI Summary Response
                    </span>

                    {overall_summary}

                </div>
                """,
                unsafe_allow_html=True
            )


        # -------------------------------------------------
        # RECOMMENDATIONS
        # -------------------------------------------------

        st.markdown(
            """
            <div class="section-header">
                🎬 Recommendations (Top 10)
            </div>
            """,
            unsafe_allow_html=True
        )


        if recommendations_df is None:

            recommendations_df = pd.DataFrame()


        if recommendations_df.empty:

            st.warning(
                "No movies matched your current "
                "combination of filters. Try decreasing "
                "your minimum rating or broadening "
                "your description."
            )

        else:

            for idx, row in (
                recommendations_df.iterrows()
            ):

                title = str(
                    row.get(
                        "title",
                        "Unknown Movie"
                    )
                )


                # -----------------------------------------
                # GENRE BADGES
                # -----------------------------------------

                parsed_genres = row.get(
                    "parsed_genres",
                    []
                )

                if not isinstance(
                    parsed_genres,
                    list
                ):

                    parsed_genres = []


                badge_html = ""

                for genre in parsed_genres[:3]:

                    badge_html += (
                        "<span class='badge "
                        "badge-genre'>"
                        f"{genre}"
                        "</span>"
                    )


                # -----------------------------------------
                # RATING BADGE
                # -----------------------------------------

                rating = row.get(
                    "vote_average",
                    0
                )

                try:
                    rating = float(rating)
                except Exception:
                    rating = 0


                badge_html += (
                    "<span class='badge "
                    "badge-rating'>"
                    f"{rating:.1f}/10"
                    "</span>"
                )


                # -----------------------------------------
                # CONFIDENCE BADGE
                # -----------------------------------------

                confidence = row.get(
                    "confidence_score",
                    0
                )

                try:
                    confidence = float(confidence)
                except Exception:
                    confidence = 0


                badge_html += (
                    "<span class='badge "
                    "badge-confidence'>"
                    f"Confidence: {confidence:.1f}%"
                    "</span>"
                )


                # -----------------------------------------
                # MOVIE CARD
                # -----------------------------------------

                with st.container():

                    st.markdown(
                        "<div class='movie-card'>",
                        unsafe_allow_html=True
                    )


                    st.markdown(
                        f"""
                        <h2>
                            {title}
                        </h2>
                        """,
                        unsafe_allow_html=True
                    )


                    st.markdown(
                        badge_html,
                        unsafe_allow_html=True
                    )


                    # -------------------------------------
                    # MOVIE INFORMATION
                    # -------------------------------------

                    release_year = row.get(
                        "release_year",
                        "N/A"
                    )

                    runtime = row.get(
                        "runtime_minutes",
                        0
                    )

                    popularity = row.get(
                        "popularity",
                        0
                    )


                    try:
                        runtime_text = (
                            f"{float(runtime):.0f}"
                        )
                    except Exception:
                        runtime_text = str(runtime)


                    try:
                        popularity_text = (
                            f"{float(popularity):.1f}"
                        )
                    except Exception:
                        popularity_text = str(
                            popularity
                        )


                    st.markdown(
                        f"""
                        **Release Year:** {release_year}

                        **Runtime:** {runtime_text} mins

                        **Popularity:** {popularity_text}
                        """,
                    )


                    # -------------------------------------
                    # PLOT
                    # -------------------------------------

                    overview = row.get(
                        "overview",
                        ""
                    )

                    if (
                        overview
                        and not pd.isna(overview)
                    ):

                        st.markdown(
                            "**Plot Synopsis:**"
                        )

                        st.write(
                            str(overview)
                        )


                    # -------------------------------------
                    # WHY RECOMMENDED
                    # -------------------------------------

                    why_recommended = row.get(
                        "why_recommended",
                        ""
                    )

                    if (
                        why_recommended
                        and not pd.isna(
                            why_recommended
                        )
                    ):

                        st.markdown(
                            f"""
                            <div class="justification-box">

                                <span class="label">
                                    Why Recommended
                                </span>

                                {why_recommended}

                            </div>
                            """,
                            unsafe_allow_html=True
                        )


                    # -------------------------------------
                    # ACTION BUTTONS
                    # -------------------------------------

                    col_trailer, col_fav = (
                        st.columns(2)
                    )


                    with col_trailer:

                        trailer_url = row.get(
                            "trailer_url",
                            ""
                        )

                        if (
                            trailer_url
                            and not pd.isna(
                                trailer_url
                            )
                        ):

                            st.link_button(
                                "▶ Watch Trailer",
                                str(trailer_url),
                                use_container_width=True
                            )

                        else:

                            st.button(
                                "Trailer Unavailable",
                                disabled=True,
                                use_container_width=True,
                                key=(
                                    f"no_trailer_"
                                    f"{idx}_{title}"
                                )
                            )


                    with col_fav:

                        if (
                            title
                            in st.session_state.favorites
                        ):

                            if st.button(
                                "Remove Favorite",
                                key=(
                                    f"remove_fav_"
                                    f"{idx}_{title}"
                                ),
                                use_container_width=True
                            ):

                                st.session_state.favorites.remove(
                                    title
                                )

                                st.rerun()

                        else:

                            if st.button(
                                "Add to Favorites",
                                key=(
                                    f"add_fav_"
                                    f"{idx}_{title}"
                                ),
                                use_container_width=True
                            ):

                                st.session_state.favorites.append(
                                    title
                                )

                                st.rerun()


                    st.markdown(
                        "</div>",
                        unsafe_allow_html=True
                    )

                    st.divider()


# =========================================================
# TAB 2 - BIG DATA DASHBOARD
# =========================================================

with tab_dashboard:

    st.markdown(
        """
        <div class="section-header">
            📊 Big Data Analytics Dashboard
        </div>
        """,
        unsafe_allow_html=True
    )

    st.caption(
        "Descriptive analysis of the TMDB 5000 "
        "movies and credits dataset."
    )


    # -----------------------------------------------------
    # GENRE / LANGUAGE
    # -----------------------------------------------------

    row1_col1, row1_col2 = (
        st.columns(2)
    )


    with row1_col1:

        try:

            st.plotly_chart(
                engine.plot_genre_distribution(),
                use_container_width=True
            )

        except Exception as e:

            st.error(
                f"Genre chart error: {e}"
            )


    with row1_col2:

        try:

            st.plotly_chart(
                engine.plot_language_distribution(),
                use_container_width=True
            )

        except Exception as e:

            st.error(
                f"Language chart error: {e}"
            )


    # -----------------------------------------------------
    # RATING / POPULARITY
    # -----------------------------------------------------

    row2_col1, row2_col2 = (
        st.columns(2)
    )


    with row2_col1:

        try:

            st.plotly_chart(
                engine.plot_rating_distribution(),
                use_container_width=True
            )

        except Exception as e:

            st.error(
                f"Rating chart error: {e}"
            )


    with row2_col2:

        try:

            st.plotly_chart(
                engine.plot_popularity_distribution(),
                use_container_width=True
            )

        except Exception as e:

            st.error(
                f"Popularity chart error: {e}"
            )


# =========================================================
# TAB 3 - ANALYTICS INSIGHTS
# =========================================================

with tab_insights:

    st.markdown(
        """
        <div class="section-header">
            📈 Recommendation Analytics Insights
        </div>
        """,
        unsafe_allow_html=True
    )

    st.caption(
        "Detailed inspection of recommendation "
        "scoring and session history."
    )


    # -----------------------------------------------------
    # RECOMMENDATION SCORE COMPONENTS
    # -----------------------------------------------------

    if (
        st.session_state.last_results
        and not st.session_state.last_results[
            "recommendations"
        ].empty
    ):

        st.markdown(
            "#### Recommendation Score Components"
        )

        st.caption(
            "Comparison of similarity, genre, rating "
            "and popularity contributions."
        )

        try:

            st.plotly_chart(
                engine.plot_recommendation_comparison(
                    st.session_state.last_results[
                        "recommendations"
                    ]
                ),
                use_container_width=True
            )

        except Exception as e:

            st.error(
                f"Recommendation analytics error: {e}"
            )

    else:

        st.info(
            "Run a recommendation query in the "
            "Recommendation Engine tab to view "
            "detailed analytics."
        )


    # -----------------------------------------------------
    # SEARCH HISTORY
    # -----------------------------------------------------

    st.markdown(
        "#### Session Query History Logs"
    )


    if st.session_state.search_history:

        history_df = pd.DataFrame(
            {
                "Step Index": range(
                    1,
                    len(
                        st.session_state.search_history
                    ) + 1
                ),

                "User Query":
                    st.session_state.search_history
            }
        )


        st.dataframe(
            history_df.sort_values(
                "Step Index",
                ascending=False
            ),

            use_container_width=True
        )

    else:

        st.caption(
            "No queries run during this session."
        )