"""Streaming-catalog markup for MoodFlix.

Layouts follow a dark browse experience: full-bleed feature, horizontal
poster rails, and a poster grid. Every movie opens through a query-param link
so the page works without custom Streamlit components.
"""

from __future__ import annotations

import html
import urllib.parse
from typing import Any, Dict, List, Optional, Sequence

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Outfit:wght@500;600;700;800&display=swap');

:root {
    --bg: #070708;
    --panel: #101114;
    --line: rgba(255,255,255,0.08);
    --text: #f5f5f6;
    --muted: #a1a1aa;
    --dim: #71717a;
    --gold: #f5c451;
}

#MainMenu, footer, header, [data-testid="stHeader"],
[data-testid="stToolbar"], [data-testid="stDecoration"],
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] {
    display: none !important;
}

.stApp {
    background:
        radial-gradient(900px 420px at 80% -10%, rgba(255,255,255,0.05), transparent 55%),
        var(--bg);
    color: var(--text);
    font-family: Inter, -apple-system, BlinkMacSystemFont, sans-serif;
}

.block-container {
    max-width: 1280px !important;
    padding-top: 0.85rem !important;
    padding-bottom: 3rem !important;
}

h1, h2, h3 { font-family: Outfit, Inter, sans-serif !important; letter-spacing: -0.03em; }

a { color: inherit; }

.brand-row, .nav-links { display: flex; align-items: center; gap: 22px; }
.wordmark {
    font-family: Outfit, Inter, sans-serif;
    font-weight: 800;
    font-size: 1.35rem;
    letter-spacing: 0.14em;
    text-decoration: none;
    color: #fff;
}
.wordmark span { color: var(--gold); }
.nav-links a {
    text-decoration: none;
    color: var(--muted);
    font-size: 0.92rem;
    font-weight: 600;
}
.nav-links a.active, .nav-links a:hover { color: #fff; }

div[data-testid="stForm"] {
    border: 0;
    padding: 0;
    background: transparent;
}
div[data-testid="stForm"] [data-testid="stHorizontalBlock"] { align-items: center; }
.stTextInput input {
    background: #141418 !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    border-radius: 999px !important;
    color: #fff !important;
    padding: 0.72rem 1rem !important;
    font-size: 0.95rem !important;
}
.stTextInput input:focus {
    border-color: rgba(245, 196, 81, 0.7) !important;
    box-shadow: 0 0 0 3px rgba(245, 196, 81, 0.15) !important;
}
.stTextInput input::placeholder { color: #71717a !important; }

.stButton > button, .stLinkButton > a, .stFormSubmitButton > button {
    border-radius: 999px !important;
    font-weight: 650 !important;
    border: 1px solid rgba(255,255,255,0.14) !important;
    background: #fff !important;
    color: #09090b !important;
}
.stButton > button[kind="secondary"], .stLinkButton > a {
    background: rgba(255,255,255,0.06) !important;
    color: #fff !important;
}
.stButton > button:hover, .stFormSubmitButton > button:hover, .stLinkButton > a:hover {
    border-color: #fff !important;
    transform: translateY(-1px);
}

.hero {
    position: relative;
    min-height: 520px;
    border-radius: 18px;
    overflow: hidden;
    margin: 8px 0 28px 0;
    background: #121216 center/cover no-repeat;
    box-shadow: 0 24px 60px rgba(0,0,0,0.35);
}
.hero-shade {
    position: absolute;
    inset: 0;
    background:
        linear-gradient(90deg, rgba(7,7,8,0.94) 0%, rgba(7,7,8,0.72) 34%, rgba(7,7,8,0.18) 68%, rgba(7,7,8,0.45) 100%),
        linear-gradient(180deg, rgba(7,7,8,0.05) 40%, rgba(7,7,8,0.72) 100%);
}
.hero-copy {
    position: relative;
    z-index: 1;
    max-width: 640px;
    padding: 54px 48px 42px;
}
.kicker {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    color: var(--gold);
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    margin-bottom: 12px;
}
.hero h1 {
    margin: 0 0 12px 0;
    font-size: clamp(2.4rem, 5vw, 4.3rem);
    line-height: 0.95;
    font-weight: 800;
    color: #fff;
}
.meta {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
    color: #e4e4e7;
    font-size: 0.92rem;
    margin-bottom: 14px;
}
.score-pill, .chip, .meta-pill {
    display: inline-flex;
    align-items: center;
    border-radius: 999px;
    padding: 3px 9px;
    font-weight: 700;
    font-size: 0.78rem;
}
.score-pill {
    background: var(--gold);
    color: #1a1303;
}
.meta-pill {
    background: rgba(255,255,255,0.08);
    color: #e4e4e7;
    font-weight: 600;
}
.hero p.synopsis, .detail-copy p {
    color: #d4d4d8;
    font-size: 1.02rem;
    line-height: 1.55;
    margin: 0 0 18px 0;
}
.cta-row { display: flex; flex-wrap: wrap; gap: 10px; }
.cta {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    text-decoration: none;
    border-radius: 999px;
    padding: 10px 16px;
    font-weight: 700;
    font-size: 0.92rem;
}
.cta.primary { background: #fff; color: #09090b; }
.cta.ghost { background: rgba(255,255,255,0.1); color: #fff; border: 1px solid rgba(255,255,255,0.16); }
.cta:hover { filter: brightness(1.06); }

.row-head, .page-head {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 12px;
    margin: 8px 2px 12px;
}
.row-head h2, .page-head h2 {
    margin: 0;
    font-size: 1.35rem;
    font-weight: 700;
    color: #fff;
}
.row-head a, .pager a {
    color: var(--muted);
    text-decoration: none;
    font-size: 0.86rem;
    font-weight: 600;
}
.row-head a:hover, .pager a:hover { color: #fff; }
.lede {
    color: var(--muted);
    margin: -4px 2px 14px;
    font-size: 0.95rem;
}

.rail {
    display: flex;
    gap: 14px;
    overflow-x: auto;
    padding: 2px 2px 16px;
    scroll-snap-type: x mandatory;
    scrollbar-width: thin;
    scrollbar-color: #3f3f46 transparent;
}
.grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(158px, 1fr));
    gap: 16px 14px;
    margin-bottom: 18px;
}
.tile {
    flex: 0 0 158px;
    scroll-snap-align: start;
    text-decoration: none;
    color: inherit;
    min-width: 0;
}
.grid .tile { flex: none; width: auto; }
.poster {
    position: relative;
    aspect-ratio: 2 / 3;
    border-radius: 12px;
    overflow: hidden;
    background: #18181b;
    box-shadow: 0 10px 24px rgba(0,0,0,0.28);
}
.poster img {
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
    transition: transform 0.35s ease;
}
.tile:hover .poster img, .tile:hover .poster-fallback { transform: scale(1.045); }
.poster-fallback {
    height: 100%;
    display: flex;
    flex-direction: column;
    justify-content: flex-end;
    padding: 12px;
    box-sizing: border-box;
    transition: transform 0.35s ease;
}
.poster-fallback small {
    color: rgba(255,255,255,0.72);
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}
.poster-fallback strong {
    color: #fff;
    font-family: Outfit, Inter, sans-serif;
    font-size: 1rem;
    line-height: 1.2;
    margin-top: 8px;
}
.badge-score {
    position: absolute;
    top: 8px;
    left: 8px;
    background: rgba(0,0,0,0.72);
    color: var(--gold);
    border-radius: 8px;
    padding: 3px 7px;
    font-size: 0.75rem;
    font-weight: 800;
    backdrop-filter: blur(6px);
}
.tile-title {
    margin-top: 8px;
    font-size: 0.9rem;
    font-weight: 650;
    color: #f4f4f5;
    line-height: 1.3;
    display: -webkit-box;
    -webkit-line-clamp: 2;
    -webkit-box-orient: vertical;
    overflow: hidden;
    min-height: 2.3em;
}
.tile-sub { color: var(--dim); font-size: 0.78rem; margin-top: 2px; }

.chips { display: flex; flex-wrap: wrap; gap: 8px; margin: 0 0 18px; }
.chips a {
    text-decoration: none;
    color: #e4e4e7;
    background: rgba(255,255,255,0.05);
    border: 1px solid var(--line);
    border-radius: 999px;
    padding: 7px 12px;
    font-size: 0.82rem;
    font-weight: 600;
}
.chips a.active, .chips a:hover {
    background: #fff;
    color: #09090b;
    border-color: #fff;
}

.detail {
    display: grid;
    grid-template-columns: 220px 1fr;
    gap: 28px;
    margin: 8px 0 12px;
}
.detail-poster { width: 220px; }
.detail-poster .tile { width: 100%; flex: none; }
.detail-poster .tile-title, .detail-poster .tile-sub { display: none; }
.detail h1 { margin: 0 0 8px; font-size: clamp(2rem, 4vw, 3.2rem); line-height: 1; }
.tagline { color: #d6d3d1; font-style: italic; margin: 0 0 12px; }
.credits { color: var(--muted); font-size: 0.92rem; margin: 0 0 8px; }
.credits strong { color: #e4e4e7; font-weight: 650; }
.pager { display: flex; justify-content: space-between; margin: 8px 0 20px; }
.empty {
    border: 1px dashed rgba(255,255,255,0.14);
    border-radius: 16px;
    padding: 28px;
    color: var(--muted);
    margin-bottom: 20px;
}
.site-footer {
    margin-top: 28px;
    padding-top: 16px;
    border-top: 1px solid var(--line);
    color: var(--dim);
    font-size: 0.8rem;
}

@media (max-width: 800px) {
    .hero { min-height: 440px; }
    .hero-copy { padding: 32px 22px 28px; }
    .detail { grid-template-columns: 1fr; }
    .detail-poster { width: 150px; }
}
</style>
"""

_GRADIENTS = {
    "Science Fiction": "linear-gradient(160deg,#1e1b4b,#0f172a 55%,#0c4a6e)",
    "Comedy": "linear-gradient(160deg,#422006,#1e1b4b 60%,#111827)",
    "Action": "linear-gradient(160deg,#450a0a,#1e293b 62%,#0f172a)",
    "Adventure": "linear-gradient(160deg,#064e3b,#1e293b 60%,#0f172a)",
    "Thriller": "linear-gradient(160deg,#18181b,#3f0d1e 55%,#09090b)",
    "Horror": "linear-gradient(160deg,#3b0712,#09090b 70%,#111827)",
    "Romance": "linear-gradient(160deg,#500724,#312e81 62%,#0f172a)",
    "Animation": "linear-gradient(160deg,#3b0764,#1d4ed8 55%,#0f172a)",
    "Family": "linear-gradient(160deg,#0f766e,#3730a3 60%,#0f172a)",
    "Mystery": "linear-gradient(160deg,#1e1b4b,#312e81 50%,#09090b)",
    "Drama": "linear-gradient(160deg,#1e293b,#312e81 55%,#09090b)",
    "Crime": "linear-gradient(160deg,#27272a,#1e293b 55%,#09090b)",
    "Fantasy": "linear-gradient(160deg,#4c1d95,#1e1b4b 55%,#0f172a)",
}


def clean_html(raw: str) -> str:
    return "\n".join(line.lstrip() for line in raw.splitlines()).strip()


def format_runtime(minutes: Any) -> str:
    try:
        mins = int(round(float(minutes)))
    except (TypeError, ValueError):
        return ""
    if mins <= 0:
        return ""
    hours, rem = divmod(mins, 60)
    if hours <= 0:
        return f"{rem}m"
    return f"{hours}h {rem:02d}m"


def movie_href(movie_id: int) -> str:
    return f"?movie={int(movie_id)}"


def browse_href(genre: str = "", sort: str = "rating", page: int = 1) -> str:
    params = {"view": "browse", "sort": sort or "rating"}
    if genre:
        params["genre"] = genre
    if page > 1:
        params["page"] = str(page)
    return "?" + urllib.parse.urlencode(params)


def trailer_href(movie: Dict[str, Any]) -> str:
    direct = str(movie.get("trailer_url") or "")
    if "youtube.com/watch" in direct or "youtu.be/" in direct:
        return direct
    title = str(movie.get("title") or "movie")
    year = movie.get("year") or ""
    query = urllib.parse.quote_plus(f"{title} {year} official trailer".strip())
    return f"https://www.youtube.com/results?search_query={query}"


def _gradient(movie: Dict[str, Any]) -> str:
    genres = movie.get("genres") if isinstance(movie.get("genres"), list) else []
    primary = str(genres[0]) if genres else str(movie.get("primary_genre") or "Drama")
    return _GRADIENTS.get(primary, "linear-gradient(160deg,#1e1b4b,#1e293b 55%,#09090b)")


def _clip(text: str, limit: int) -> str:
    clean = " ".join(str(text or "").split())
    if len(clean) <= limit:
        return clean
    return clean[: limit - 1].rstrip() + "…"


def poster_html(movie: Dict[str, Any]) -> str:
    title = html.escape(str(movie.get("title") or "Untitled"))
    year = movie.get("year") or ""
    rating = float(movie.get("rating") or 0)
    genres = movie.get("genres") if isinstance(movie.get("genres"), list) else []
    genre = html.escape(str(genres[0]) if genres else "Film")
    poster = str(movie.get("poster_url") or "").strip()
    gradient = _gradient(movie)
    if poster:
        safe_src = html.escape(poster, quote=True)
        art = (
            f'<img src="{safe_src}" alt="{title}" loading="lazy" '
            f"onerror=\"this.style.display='none'; this.nextElementSibling.style.display='flex';\">"
            f'<div class="poster-fallback" style="display:none; background:{gradient};">'
            f"<small>{genre}</small><strong>{title}</strong></div>"
        )
    else:
        art = (
            f'<div class="poster-fallback" style="background:{gradient};">'
            f"<small>{genre}</small><strong>{title}</strong></div>"
        )
    score = f"{rating:.1f}" if rating else "–"
    sub = html.escape(str(year) if year else genre)
    return clean_html(
        f"""
<a class="tile" href="{movie_href(int(movie['id']))}" target="_self">
  <div class="poster">
    <span class="badge-score">{score}</span>
    {art}
  </div>
  <div class="tile-title">{title}</div>
  <div class="tile-sub">{sub}</div>
</a>
"""
    )


def rail_html(title: str, movies: Sequence[Dict[str, Any]], see_all: Optional[str] = None) -> str:
    if not movies:
        return ""
    link = f'<a href="{html.escape(see_all, quote=True)}" target="_self">See all</a>' if see_all else ""
    cards = "".join(poster_html(movie) for movie in movies)
    return clean_html(
        f"""
<div class="row-head"><h2>{html.escape(title)}</h2>{link}</div>
<div class="rail">{cards}</div>
"""
    )


def grid_html(movies: Sequence[Dict[str, Any]]) -> str:
    cards = "".join(poster_html(movie) for movie in movies)
    return f'<div class="grid">{cards}</div>'


def nav_html(active: str) -> str:
    items = [("home", "Home", "?"), ("browse", "Movies", browse_href()), ("list", "My List", "?view=list")]
    links = []
    for key, label, href in items:
        cls = "active" if key == active else ""
        links.append(f'<a class="{cls}" href="{href}" target="_self">{label}</a>')
    return clean_html(
        f"""
<div class="brand-row">
  <a class="wordmark" href="?" target="_self">MOOD<span>FLIX</span></a>
  <nav class="nav-links">{''.join(links)}</nav>
</div>
"""
    )


def hero_html(movie: Dict[str, Any]) -> str:
    title = html.escape(str(movie.get("title") or ""))
    overview = html.escape(_clip(str(movie.get("overview") or ""), 240))
    genres = movie.get("genres") if isinstance(movie.get("genres"), list) else []
    genre_bits = " · ".join(html.escape(str(genre)) for genre in genres[:3])
    year = movie.get("year") or ""
    runtime = format_runtime(movie.get("runtime"))
    rating = float(movie.get("rating") or 0)
    backdrop = str(movie.get("backdrop_url") or movie.get("poster_url") or "").strip()
    bg = ""
    if backdrop:
        bg = f"background-image: linear-gradient(90deg, rgba(7,7,8,0.2), rgba(7,7,8,0.05)), url('{html.escape(backdrop, quote=True)}');"
    else:
        bg = f"background-image: {_gradient(movie)};"
    meta = []
    if rating:
        meta.append(f'<span class="score-pill">{rating:.1f}</span>')
    if year:
        meta.append(f"<span>{html.escape(str(year))}</span>")
    if runtime:
        meta.append(f"<span>{html.escape(runtime)}</span>")
    if genre_bits:
        meta.append(f"<span>{genre_bits}</span>")
    return clean_html(
        f"""
<section class="hero" style="{bg}">
  <div class="hero-shade"></div>
  <div class="hero-copy">
    <div class="kicker">Featured</div>
    <h1>{title}</h1>
    <div class="meta">{''.join(meta)}</div>
    <p class="synopsis">{overview}</p>
    <div class="cta-row">
      <a class="cta primary" href="{html.escape(trailer_href(movie), quote=True)}" target="_blank" rel="noopener">Watch trailer</a>
      <a class="cta ghost" href="{movie_href(int(movie['id']))}" target="_self">More details</a>
    </div>
  </div>
</section>
"""
    )


def chips_html(genres: Sequence[str], active: str, sort: str) -> str:
    chips = [f'<a class="{"" if active else "active"}" href="{browse_href(sort=sort)}" target="_self">All</a>']
    for genre in genres:
        cls = "active" if genre == active else ""
        chips.append(
            f'<a class="{cls}" href="{html.escape(browse_href(genre, sort), quote=True)}" target="_self">{html.escape(genre)}</a>'
        )
    return f'<div class="chips">{"".join(chips)}</div>'


def sort_chips_html(active_sort: str, genre: str) -> str:
    options = [("rating", "Top rated"), ("popular", "Popular"), ("newest", "Newest")]
    chips = []
    for key, label in options:
        cls = "active" if key == active_sort else ""
        chips.append(
            f'<a class="{cls}" href="{html.escape(browse_href(genre, key), quote=True)}" target="_self">{label}</a>'
        )
    return f'<div class="chips">{"".join(chips)}</div>'


def detail_html(movie: Dict[str, Any]) -> str:
    title = html.escape(str(movie.get("title") or ""))
    year = movie.get("year")
    heading = f"{title}" if not year else f"{title}"
    genres = movie.get("genres") if isinstance(movie.get("genres"), list) else []
    genre_bits = "".join(f'<span class="meta-pill">{html.escape(str(genre))}</span>' for genre in genres)
    runtime = format_runtime(movie.get("runtime"))
    rating = float(movie.get("rating") or 0)
    votes = int(movie.get("votes") or 0)
    vote_label = f"{votes:,} votes" if votes else ""
    meta = []
    if rating:
        meta.append(f'<span class="score-pill">{rating:.1f}</span>')
    if year:
        meta.append(f'<span class="meta-pill">{html.escape(str(year))}</span>')
    if runtime:
        meta.append(f'<span class="meta-pill">{html.escape(runtime)}</span>')
    meta.append(genre_bits)
    tagline = str(movie.get("tagline") or "").strip()
    tagline_html = f'<p class="tagline">“{html.escape(tagline)}”</p>' if tagline else ""
    director = str(movie.get("director") or "").strip()
    cast = movie.get("cast") if isinstance(movie.get("cast"), list) else []
    credit_bits = []
    if director:
        credit_bits.append(f"<strong>Director</strong> {html.escape(director)}")
    if cast:
        credit_bits.append(f"<strong>Cast</strong> {html.escape(', '.join(str(name) for name in cast))}")
    credits = f'<p class="credits">{" · ".join(credit_bits)}</p>' if credit_bits else ""
    overview = html.escape(str(movie.get("overview") or "No synopsis in the catalog."))
    poster_card = poster_html(movie)
    return clean_html(
        f"""
<div class="detail">
  <div class="detail-poster">{poster_card}</div>
  <div class="detail-copy">
    <div class="kicker">Movie</div>
    <h1>{heading}</h1>
    <div class="meta">{''.join(meta)} <span class="meta-pill">{html.escape(vote_label)}</span></div>
    {tagline_html}
    {credits}
    <p>{overview}</p>
  </div>
</div>
"""
    )


def footer_html(count: int) -> str:
    return clean_html(
        f"""
<footer class="site-footer">
  MoodFlix · {count:,} films · recommendations from the TMDB 5000 catalog. Trailers open on YouTube.
</footer>
"""
    )
