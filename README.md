# MoodFlix

MoodFlix is a movie recommender. Browse a featured title and poster rows, filter the catalog, search by title or mood, and save a shortlist for the session.

Recommendations use the TMDB 5000 catalog: title and mood text are matched with TF-IDF, then ranked with genre fit, rating, and popularity. Trailers open on YouTube. MoodFlix does not host video.

## Run locally

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
streamlit run app.py
```

The app downloads the dataset into `dataset/` on first launch if those files are not already there.

`TMDB_API_KEY` is optional. With a key from [TMDB](https://www.themoviedb.org/settings/api), the featured film and movie pages load poster and backdrop art. Without it, titles use designed poster cards and trailer search still works.

## Deploy

The app is a single Streamlit process. Set `PORT` if the host assigns one. Optional settings:

| Variable | Purpose |
| --- | --- |
| `TMDB_API_KEY` | Poster, backdrop, and direct trailer links |
| `PORT` | Listen port (default `8501`) |

### Docker

```bash
docker build -t moodflix .
docker run --rm -p 8501:8501 -e TMDB_API_KEY=your_key moodflix
```

On Render, Railway, or Fly, use this Dockerfile and pass `TMDB_API_KEY` as an environment variable. The image listens on `$PORT`.

### Streamlit Community Cloud

1. Push the repo to GitHub. The CSV files are gitignored; the app downloads them on startup.
2. Create an app from `app.py` with Python 3.12 (`runtime.txt`).
3. In the app secrets panel, paste the keys from `.streamlit/secrets.toml.example`.

Health checks can use `/_stcore/health`.
