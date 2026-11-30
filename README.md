# MoodFlix AI – Agentic Movie Recommendation System using Big Data Analytics

MoodFlix AI is an agentic, tool-using movie recommendation system designed for a Computer Engineering Micro Project on AI Agents and Big Data Analytics. 

It takes natural language queries from users describing their mood or situation (e.g., *"I had a terrible day after exams and just want something funny"*), plans search criteria using a Large Language Model (OpenRouter), and executes a multi-layered Big Data analytics workflow (TF-IDF similarity, soft genre matching, rating, and popularity analysis) over the TMDB 5000 Movies & Credits dataset. Finally, it uses the LLM to generate personalized, context-aware justifications explaining why each recommendation is tailored to the user's emotional state.

---

## 🚀 Key Features

* **Natural Language Processing**: Translates raw conversational mood descriptions into query parameters using OpenRouter LLMs.
* **Tool-Using AI Agent Loop**: Implements a complete agent loop: *Perceive (query) ➔ Reason & Plan (planner) ➔ Call Tool (recommender tool) ➔ Observe Results (movies) ➔ Respond (responder)*.
* **Big Data Scoring**: Combines TF-IDF cosine similarity, soft genre matching, rating thresholds, and popularity scores into a custom recommendation score. No basic filtering—it computes soft weighted matching.
* **Interactive Data Dashboard**: Detailed Plotly charts analyzing the movie database (genre shares, language distributions, ratings histogram, popularity curves).
* **TMDB API Integration**: Connects to TMDB to fetch live poster images, backdrop art, runtimes, and YouTube trailer links.
* **Local Offline Fallbacks**: Automatically falls back to local rule-based heuristic parsing and explanation templates if LLM API keys are missing, and uses custom placeholder image generators.
* **Favorites & Search History**: Save preferred movies and rerun past searches dynamically in a session.
* **Performance Caching**: Caches dataset loaders, models, and TMDB media results to disk (`tmdb_cache.json`) for speed.

---

## 🏛 Architecture Flowchart

```
                 User Input (Mood, Query)
                           │
                           ▼
                     [Streamlit UI]
                           │
                           ▼
                  [MoodFlix Agent]
                           │
           ┌───────────────┴───────────────┐
           ▼                               ▼
      [LLM Planner]               [LLM Responder]
    (OpenRouter API)              (OpenRouter API)
           │                               ▲
           ▼                               │
   [Recommender Tool] ─────────────────────┘
           │
           ▼
   [Analytics Engine]
  (Data transformation,
   TF-IDF, Cosine Similarity,
   Weighted Scoring)
           │
     ┌─────┴───────────────┐
     ▼                     ▼
[TMDB Movies CSV]    [TMDB Credits CSV]
```

---

## 📂 Project Structure

```
MoodFlixAI/
├── app.py                   # Streamlit Frontend application
├── config.py                # Environment configs & global constants
├── requirements.txt         # Core Python dependencies
├── README.md                # Project documentation
├── .env.example             # Environment template
├── agent/
│   ├── __init__.py          # Agent package initializer
│   ├── prompts.py           # Structured system & user prompt templates
│   ├── planner.py           # LLM planner calling OpenRouter API
│   ├── responder.py         # LLM explanation generator
│   └── agent.py             # Agent orchestrator coordinator
├── analytics/
│   ├── __init__.py          # Analytics package initializer
│   ├── preprocessing.py     # JSON extraction & numeric normalization
│   ├── similarity.py        # TF-IDF & Cosine Similarity search
│   ├── ranking.py           # Weighted recommendation score calculator
│   └── analytics_engine.py  # Orchestrates calculations & Plotly charts
└── tools/
    ├── __init__.py          # Tools package initializer
    ├── movie_loader.py      # Checks, downloads, & loads CSV datasets
    ├── tmdb_api.py          # Interfaces with TMDB for posters/trailers
    └── recommender.py       # Wrapper tool calling Analytics & TMDB API
```

---

## 🛠 Setup & Installation Guide

Follow these steps to run MoodFlix AI locally:

### 1. Prerequisites
Ensure you have Python 3.9+ installed on your computer.

### 2. Clone/Move to Project Directory
Navigate into the root of the project directory:
```bash
cd MoodFlixAI
```

### 3. Create a Virtual Environment
Create and activate a Python virtual environment to keep dependencies isolated:
```bash
# macOS/Linux
python3 -m venv venv
source venv/bin/activate

# Windows
python -m venv venv
venv\Scripts\activate
```

### 4. Install Dependencies
Install all required libraries using the package manager:
```bash
pip install -r requirements.txt
```

### 5. Setup Environment Keys
1. Copy the template file:
   ```bash
   cp .env.example .env
   ```
2. Open the new `.env` file in a text editor.
3. Add your OpenRouter API Key:
   * Generate an API key at [OpenRouter](https://openrouter.ai/).
   * Place it under `OPENROUTER_API_KEY=your_key_here`.
4. (Optional) Add your TMDB API Key:
   * To see live posters and trailer clips instead of fallback placeholders, generate a free API key at [The Movie Database (TMDB)](https://www.themoviedb.org/settings/api).
   * Place it under `TMDB_API_KEY=your_key_here`.

---

## 🚀 Running the Application

Start the Streamlit application using:
```bash
streamlit run app.py
```

### 📝 Dataset Sourcing Information
On first startup, the application detects if the dataset files are missing from the `dataset/` directory. If they are not found, the `MovieDatasetLoader` will **automatically download** the required files (`tmdb_5000_movies.csv` and `tmdb_5000_credits.csv`) from a secure public GitHub mirror. The startup will pause for a brief moment to download the files (total size ~45MB) before displaying the interface.

---

## 📈 Technologies Used

* **Language**: Python 3.9+
* **Frontend**: Streamlit
* **Big Data Analytics**: Pandas, NumPy, Scikit-learn (TF-IDF & Cosine Similarity)
* **Visualizations**: Plotly Express
* **AI Orchestration**: OpenAI SDK (compatible with OpenRouter)
* **LLM Model**: `google/gemma-3-27b-it:free` (with automatic fallback to Llama 3)
* **Media API**: TMDB API (The Movie Database)

---

## 🛡 License

This project is licensed under the MIT License - see the LICENSE file for details.
