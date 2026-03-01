import os
import json
import pickle
import re
from typing import Optional

from flask import Flask, request, jsonify, send_from_directory
import pandas as pd
import numpy as np
from scipy import sparse
from sklearn.metrics.pairwise import cosine_similarity

from surprise import dump as sp_dump
import requests

from itsdangerous import URLSafeTimedSerializer, BadSignature, SignatureExpired

import warnings
try:
    from sklearn.exceptions import InconsistentVersionWarning
    warnings.filterwarnings("ignore", category=InconsistentVersionWarning)
except Exception:
    pass

ARTIFACT_DIR = os.environ.get("ARTIFACT_DIR", "artifacts")
STATIC_DIR = os.environ.get("STATIC_DIR", "static")
USERS_PATH = os.path.join(ARTIFACT_DIR, "users.json")

TMDB_API_KEY = os.environ.get("TMDB_API_KEY")
TMDB_IMG_BASE = "https://image.tmdb.org/t/p/w342"

APP_SECRET = os.environ.get("APP_SECRET", "dev-secret")
TOKEN_SALT = "auth"
TOKEN_MAX_AGE = 7 * 24 * 3600  # 7 days

app = Flask(__name__, static_folder=STATIC_DIR, static_url_path="/static")
serializer = URLSafeTimedSerializer(APP_SECRET, salt=TOKEN_SALT)

from werkzeug.exceptions import HTTPException


@app.errorhandler(Exception)
def handle_any_error(e):
    if request.path.startswith("/api/"):
        status = 500
        msg = str(e)
        if isinstance(e, HTTPException):
            status = e.code or 500
            msg = e.description or str(e)
        return jsonify({"error": msg}), status
    raise e


# ===== Token / auth (vẫn giữ, nhưng UI hiện tại không dùng) =====
def create_token(payload: dict) -> str:
    return serializer.dumps(payload)


def verify_token(token: str) -> dict:
    try:
        data = serializer.loads(token, max_age=TOKEN_MAX_AGE)
        return data
    except SignatureExpired:
        raise HTTPException(description="Token expired", response=None)
    except BadSignature:
        raise HTTPException(description="Invalid token", response=None)


def get_bearer_user():
    auth = request.headers.get("Authorization", "")
    if not auth.startswith("Bearer "):
        return None
    token = auth.split(" ", 1)[1].strip()
    data = verify_token(token)
    return data  # {"user_id": int, "email": str}


def load_users():
    os.makedirs(ARTIFACT_DIR, exist_ok=True)
    if not os.path.exists(USERS_PATH):
        users = [{"id": 1, "email": "demo@local", "password": "123456"}]
        with open(USERS_PATH, "w", encoding="utf-8") as f:
            json.dump(users, f, ensure_ascii=False, indent=2)
        return users
    with open(USERS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def save_users(users):
    with open(USERS_PATH, "w", encoding="utf-8") as f:
        json.dump(users, f, ensure_ascii=False, indent=2)


def next_user_id(users):
    return (max([u["id"] for u in users]) + 1) if users else 1


def _load_surprise_algo(path_no_ext: str):
    try:
        loaded = sp_dump.load(path_no_ext)
        if isinstance(loaded, tuple) and len(loaded) >= 2:
            return loaded[1]
        if loaded is not None:
            return loaded
    except Exception as e:
        print("[WARN] Surprise load error:", e)
    return None


# ---- load artifacts ----
movies_path = os.path.join(ARTIFACT_DIR, "movies.csv")
if not os.path.exists(movies_path):
    raise FileNotFoundError(f"Không tìm thấy {movies_path}. Hãy build artifacts trước.")

movies = pd.read_csv(movies_path)
for col in ["poster_path", "year"]:
    if col not in movies.columns:
        movies[col] = None


def _safe_year(x):
    try:
        if pd.isna(x):
            return None
        xi = int(x)
        return xi if xi > 1800 else None
    except Exception:
        return None


movies["year"] = movies["year"].apply(_safe_year)

if "movieId" not in movies.columns:
    raise ValueError("movies.csv phải có cột movieId.")
movieid_to_row = movies.set_index("movieId", drop=False)

title_to_index_path = os.path.join(ARTIFACT_DIR, "title_to_index.pkl")
if not os.path.exists(title_to_index_path):
    raise FileNotFoundError(f"Không tìm thấy {title_to_index_path}")
with open(title_to_index_path, "rb") as f:
    title_to_index = pickle.load(f)

tfidf_vec_path = os.path.join(ARTIFACT_DIR, "tfidf_overview.pkl")
tfidf_matrix_path = os.path.join(ARTIFACT_DIR, "tfidf_combined.npz")
if not os.path.exists(tfidf_vec_path) or not os.path.exists(tfidf_matrix_path):
    raise FileNotFoundError("Thiếu tfidf_vectorizer.pkl hoặc tfidf_matrix.npz trong artifacts/")
with open(tfidf_vec_path, "rb") as f:
    tfidf = pickle.load(f)
tfidf_matrix = sparse.load_npz(tfidf_matrix_path)

user_seen_map_path = os.path.join(ARTIFACT_DIR, "user_seen_map.pkl")
if os.path.exists(user_seen_map_path):
    with open(user_seen_map_path, "rb") as f:
        user_seen_map = pickle.load(f)
else:
    user_seen_map = {}

all_movie_ids_path = os.path.join(ARTIFACT_DIR, "all_movie_ids.npy")
if os.path.exists(all_movie_ids_path):
    all_movie_ids = np.load(all_movie_ids_path)
else:
    all_movie_ids = movies["movieId"].astype(int).unique()

svd_model_path_no_ext = os.path.join(ARTIFACT_DIR, "svd_model")
svd_algo = _load_surprise_algo(svd_model_path_no_ext)
if svd_algo is None:
    print("[WARN] Không load được svd_model. CF/Hybrid sẽ không có điểm CF.")


def _tmdb_poster_url(poster_path: Optional[str]):
    if isinstance(poster_path, str) and poster_path:
        return TMDB_IMG_BASE + poster_path
    return None


def resolve_title_fuzzy(query: str, movies_df, title_to_index):
    """
    Fuzzy tìm title:
    - Nếu có match exact (không phân biệt hoa thường) trong title_to_index -> dùng luôn.
    - Nếu không, tìm các phim có title chứa query (case-insensitive).
    - Trả về: resolved_title (str) hoặc None nếu không tìm thấy.
    """
    q = (query or "").strip()
    if not q:
        return None

    lower_map = {t.lower(): t for t in title_to_index.keys()}
    if q.lower() in lower_map:
        return lower_map[q.lower()]

    mask = movies_df["title"].str.contains(re.escape(q), case=False, na=False)
    candidates = movies_df[mask]

    if candidates.empty:
        return None

    return str(candidates.iloc[0]["title"])


# ========= AUTH API (không dùng ở UI hiện tại, nhưng giữ lại nếu cần sau này) =========
@app.post("/api/auth/register")
def register():
    data = request.get_json(force=True, silent=True) or {}
    email = (data.get("email") or "").strip().lower()
    password = (data.get("password") or "").strip()
    if not email or not password:
        return jsonify({"error": "email và password là bắt buộc"}), 400
    users = load_users()
    if any(u["email"] == email for u in users):
        return jsonify({"error": "email đã tồn tại"}), 400
    uid = next_user_id(users)
    users.append({"id": uid, "email": email, "password": password})
    save_users(users)
    token = create_token({"user_id": uid, "email": email})
    return jsonify({"token": token, "user": {"id": uid, "email": email}})


@app.post("/api/auth/login")
def login():
    data = request.get_json(force=True, silent=True) or {}
    email = (data.get("email") or "").strip().lower()
    password = (data.get("password") or "").strip()
    users = load_users()
    u = next((x for x in users if x["email"] == email and x["password"] == password), None)
    if not u:
        return jsonify({"error": "Sai email hoặc mật khẩu"}), 401
    token = create_token({"user_id": u["id"], "email": u["email"]})
    return jsonify({"token": token, "user": {"id": u["id"], "email": u["email"]}})


@app.get("/api/auth/me")
def me():
    me = get_bearer_user()
    if not me:
        return jsonify({"error": "Unauthorized"}), 401
    return jsonify({"user": me})


# ========= HEALTH =========
@app.get("/api/health")
def health():
    return jsonify({
        "ok": True,
        "tmdb": bool(TMDB_API_KEY),
        "auth_seed_user": "demo@local / 123456",
        "artifacts": {
            "movies": os.path.exists(movies_path),
            "svd_model": os.path.exists(svd_model_path_no_ext + ".dump") or os.path.exists(svd_model_path_no_ext),
            "tfidf_vectorizer": os.path.exists(tfidf_vec_path),
            "tfidf_matrix": os.path.exists(tfidf_matrix_path),
            "title_to_index": os.path.exists(title_to_index_path),
            "user_seen_map": os.path.exists(user_seen_map_path),
            "all_movie_ids": os.path.exists(all_movie_ids_path)
        }
    })


# ========= CF RECOMMEND (DÙNG user_id QUERY, KHÔNG DÙNG LOGIN) =========
@app.get("/api/recommend/user/me")
def recommend_user_me():
    # Lấy user_id từ query (ví dụ: /api/recommend/user/me?user_id=1)
    user_id_param = (request.args.get("user_id") or "").strip()
    if not user_id_param:
        return jsonify({"error": "Thiếu user_id trong query, ví dụ: /api/recommend/user/me?user_id=1"}), 400

    try:
        user_id = int(user_id_param)
    except ValueError:
        return jsonify({"error": "user_id phải là số nguyên"}), 400

    n = int(request.args.get("n", 10))
    max_candidates = request.args.get("max_candidates")
    max_candidates = int(max_candidates) if max_candidates else None

    if svd_algo is None:
        return jsonify({"error": "CF model not loaded"}), 500

    seen = user_seen_map.get(user_id, set())
    unseen = np.array([int(mid) for mid in all_movie_ids if int(mid) not in seen], dtype=int)
    if len(unseen) == 0:
        return jsonify([])

    if max_candidates and max_candidates < len(unseen):
        rng = np.random.default_rng(42)
        unseen = rng.choice(unseen, size=max_candidates, replace=False)

    preds = []
    for mid in unseen:
        try:
            est = svd_algo.predict(int(user_id), int(mid)).est
            preds.append((int(mid), float(est)))
        except Exception:
            continue

    preds.sort(key=lambda x: x[1], reverse=True)
    top = preds[:n]
    out = []
    for mid, score in top:
        if mid in movieid_to_row.index:
            row = movieid_to_row.loc[mid]
            pp = row.get("poster_path", None)
            out.append({
                "movieId": int(row["movieId"]),
                "title": str(row["title"]),
                "genres": str(row["genres"]),
                "year": int(row["year"]) if pd.notna(row["year"]) and row["year"] else None,
                "predicted_rating": round(score, 4),
                "poster_path": pp if isinstance(pp, str) else None,
                "poster_url": _tmdb_poster_url(pp)
            })
    return jsonify(out)


# ========= CONTENT-BASED SIMILAR =========
@app.get("/api/recommend/similar")
def recommend_similar():
    title = request.args.get("title", "").strip()
    n = int(request.args.get("n", 10))
    if title not in title_to_index:
        return jsonify({"error": f"Title '{title}' not found"}), 404

    idx = int(title_to_index[title])
    sims = cosine_similarity(tfidf_matrix[idx], tfidf_matrix).ravel()

    k = min(n + 1, len(sims))
    top_idx = np.argpartition(-sims, range(k))[:k]
    top_idx = top_idx[np.argsort(-sims[top_idx])]
    top_idx = [int(i) for i in top_idx if i != idx][:n]

    result = []
    for i in top_idx:
        row = movies.iloc[i]
        sim = float(sims[i])
        pp = row.get("poster_path", None)
        year_val = row.get("year", None)
        year_out = None
        try:
            if pd.notna(year_val) and year_val:
                year_out = int(year_val)
        except Exception:
            year_out = None

        result.append({
            "movieId": int(row["movieId"]),
            "title": str(row["title"]),
            "genres": str(row["genres"]),
            "year": year_out,
            # dùng cho hiển thị độ tương đồng
            "similarity": round(sim, 4),
            "content_similarity": round(sim, 4),
            "poster_path": pp if isinstance(pp, str) else None,
            "poster_url": _tmdb_poster_url(pp),
        })

    return jsonify(result)


# ========= HYBRID (DÙNG user_id QUERY + FUZZY TITLE) =========
@app.get("/api/recommend/hybrid")
def recommend_hybrid():
    # Lấy user_id từ query
    user_id_param = (request.args.get("user_id") or "").strip()
    if not user_id_param:
        return jsonify({"error": "Thiếu user_id trong query, ví dụ: /api/recommend/hybrid?user_id=1&title=Toy"}), 400

    try:
        user_id = int(user_id_param)
    except ValueError:
        return jsonify({"error": "user_id phải là số nguyên"}), 400

    raw_title = request.args.get("title", "").strip()
    if not raw_title:
        return jsonify({"error": "Missing 'title' query"}), 400

    resolved_title = resolve_title_fuzzy(raw_title, movies, title_to_index)
    if resolved_title is None:
        return jsonify({"error": f"Không tìm thấy phim nào khớp với '{raw_title}'"}), 404

    n = int(request.args.get("n", 10))
    top_k = int(request.args.get("top_k", 50))

    if svd_algo is None:
        return jsonify({"error": "CF model not loaded"}), 500

    idx = int(title_to_index[resolved_title])
    sims = cosine_similarity(tfidf_matrix[idx], tfidf_matrix).ravel()

    k = min(top_k + 1, len(sims))
    cand_idx = np.argpartition(-sims, range(k))[:k]
    cand_idx = cand_idx[np.argsort(-sims[cand_idx])]
    cand_idx = [int(i) for i in cand_idx if i != idx][:top_k]

    scored = []
    for i in cand_idx:
        try:
            row = movies.iloc[i]
        except Exception:
            continue
        mid = int(row["movieId"])
        sim = float(sims[i])
        try:
            est = float(svd_algo.predict(int(user_id), int(mid)).est)
        except Exception:
            est = 0.0
        scored.append((mid, est, sim))

    scored.sort(key=lambda x: (x[1], x[2]), reverse=True)
    top = scored[:n]

    out_rows = []
    for mid, est, sim in top:
        if mid in movieid_to_row.index:
            row = movieid_to_row.loc[mid]
            pp = row.get("poster_path", None)
            out_rows.append({
                "movieId": int(row["movieId"]),
                "title": str(row["title"]),
                "genres": str(row["genres"]),
                "year": int(row["year"]) if pd.notna(row["year"]) and row["year"] else None,
                "predicted_rating": round(float(est), 4),
                "content_similarity": round(float(sim), 4),
                "poster_path": pp if isinstance(pp, str) else None,
                "poster_url": _tmdb_poster_url(pp)
            })
    return jsonify(out_rows)


# ========= TRENDING =========
@app.get("/api/recommend/trending")
def trending():
    if TMDB_API_KEY:
        try:
            url = "https://api.themoviedb.org/3/trending/movie/week"
            r = requests.get(url, params={"api_key": TMDB_API_KEY}, timeout=10)
            if r.ok:
                data = r.json() or {}
                results = data.get("results", [])
                if results:
                    out = []
                    for m in results[:20]:
                        poster = m.get("poster_path")
                        out.append({
                            "id": m.get("id"),
                            "title": m.get("title") or m.get("name"),
                            "year": (m.get("release_date") or "")[:4] or None,
                            "poster_path": poster,
                            "poster_url": _tmdb_poster_url(poster),
                            "overview": m.get("overview"),
                            "vote_average": m.get("vote_average"),
                        })
                    return jsonify(out)
        except Exception as e:
            print("[WARN] TMDB trending error:", e)

    try:
        if movies is not None and len(movies) > 0:
            sample = movies.sample(n=min(20, len(movies)), random_state=42)
            out = []
            for _, row in sample.iterrows():
                pp = row.get("poster_path", None)
                out.append({
                    "id": int(row["movieId"]),
                    "title": str(row["title"]),
                    "year": int(row["year"]) if pd.notna(row["year"]) and row["year"] else None,
                    "poster_path": pp if isinstance(pp, str) else None,
                    "poster_url": _tmdb_poster_url(pp),
                    "overview": "",
                    "vote_average": None,
                })
            return jsonify(out)
    except Exception as e:
        print("[WARN] Fallback movies.csv error:", e)

    return jsonify([])


# ========= PAGES =========
@app.get("/")
def index():
    return send_from_directory(STATIC_DIR, "index.html")


@app.get("/login")
def login_page():
    return send_from_directory(STATIC_DIR, "login.html")


if __name__ == "__main__":
    host = os.environ.get("FLASK_HOST", "0.0.0.0")
    port = int(os.environ.get("FLASK_PORT", "5000"))
    debug = os.environ.get("FLASK_DEBUG", "true").lower() == "true"
    app.run(host=host, port=port, debug=debug)
