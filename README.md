# KT RAG System — Setup & Deployment Guide

## What this is
- `sample_kt.txt` — the "long KT" document (Step 1)
- `app.py` — the RAG system: splits the KT into chunks, retrieves the most
  relevant chunks for a question using TF-IDF + cosine similarity, and
  returns them as an answer (Step 2)
- `requirements.txt` — dependencies needed for deployment (Step 3)
- `templates/index.html` — a simple web chat UI

No paid API key is required — retrieval and matching run entirely with
scikit-learn, so it deploys cleanly on Render's free tier.

## 1. Test it locally (optional but recommended)
```bash
pip install -r requirements.txt
python app.py
```
Open `http://localhost:5000` in your browser and ask a question.

## 2. Push the project to GitHub
1. Create a new repository on GitHub (e.g. `kt-rag-system`).
2. In your project folder:
   ```bash
   git init
   git add .
   git commit -m "Initial RAG system"
   git branch -M main
   git remote add origin https://github.com/<your-username>/kt-rag-system.git
   git push -u origin main
   ```

## 3. Deploy on Render
1. Go to https://render.com and sign in (GitHub login is easiest).
2. Click **New +** → **Web Service**.
3. Connect your GitHub account and select the `kt-rag-system` repo.
4. Fill in the settings:
   - **Name**: kt-rag-system (or anything you like)
   - **Runtime**: Python 3
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `gunicorn app:app`
   - **Instance Type**: Free
5. Click **Create Web Service**.
6. Wait for the build/deploy logs to finish (2–4 minutes). Render will give
   you a live URL like `https://kt-rag-system.onrender.com`.
7. Visit that URL — you should see the chat UI. Test the `/ask` endpoint by
   asking a question about the KT document.
8. You can also test the API directly:
   ```bash
   curl -X POST https://kt-rag-system.onrender.com/ask \
     -H "Content-Type: application/json" \
     -d '{"question": "What happens when an order is cancelled?"}'
   ```

## 4. Submit the assignment
1. Create a plain `.txt` file (e.g. `assignment_urls.txt`).
2. Paste inside it:
   - Your GitHub repo URL
   - Your live Render deployment URL
3. Upload that `.txt` file as your assignment submission in Aspireup
   under Modules → Assignment.

## Notes for your own submission
- Swap `sample_kt.txt` for your own KT content if your instructor wants a
  document you generated yourself in ChatGPT — just keep the filename the
  same, or update `KT_FILE` in `app.py` if you rename it.
- Render free instances sleep after inactivity; the first request after
  idling may take ~30-50 seconds to wake up. That's expected, not a bug.
