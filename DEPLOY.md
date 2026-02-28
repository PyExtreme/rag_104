# 🚀 Deployment Guide — HuggingFace Spaces (100% Free)

## Architecture

```
Browser → Gradio UI (HuggingFace Spaces, 2 vCPU / 16 GB RAM free)
            ├── sentence-transformers  (CPU — embeddings)
            ├── cross-encoder          (CPU — reranking)
            ├── BM25 + ChromaDB        (hybrid retrieval)
            └── Groq API              (free LLM — llama-3.3-70b)
```

**Why this works for free:**
- HF Spaces free tier gives you **2 vCPU + 16 GB RAM** — enough for `all-MiniLM-L6-v2` (~80 MB) and `ms-marco-MiniLM-L-6-v2` (~80 MB)
- Groq free tier gives **30 RPM** of fast LLM inference — plenty for a demo
- No GPU needed; everything runs on CPU

---

## Step-by-Step Deployment

### 1. Get a Free Groq API Key

1. Go to [console.groq.com](https://console.groq.com)
2. Sign up (free, no credit card)
3. Navigate to **API Keys** → Create new key
4. Copy the key (starts with `gsk_...`)

### 2. Create HuggingFace Space

1. Go to [huggingface.co/spaces](https://huggingface.co/spaces)
2. Click **Create new Space**
3. Fill in:
   - **Space name:** `enterprise-rag-system` (or whatever you like)
   - **SDK:** Gradio
   - **Visibility:** Public
4. Click **Create Space**

### 3. Add Your Groq Key as a Secret

1. In your Space, go to **Settings** → **Repository secrets**
2. Add a new secret:
   - Name: `GROQ_API_KEY`
   - Value: your `gsk_...` key
3. Save

### 4. Push Your Code

```bash
# Clone your HF Space repo
git clone https://huggingface.co/spaces/YOUR_USERNAME/enterprise-rag-system
cd enterprise-rag-system

# Copy all project files
cp -r /path/to/rag_104/* .

# Use deployment requirements
cp requirements-deploy.txt requirements.txt

# Push
git add .
git commit -m "Deploy enterprise RAG system"
git push
```

**Or use the HuggingFace CLI:**
```bash
pip install huggingface_hub
huggingface-cli login
huggingface-cli upload YOUR_USERNAME/enterprise-rag-system . . --repo-type space
```

### 5. Wait for Build (~3-5 min)

HF Spaces will:
1. Install `requirements.txt`
2. Run `app.py` (it auto-detects the entry point)
3. Load models (first cold-start takes ~60s)

Your live URL will be: `https://YOUR_USERNAME-enterprise-rag-system.hf.space`

---

## File Structure for Deployment

```
app.py                    ← Entry point (Gradio UI)
requirements-deploy.txt   ← Copy to requirements.txt on HF
configs/config.yaml
data/sample/              ← Pre-loaded demo documents
src/
  llm/
    base.py               ← Abstract LLM interface
    groq_client.py        ← Free cloud LLM (used in deployment)
    ollama_client.py       ← Local LLM (used in dev)
    __init__.py            ← Factory: create_llm_client()
  chunking/
  retrieval/
  reranking/
  grounding/
  evaluation/
  indexing/
```

---

## Local Testing (Before Deploying)

```bash
# Set your Groq key
export GROQ_API_KEY=gsk_your_key_here

# Run the app
python app.py

# Open http://localhost:7860
```

---

## Important Notes

| Topic | Detail |
|-------|--------|
| **Sleep policy** | Free Spaces sleep after 48h of inactivity. First visit takes ~60s to wake |
| **Storage** | Uploaded docs persist within a running Space but reset on rebuild |
| **Rate limits** | Groq free: 30 requests/min, 14,400/day — fine for a demo |
| **Model loading** | First query takes ~30s (loading sentence-transformers). Subsequent queries are fast |
| **Scaling** | For heavier usage, upgrade to HF Spaces GPU ($0.60/hr) or use a persistent DB |

---

## Portfolio Tips

1. **Add a custom domain** — HF Spaces supports it (Settings → Custom domain)
2. **Pin the Space** — Keep it active by visiting it regularly or using a cron ping
3. **Add a demo video** — Record a 30-second GIF of it working and put it in your README
4. **Link from LinkedIn/GitHub** — Direct link to the live Space
