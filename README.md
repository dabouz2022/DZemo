# EMODZ: Proprietary Emotion Analysis AI

EMODZ is a high-performance **Emotion Analysis AI** specifically engineered for the linguistic complexities of the Algerian digital landscape. Unlike generic sentiment tools, EMODZ is powered by a proprietary **DziriBERT (Emotion Edition)** model, custom-trained and optimized in-house.

**[🌐 Access EMODZ Dashboard (DZMO)](http://209.38.249.154/)**

**Current release: [v2.0.0](#-whats-new-in-v200)** — see the [full changelog](CHANGELOG.md).

---

## ✨ What's new in v2.0.0

### ⚡ ~4× faster emotion engine
Batched inference (32 comments per forward pass instead of one) with 100% identical
predictions — benchmarked at **57.7 comments/s on an i7-8550U** (was 15.1).

### 🔐 Facebook session scraping (new)
Facebook now blocks most anonymous scrapers behind login walls. EMODZ v2 adds an
authenticated scraping mode: log into Facebook **once** in a dedicated local Chrome
profile, and every later scrape reuses that session silently — no data leaves your
machine. Toggle **"🔐 Use my Facebook session"** in the Scrape tab.

### 🕷️ Scraper reliability overhaul
- Fixed broken DOM comment extraction on real pages
- New `mbasic.facebook.com` plain-HTML fallback with comment pagination
- Shared deep-thread expansion loop with smarter gate/end detection
- Clear, actionable error messages when nothing can be extracted

### 🤖 Faster local AI brief
Executive summaries now default to **Gemma 3:1b** (~3–4× faster on small-VRAM
laptops) with automatic fallback to any installed Ollama model.
Override with `EMODZ_OLLAMA_MODEL`.

---

## 🧠 Proprietary AI Architecture

### 1. Custom-Trained DziriBERT
The heart of EMODZ is a fine-tuned **DziriBERT** transformer, developed using the proprietary architecture documented in our [Training Notebook](Working_V1_1_.ipynb).
- **Linguistic Mastery**: Native understanding of **Darija**, **Algerian Franco-Arabe**, and **Modern Standard Arabic**.
- **11-Emotion Deep Scope**: The AI is trained to detect nuanced emotional states including:
  - *Satisfaction*, *Frustration*, *Urgency*, *Sarcasm*, *Inquiry*, *Disappointment*, *Gratitude*, *Anger*, *Confusion*, *Suggestion / Feedback*, and *Humor / Joking*.
- **Layer-Preserved Intelligence**: Our training process utilizes advanced layer-freezing to retain foundational "Algerian Knowledge" while optimizing for emotion-specific nuances.

### 2. 100% Local & API-Free
EMODZ operates as a fully autonomous, offline AI system. 
- **Zero External APIs**: We do NOT use OpenAI, Claude, or any third-party APIs. All processing is 100% local.
- **Privacy First**: Sensitive social data and insights never leave your secure environment.
- **Local Executive Briefs**: Real-time summaries are generated via a locally-hosted **Gemma 3:4b** via Ollama, ensuring zero recurring costs and total data sovereignty.

### 3. High-Yield AI Scraper
Feeds the emotion engine with high-fidelity raw data, even behind Facebook login walls.
- **Session Scraping**: Log into Facebook once in a dedicated local Chrome profile; every later scrape is authenticated and silent (nothing leaves your machine).
- **Triple Fallback Cascade**: authenticated session → Playwright mobile view → `mbasic.facebook.com` plain-HTML pagination.
- **Deep Thread Expansion**: Proactively captures nested comments to provide the AI with context-rich data.
- **Anonymous Analysis**: Strips metadata to focus strictly on pure emotional intelligence.

---

## 🛠️ Quick Start (Zero-Touch Setup)

**1. Clone the repository**
Ensure [Git LFS](https://git-lfs.com/) is installed to download the proprietary model weights (`saved_model/`).
```bash
git lfs install
git clone <your-repository-url>
cd EMODZ
```

**2. Launch the AI**
Double-click **`Start_EMODZ.bat`**. The system will automatically provision the local AI environment and ready the Emotion engine.

---

## 🧪 Tech Stack
- **Emotion AI**: DziriBERT (Custom Trained).
- **Summarization**: Gemma 3:1b or 3:4b (via Ollama, auto-fallback).
- **Extraction**: Playwright + authenticated Chrome session (Non-API Architecture).
- **Interface**: SaaS-ready Streamlit + Plotly.

## 🛡️ Data Sovereignty
EMODZ is built on the principle of total information control. Every classification, summary, and report is generated within your own secure hardware or server, providing a massive advantage in data security and competitive intelligence.
