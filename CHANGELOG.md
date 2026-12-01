# Changelog

All notable changes to EMODZ (DZemo) will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [2.0.0] - 2026-11-30

### 🚀 Performance
- **Batched emotion inference (~4× faster)** — comments are now classified 32 at a
  time in a single forward pass instead of one forward pass per comment.
  Benchmarked on an i7-8550U: 15.1 → 57.7 comments/second with 100% identical
  predictions.
- **Faster model loading** — torch threads capped at 8 (saturates the i7-8550U
  without overhead), gradients globally disabled, and a warm-up prediction at
  startup so the first real analysis is instant.
- **GPU-ready** — if a CUDA-enabled torch is ever installed, the emotion model
  automatically runs on the GPU in fp16 (fits comfortably in 2 GB VRAM).
- **Leaner install** — `requirements.txt` trimmed from 14 packages to 7;
  removed unused `selenium`, `pyvirtualdisplay`, `crawl4ai`, `torchvision`,
  `matplotlib`, `wordcloud`, `arabic_reshaper`, `python-bidi`.

### 🕷️ Scraping overhaul
- **Facebook session mode (new)** — one-time login in a dedicated persistent
  Chrome profile (`.runtime/chrome/fb_session`); every later scrape is
  authenticated and silent. This is the reliable path past Facebook login walls.
  Toggle "🔐 Use my Facebook session" in the Scrape tab.
- **New authenticated scrapers** — `scrape_facebook_comments_logged_session`
  (m.facebook + full comment-thread expansion) and
  `scrape_facebook_comments_mbasic_session` (mbasic plain-HTML pagination).
- **New mbasic fallback** — server-rendered `mbasic.facebook.com` view with
  "View more comments" pagination; works when JS views are gated.
- **Fixed broken DOM extraction** — `splitLines` collapsed newlines before
  splitting, so the structured JS extractor returned nothing on real pages.
- **Fixed per-profile result reset** — the mobile Chrome profile loop discarded
  results from earlier profiles.
- **Shared expansion loop** — `_expand_and_collect()` now drives both the
  anonymous and session scrapers (more selector coverage, end-of-thread and
  gate detection, stabilization checks).
- **UI-residue filtering** — `J'aime`, `Répondre`, `Auteur`, `Like`, `Reply` and
  similar markers no longer leak into extracted comment text.
- **Clear, actionable errors** — the scraper returns `{comments, error}` and the
  UI explains *why* nothing was extracted (login wall / not public / bad URL).
- **Broader gate/end detection** — English, French and German markers for login
  walls and end-of-thread views.

### 🤖 Local AI brief (Ollama)
- **Default model downgraded to `gemma3:1b`** — ~3–4× faster brief generation
  on small-VRAM laptops (MX150 2 GB cannot fit gemma3:4b in GPU memory).
- **Automatic model fallback** — tries `gemma3:1b` then `gemma3:4b` so the brief
  works with whichever model is installed.
- **Faster first attempt** — executive-brief context starts at 512 tokens
  instead of wasting a slow 1024-token attempt.
- **Configurable** — override with the `EMODZ_OLLAMA_MODEL` environment variable.

### 🔧 Installer
- `Start_EMODZ.bat` now pulls `gemma3:1b` (~815 MB) instead of `gemma3:4b`
  (~2.5 GB download).

### 📝 Verified
- `py_compile` clean; dashboard boots; end-to-end UI test analyses pasted
  Darija comments in under a second with correct emotion labels; scraper
  extraction unit-tested against a realistic Facebook fixture.

## [1.1.0] - 2025 (initial releases)
- DziriBERT (Emotion Edition) 11-emotion classifier, Streamlit dashboard,
  Playwright-based Facebook comment scraper, local Gemma 3:4b executive brief
  via Ollama.
