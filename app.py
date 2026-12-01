import sys
import streamlit as st
import asyncio

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())

import os
import re
import json
import html as html_lib
import logging
import random
import time
import shutil
import socket
import subprocess
from pathlib import Path
from contextlib import nullcontext
from urllib.parse import urlparse, urlunparse, urljoin
import pandas as pd
import plotly.express as px
import torch
from transformers import BertTokenizer, BertForSequenceClassification
from playwright.async_api import async_playwright
import litellm
try:
    from pyvirtualdisplay import Display
except Exception:
    Display = None

# Configure Setup Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

RUNTIME_DIR = Path(".runtime")
CHROME_RUNTIME_DIR = RUNTIME_DIR / "chrome"
# Dedicated persistent Chrome profile used for authenticated Facebook scraping.
# The user logs into Facebook once in this profile; all later scrapes reuse the
# session cookies, which is the only reliable way past FB login walls.
FB_SESSION_PROFILE_DIR = CHROME_RUNTIME_DIR / "fb_session"


def ensure_runtime_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)
    return Path(path)


def find_real_chrome_executable():
    candidates = []
    if sys.platform == "win32":
        candidates.extend([
            Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
            Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
            Path(os.environ.get("LOCALAPPDATA", "")) / "Google" / "Chrome" / "Application" / "chrome.exe",
        ])
    elif sys.platform == "darwin":
        candidates.extend([
            Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
            Path.home() / "Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        ])
    elif sys.platform.startswith("linux"):
        for binary in ["google-chrome", "google-chrome-stable", "chromium", "chromium-browser"]:
            located = shutil.which(binary)
            if located:
                candidates.append(Path(located))
        
        # Check Playwright's cache directory (common in CI/CD and server environments)
        # Search patterns: ~/.cache/ms-playwright/chromium-*/chrome-linux*/chrome
        playwright_cache = Path.home() / ".cache" / "ms-playwright"
        if playwright_cache.exists():
            try:
                for chrom_dir in playwright_cache.glob("chromium-*"):
                    for platform_dir in chrom_dir.glob("chrome-linux*"):
                        chrome_bin = platform_dir / "chrome"
                        if chrome_bin.exists():
                            candidates.append(chrome_bin)
            except Exception:
                pass

    for candidate in candidates:
        if candidate and candidate.exists():
            return str(candidate)
    return None


def get_free_tcp_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        return sock.getsockname()[1]


def wait_for_cdp_ready(port, timeout=60):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1):
                return True
        except OSError:
            time.sleep(0.4)
    return False


def maybe_start_virtual_display(width, height):
    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY") and Display:
        try:
            display = Display(visible=False, size=(max(width, 1280), max(height, 900)))
            display.start()
            logger.info("Started virtual display (Xvfb) for headless Linux environment.")
            return display
        except Exception as e:
            logger.warning(f"Failed to start pyvirtualdisplay/Xvfb: {e}. Falling back to --headless=new mode.")
    return nullcontext()


def launch_real_chrome_for_cdp(url, profile, mobile_mode=True):
    chrome_path = find_real_chrome_executable()
    if not chrome_path:
        raise RuntimeError("Real Google Chrome executable was not found.")

    ensure_runtime_dir(CHROME_RUNTIME_DIR)
    profile_dir = ensure_runtime_dir(CHROME_RUNTIME_DIR / profile["name"])
    port = get_free_tcp_port()
    width = profile["viewport"]["width"]
    height = profile["viewport"]["height"]
    display = maybe_start_virtual_display(width, height)
    if hasattr(display, "__enter__"):
        display = display.__enter__()

    args = [
        chrome_path,
        f"--remote-debugging-port={port}",
        f"--user-data-dir={profile_dir}",
        f"--window-size={width},{height}",
        "--lang=fr-FR",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-background-networking",
        "--disable-sync",
        "--disable-extensions",
        "--disable-features=Translate,OptimizationHints,MediaRouter",
        "--new-window",
        "--no-sandbox",
        "--disable-setuid-sandbox",
        "--disable-dev-shm-usage",
        "--disable-gpu",
        "--disable-software-rasterizer",
        "--disable-zygote",
    ]

    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        args.append("--headless=new")

    if mobile_mode:
        args.append(
            f"--user-agent={profile['user_agent']}"
        )
    args.append(url)

    creationflags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    process = subprocess.Popen(
        args,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE, # Capture stderr for diagnosis if needed
        creationflags=creationflags,
    )

    if not wait_for_cdp_ready(port, timeout=65):
        try:
            # If fail, read some stderr
            err_data = process.stderr.read(1024).decode('utf-8', errors='replace')
            logger.warning(f"Chrome CDP port did not become ready. Stderr: {err_data}")
            process.terminate()
        except Exception:
            pass
        if hasattr(display, "stop"):
            display.stop()
        raise RuntimeError("Chrome CDP port did not become ready.")

    return {
        "process": process,
        "port": port,
        "display": display,
    }


async def launch_session_chrome(url, headless=True):
    """Launch the user's real Chrome with the dedicated persistent FB session
    profile and a CDP port. Cookies persist in this profile, so once the user
    logs into Facebook here, every later scrape is authenticated."""
    chrome_path = find_real_chrome_executable()
    if not chrome_path:
        raise RuntimeError("Real Google Chrome executable was not found.")

    ensure_runtime_dir(FB_SESSION_PROFILE_DIR)
    port = get_free_tcp_port()
    args = [
        chrome_path,
        f"--remote-debugging-port={port}",
        f"--user-data-dir={FB_SESSION_PROFILE_DIR}",
        "--window-size=420,900",
        "--lang=fr-FR",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-background-networking",
        "--disable-sync",
        "--disable-extensions",
        "--disable-features=Translate,OptimizationHints,MediaRouter",
        "--no-sandbox",
        "--disable-setuid-sandbox",
        "--disable-dev-shm-usage",
        "--disable-gpu",
    ]
    if headless:
        args.append("--headless=new")
    args.append(url)

    creationflags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    process = subprocess.Popen(args, stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, creationflags=creationflags)
    if not wait_for_cdp_ready(port, timeout=65):
        try:
            process.terminate()
        except Exception:
            pass
        raise RuntimeError("Chrome session CDP port did not become ready.")
    return {"process": process, "port": port, "display": nullcontext()}


async def facebook_session_logged_in(browser):
    """Check whether any CDP context of this Chrome has Facebook session cookies (c_user)."""
    for context in browser.contexts:
        try:
            cookies = await context.cookies(["https://www.facebook.com", "https://m.facebook.com"])
            if any(c.get("name") == "c_user" for c in cookies):
                return True
        except Exception:
            continue
    return False


async def ensure_facebook_logged_session(timeout_s=300):
    """Ensure the dedicated EMODZ Chrome profile has a Facebook session (c_user).
    - First try a quick headless check (no window pops up).
    - If not logged in, open a VISIBLE Chrome window so the user can log in once.
    The session cookies persist in the profile; subsequent scrapes are silent."""
    # Quick headless check: already logged in?
    try:
        runtime = await launch_session_chrome("https://www.facebook.com/", headless=True)
        try:
            async with async_playwright() as p:
                browser = await p.chromium.connect_over_cdp(f"http://127.0.0.1:{runtime['port']}")
                if await facebook_session_logged_in(browser):
                    logger.info("Facebook session already present.")
                    await browser.close()
                    return True
        finally:
            cleanup_chrome_runtime(runtime)
    except Exception as e:
        logger.warning(f"Headless session check failed ({e}); will try visible login.")

    # Not logged in: open visible Chrome for one-time login.
    try:
        runtime = await launch_session_chrome("https://www.facebook.com/", headless=False)
    except Exception as e:
        logger.error(f"Could not open Chrome for Facebook login: {e}")
        return False
    try:
        async with async_playwright() as p:
            browser = await p.chromium.connect_over_cdp(f"http://127.0.0.1:{runtime['port']}")
            deadline = time.time() + timeout_s
            while time.time() < deadline:
                if await facebook_session_logged_in(browser):
                    logger.info("Facebook session established (c_user cookie present).")
                    await browser.close()
                    return True
                await asyncio.sleep(3)
        logger.warning("Facebook login window timed out without a completed login.")
        return False
    finally:
        cleanup_chrome_runtime(runtime)


def extract_top_keywords(texts, top_n=10):
    """Simple keyword extraction excluding common Arabic/French/English stop words."""
    import re
    from collections import Counter
    
    stop_words = {
        'le', 'la', 'les', 'et', 'en', 'un', 'une', 'du', 'des', 'de', 'pour', 'sur', 'dans', 'avec', 'est', 'sont',
        'في', 'من', 'على', 'و', 'ان', 'هو', 'هي', 'ما', 'لا', 'يا', 'هذا', 'التي', 'الذي', 'Ramy', 'Rami', 'Food'
    }
    words = []
    for text in texts:
        # Lowercase and keep only alphanumeric
        clean_text = re.sub(r'[^\w\s]', '', str(text).lower())
        words.extend([w for w in clean_text.split() if len(w) > 2 and w not in stop_words])
    
    return Counter(words).most_common(top_n)


def cleanup_chrome_runtime(runtime):
    if not runtime or not isinstance(runtime, dict):
        return
    process = runtime.get("process")
    if process:
        try:
            process.terminate()
            process.wait(timeout=5)
        except Exception:
            try:
                process.kill()
            except Exception:
                pass
    display = runtime.get("display")
    if display and hasattr(display, "stop"):
        try:
            display.stop()
        except Exception:
            pass

# Page config
st.set_page_config(page_title="EMODZ Dashboard", page_icon="🇩🇿", layout="wide")

EMOTION_CLASSES = [
    'Satisfaction', 'Frustration', 'Urgency', 'Sarcasm', 'Inquiry',
    'Disappointment', 'Gratitude', 'Anger', 'Confusion',
    'Suggestion / Feedback', 'Humor / Joking'
]

HIGH_PRIORITY_EMOTIONS = ['Urgency', 'Anger', 'Sarcasm']

@st.cache_resource
def load_local_model():
    model_path = "./saved_model"
    # Cap torch threads: 8 threads saturate an i7-8550U; more only adds overhead.
    torch.set_num_threads(min(8, os.cpu_count() or 4))
    torch.set_grad_enabled(False)
    logger.info(f"Loading tokenizer and model from {model_path}...")
    tokenizer = BertTokenizer.from_pretrained(model_path, local_files_only=True)
    model = BertForSequenceClassification.from_pretrained(model_path, local_files_only=True, num_labels=11)
    if torch.cuda.is_available():
        # MX150 (2GB): BERT-base fp16 fits comfortably and runs much faster than CPU.
        try:
            model = model.to("cuda").half()
            _device = "cuda"
            logger.info("Emotion model running on GPU (fp16).")
        except Exception as e:
            logger.warning(f"GPU load failed ({e}); falling back to CPU.")
            _device = "cpu"
    else:
        _device = "cpu"
    # Note: int8 quantization was benchmarked and rejected: it shifted ~17% of
    # predictions on this model. Batching alone gives the speedup with 100%
    # identical results, so the model stays in full fp32 precision.
    if _device == "cpu":
        logger.info("Emotion model running on CPU (fp32, batched inference).")
    model.eval()
    # Warm-up: triggers one-shot JIT/first-inference cost so the user's first
    # real analysis is not slowed down.
    try:
        predict_emotion("اختبار", tokenizer, model)
    except Exception as e:
        logger.warning(f"Warm-up prediction failed: {e}")
    logger.info(f"Model and tokenizer loaded successfully (device={_device}).")
    return tokenizer, model, _device

@torch.no_grad()
def predict_emotions_batch(texts, tokenizer, model):
    """Batched emotion prediction. Returns a list of emotion labels (same order as texts)."""
    if not texts:
        return []
    device = "cuda" if next(model.parameters()).is_cuda else "cpu"
    labels = []
    batch_size = 32
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        inputs = tokenizer(batch, return_tensors="pt", truncation=True,
                           padding=True, max_length=128).to(device)
        outputs = model(**inputs)
        preds = torch.argmax(outputs.logits, dim=-1).tolist()
        labels.extend(EMOTION_CLASSES[p] if 0 <= p < len(EMOTION_CLASSES) else "Unknown"
                      for p in preds)
    return labels

def predict_emotion(text, tokenizer, model):
    if not text:
        return "Unknown"
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128)
    with torch.no_grad():
        outputs = model(**inputs)
    logits = outputs.logits
    predicted_class_id = torch.argmax(logits, dim=-1).item()
    if 0 <= predicted_class_id < len(EMOTION_CLASSES):
        return EMOTION_CLASSES[predicted_class_id]
    return "Unknown"


def normalize_scraped_text(text):
    if not text:
        return ""
    text = html_lib.unescape(str(text))
    return re.sub(r"\s+", " ", text.replace("\u200b", " ").replace("\u00a0", " ").replace("\ufeff", " ")).strip()


def clean_comment_text(text):
    """Strip markdown and UI residue while preserving readable comment content."""
    text = normalize_scraped_text(text)
    text = re.sub(r'!\[([^\]]{0,40})\]\([^)]+\)', r'\1', text)
    text = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', text)
    text = text.lstrip("!")
    text = re.sub(r'^[>*\-\s]+', '', text)
    return normalize_scraped_text(text)


def is_ui_residue_comment(text):
    value = normalize_scraped_text(text).lower()
    if not value:
        return True
    patterns = [
        r'^view \d+ repl',
        r'^view more',
        r'^view previous',
        r'^afficher \d+ r',
        r'^afficher plus',
        r'^charger plus',
        r'^most relevant$',
        r'^all comments$',
        r'^newest$',
        r'^comments?$',
        r'^likes?$',
        r'^replies$',
    ]
    return any(re.search(pattern, value) for pattern in patterns)


MOBILE_BROWSER_PROFILES = [
    {
        "name": "iphone_390x844",
        "viewport": {"width": 390, "height": 844},
        "user_agent": (
            "Mozilla/5.0 (iPhone; CPU iPhone OS 17_4 like Mac OS X) "
            "AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.4 "
            "Mobile/15E148 Safari/604.1"
        ),
        "locale": "fr-FR",
    },
]

FACEBOOK_LOADING_MARKERS = [
    "loading comments",
    "loading more comments",
    "please wait",
    "be patient",
    "chargement des commentaires",
    "chargement",
    "veuillez patienter",
    "patientez",
    "kommentare werden geladen",
    "kommentare laden",
    "bitte warten",
    "einen moment bitte",
]

FACEBOOK_GATE_MARKERS = [
    "découvrez plus de contenu",
    "discover more content",
    "mehr inhalte entdecken",
    "ce contenu n'est pas disponible hors connexion",
    "this content isn't available unless you log in",
    "dieser inhalt ist nur nach der anmeldung verfügbar",
    "log in to see more",
    "connectez-vous pour voir plus",
    "you must log in to continue",
    "vous devez vous connecter pour continuer",
    "log in to facebook",
    "se connecter à facebook",
]

FACEBOOK_END_MARKERS = [
    "neueste beiträge",
    "recent posts",
    "publications récentes",
    "related pages",
    "pages associées",
    "more from",
]

FACEBOOK_TIMESTAMP_RE = re.compile(
    r"(?:^|\b)(?:\d+\s*(?:s|min|h|d|j|w|sem|mo|an|ans|yr|yrs)|hier|yesterday|today|aujourd'hui|gestern|heute)(?:\b|$)",
    re.IGNORECASE,
)


def to_m_facebook_url(url):
    parsed = urlparse(url.strip())
    if not parsed.scheme:
        parsed = urlparse(f"https://{url.strip()}")
    netloc = parsed.netloc.lower()
    if "facebook.com" not in netloc and "fb.com" not in netloc:
        return url.strip()
    if netloc.endswith("fb.com"):
        netloc = "m.facebook.com"
    else:
        netloc = re.sub(r"^(?:www|m)\.", "", netloc)
        netloc = f"m.{netloc}"
    return urlunparse((parsed.scheme or "https", netloc, parsed.path, parsed.params, parsed.query, ""))


def to_www_facebook_url(url):
    parsed = urlparse(url.strip())
    if not parsed.scheme:
        parsed = urlparse(f"https://{url.strip()}")
    netloc = parsed.netloc.lower()
    if "facebook.com" not in netloc and "fb.com" not in netloc:
        return url.strip()
    if netloc.endswith("fb.com"):
        netloc = "www.facebook.com"
    else:
        netloc = re.sub(r"^(?:m|www)\.", "", netloc)
        netloc = f"www.{netloc}"
    return urlunparse((parsed.scheme or "https", netloc, parsed.path, parsed.params, parsed.query, ""))


def normalize_name_for_match(text):
    value = normalize_scraped_text(text)
    value = re.sub(r"[.\u2026!?,:;،؛'\"`~_^*+=/\\|()\[\]{}<>-]+", " ", value)
    value = re.sub(r"\s+", " ", value).strip().lower()
    return value


def looks_like_profile_name_only(text, user=""):
    value = clean_comment_text(text)
    if not value:
        return True
    normalized_value = normalize_name_for_match(value)
    normalized_user = normalize_name_for_match(user)
    
    # Only filter if it's the user's own name (common in some scrapers' outputs)
    if normalized_user and normalized_value == normalized_user:
        return True
        
    # We no longer filter by word patterns to avoid dropping valid short comments like "Good job" or "I agree".
    return False


def normalize_comment_records(records):
    cleaned = []
    seen = set()
    for item in records or []:
        if not isinstance(item, dict):
            item = {"text": str(item), "user": "", "timestamp": "Unknown"}
        user = normalize_scraped_text(item.get("user", ""))
        text = clean_comment_text(item.get("text", ""))
        timestamp = normalize_scraped_text(item.get("timestamp", "")) or "Unknown"
        if not text or is_ui_residue_comment(text):
            continue
        if looks_like_profile_name_only(text, user=user):
            continue
        if len(text) < 2:
            continue
        dedupe_key = (user.lower(), text.lower())
        if dedupe_key in seen:
            continue
        seen.add(dedupe_key)
        cleaned.append({"user": user, "text": text, "timestamp": timestamp})
    return cleaned


async def jitter_pause(page, low_ms=350, high_ms=850):
    await page.wait_for_timeout(random.randint(low_ms, high_ms))


async def get_facebook_page_and_context(browser, target_url):
    contexts = browser.contexts
    if contexts:
        context = contexts[0]
    else:
        context = await browser.new_context()
    for page in context.pages:
        if "facebook.com" in page.url:
            return context, page
    page = await context.new_page()
    await page.goto(target_url, wait_until="domcontentloaded")
    return context, page


async def close_facebook_popup_x(page):
    close_selectors = [
        '[role="dialog"] [aria-label="Fermer"]',
        '[role="dialog"] [aria-label="Close"]',
        '[role="dialog"] [aria-label="Schließen"]',
        '[aria-modal="true"] [aria-label="Fermer"]',
        '[aria-modal="true"] [aria-label="Close"]',
        '[aria-modal="true"] [aria-label="Schließen"]',
        '[role="dialog"] [data-testid="cookie-policy-dialog-close-button"]',
    ]
    for selector in close_selectors:
        locator = page.locator(selector).first
        try:
            if await locator.count():
                await locator.scroll_into_view_if_needed(timeout=1000)
                box = await locator.bounding_box()
                if box:
                    await page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2, steps=8)
                    await jitter_pause(page, 120, 260)
                    await page.mouse.click(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
                    await jitter_pause(page, 450, 900)
                    logger.info(f"Closed Facebook popup via visible X button using selector: {selector}")
                    return True
        except Exception:
            continue

    try:
        dialog = page.locator('[role="dialog"], [aria-modal="true"]').first
        if await dialog.count():
            buttons = dialog.locator('div[role="button"], button')
            count = await buttons.count()
            for idx in range(min(count, 12)):
                candidate = buttons.nth(idx)
                text = normalize_scraped_text(await candidate.inner_text())
                if text in {"X", "x", "×", "✕"}:
                    box = await candidate.bounding_box()
                    if box:
                        await page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2, steps=8)
                        await jitter_pause(page, 120, 260)
                        await page.mouse.click(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
                        await jitter_pause(page, 450, 900)
                        logger.info("Closed Facebook popup via glyph X button.")
                        return True
    except Exception:
        pass
    return False


async def recover_mobile_post_page(page, original_url):
    page_text = normalize_scraped_text(await page.locator("body").inner_text()).lower()
    page_title = (await page.title()).lower()
    unavailable_markers = [
        "ce contenu n'est pas disponible hors connexion",
        "this content isn't available unless you log in",
        "page indisponible",
        "page unavailable",
    ]
    if any(marker in page_text for marker in unavailable_markers) or any(marker in page_title for marker in unavailable_markers):
        logger.info(f"Facebook mobile tab drifted to unavailable page ({page.url}); reloading original post.")
        await page.goto(original_url, wait_until="domcontentloaded")
        await page.wait_for_timeout(1500)
        return True
    return False


async def try_select_all_comments(page):
    sort_buttons = [
        page.get_by_role("button", name=re.compile(r"Most relevant|Plus pertinents|Relevanteste", re.I)),
        page.get_by_text(re.compile(r"Most relevant|Plus pertinents|Relevanteste", re.I)),
    ]
    option_patterns = re.compile(r"All comments|Tous les commentaires|Alle Kommentare", re.I)

    for button in sort_buttons:
        try:
            if await button.count():
                await button.first.click(timeout=1500)
                await page.wait_for_timeout(700)
                option = page.get_by_text(option_patterns).first
                if await option.count():
                    await option.click(timeout=1500)
                    await page.wait_for_timeout(1200)
                    logger.info("Facebook comment sort switched to All comments.")
                    return True
        except Exception:
            continue
    return False


async def wait_for_facebook_loading_to_finish(page, max_rounds=5):
    """Wait for Facebook's dynamic content to finish rendering specialized for comments."""
    for i in range(max_rounds):
        # We check for specific visible loading elements or text within the main content area
        # Checking the entire body text is too prone to false positives from static footers/sidebars
        loading_visible = False
        try:
            # Check for standard Facebook loading markers if they are actually visible
            specific_markers = [
                "loading comments", "chargement des commentaires", "kommentare werden geladen",
                "loading more comments", "chargement...", "veuillez patienter", "patientez"
            ]
            for marker in specific_markers:
                # Use a locator that only looks for visible elements containing this text
                if await page.get_by_text(re.compile(marker, re.I)).first.is_visible():
                    loading_visible = True
                    break
            
            # Also check for progress bars or explicit loading indicators
            if not loading_visible:
                loading_visible = await page.locator('[role="progressbar"], svg[aria-label*="Loading"], div[aria-busy="true"]').first.is_visible()
        except Exception:
            loading_visible = False
            
        if not loading_visible:
            if i > 0:
                logger.info("Facebook loading state cleared.")
            break
            
        logger.info(f"Detected Facebook loading state (round {i+1}); waiting for comments to render...")
        await page.wait_for_timeout(1000)


async def extract_structured_comments_from_page(page):
    records = await page.evaluate(
        """
        () => {
            const normalize = (value) => (value || '').replace(/\\u00a0/g, ' ').replace(/\\u200b/g, ' ').replace(/[\\t ]+/g, ' ').trim();
            // Split on real newlines BEFORE collapsing spaces, otherwise the whole
            // block collapses into one line and per-line parsing finds nothing.
            const splitLines = (value) => (value || '').split(/\\r?\\n+/).map(normalize).filter(Boolean);
            const uiPattern = /^(view \\d+ repl|view more|view previous|afficher \\d+ r|afficher plus|charger plus|most relevant|all comments|newest|comments?|likes?|replies|j['’]?aime|répondre|reply)$/i;
            const endPattern = /(recent posts|publications récentes|related pages)/i;
            const timePattern = /(^|\\b)(\\d+\\s*(s|min|h|d|j|w|sem|mo|an|ans|yr|yrs)|hier|yesterday|today|aujourd'hui|gestern|heute)(\\b|$)/i;
            const visible = (el) => {
                if (!el) return false;
                const style = window.getComputedStyle(el);
                const rect = el.getBoundingClientRect();
                return style && style.visibility !== 'hidden' && style.display !== 'none' && rect.width > 0 && rect.height > 0;
            };
            const records = [];
            const seen = new Set();
            const anchors = Array.from(document.querySelectorAll('a[href]')).filter(visible);

            const getCandidateFromRoot = (root, userHint) => {
                if (!root || !visible(root)) return null;
                const lines = splitLines(root.innerText).slice(0, 10);
                if (lines.length < 2) return null;
                if (endPattern.test(lines.join(' '))) return null;
                const user = normalize(userHint || lines[0]);
                if (!user || user.length > 60) return null;
                let timestamp = 'Unknown';
                const body = [];
                for (const line of lines) {
                    if (!line || line === user) continue;
                    if (uiPattern.test(line)) continue;
                    if (timePattern.test(line) && timestamp === 'Unknown') {
                        timestamp = line;
                        continue;
                    }
                    if (line.length >= 2) {
                        body.push(line);
                    }
                }
                const text = normalize(body.join(' '));
                if (!text || text === user || text.length > 450) return null;
                return { user, text, timestamp };
            };

            for (const anchor of anchors) {
                const user = normalize(anchor.innerText);
                if (!user || user.length < 2 || user.length > 60) continue;
                if (/^(facebook|connexion|se connecter|log in|login|ramy food)$/i.test(user)) continue;
                let root = anchor;
                for (let depth = 0; depth < 6 && root; depth += 1) {
                    root = root.parentElement;
                    const candidate = getCandidateFromRoot(root, user);
                    if (!candidate) continue;
                    const key = `${candidate.user}||${candidate.text}`;
                    if (!seen.has(key)) {
                        seen.add(key);
                        records.push(candidate);
                    }
                    break;
                }
            }

            return records;
        }
        """
    )
    return normalize_comment_records(records)


def extract_comments_from_body_text(body_text):
    lines = [normalize_scraped_text(line) for line in body_text.splitlines()]
    lines = [line for line in lines if line]
    records = []
    i = 0

    while i < len(lines):
        line = lines[i]
        lowered = line.lower()

        if any(marker in lowered for marker in FACEBOOK_END_MARKERS):
            break
        if lowered in {"super fan", "top fan"} or line.startswith("󱘫"):
            i += 1
            continue
        if lowered in {"j'aime", "j aime", "j'aime!", "like", "likes", "répondre", "reply", "autor", "auteur"}:
            i += 1
            continue
        if FACEBOOK_TIMESTAMP_RE.search(line) or is_ui_residue_comment(line):
            i += 1
            continue
        if re.fullmatch(r"[\d.,]+\s*[kKmM]?", line):
            i += 1
            continue
        if len(line) > 80:
            i += 1
            continue
        if not re.search(r"[A-Za-zÀ-ÿ\u0600-\u06FF]", line):
            i += 1
            continue
        if "autres personnes" in lowered or "other people" in lowered or lowered.startswith("afficher les réponses"):
            i += 1
            continue

        timestamp_idx = None
        for j in range(i + 1, min(i + 7, len(lines))):
            probe = lines[j]
            if any(marker in probe.lower() for marker in FACEBOOK_END_MARKERS):
                break
            if FACEBOOK_TIMESTAMP_RE.search(probe):
                timestamp_idx = j
                break

        if timestamp_idx is None:
            i += 1
            continue

        user = line
        text_lines = []
        for k in range(i + 1, timestamp_idx):
            current = lines[k]
            current_lower = current.lower()
            if current_lower in {"super fan", "top fan"} or current.startswith("󱘫"):
                continue
            if current_lower in {"j'aime", "j aime", "j'aime!", "like", "likes", "répondre", "reply", "autor", "auteur"}:
                continue
            if is_ui_residue_comment(current):
                continue
            if re.fullmatch(r"[\d.,]+\s*[kKmM]?", current):
                continue
            if "autres personnes" in current_lower or current_lower.startswith("afficher les réponses"):
                continue
            if not re.search(r"[A-Za-zÀ-ÿ\u0600-\u06FF]", current):
                continue
            text_lines.append(current)

        text = clean_comment_text(" ".join(text_lines))
        if text and not looks_like_profile_name_only(text, user=user):
            records.append({"user": user, "text": text, "timestamp": lines[timestamp_idx]})

        i = timestamp_idx + 1
        while i < len(lines):
            trailing = lines[i]
            trailing_lower = trailing.lower()
            if trailing_lower in {"super fan", "top fan"} or trailing.startswith("󱘫"):
                i += 1
                continue
            if trailing_lower in {"j'aime", "j aime", "j'aime!", "like", "likes", "répondre", "reply", "autor", "auteur"}:
                i += 1
                continue
            if re.fullmatch(r"[\d.,]+\s*[kKmM]?", trailing):
                i += 1
                continue
            if is_ui_residue_comment(trailing):
                i += 1
                continue
            break

    return normalize_comment_records(records)


async def scrape_facebook_comments_mobile(url):
    target_url = to_www_facebook_url(url)
    # Accumulate across all browser profiles instead of resetting per profile.
    all_unique_comments = []
    seen_global = set()

    for profile in MOBILE_BROWSER_PROFILES:
        runtime = launch_real_chrome_for_cdp(target_url, profile, mobile_mode=True)
        try:
            async with async_playwright() as p:
                browser = await p.chromium.connect_over_cdp(f"http://127.0.0.1:{runtime['port']}")
                context, page = await get_facebook_page_and_context(browser, target_url)
                await page.wait_for_load_state("domcontentloaded")
                await page.wait_for_timeout(1600)
                try:
                    await context.set_extra_http_headers({"Accept-Language": profile.get("locale", "fr-FR")})
                except Exception:
                    pass

                await close_facebook_popup_x(page)
                await try_select_all_comments(page)

                stable_rounds = 0
                max_stable_threshold = 40
                for _ in range(150):
                    await recover_mobile_post_page(page, target_url)
                    await close_facebook_popup_x(page)
                    await wait_for_facebook_loading_to_finish(page)

                    # Periodically try to find and click "view more" style buttons
                    try:
                        view_more_labels = [
                            "view more comments", "plus de commentaires", "afficher plus de commentaires", 
                            "view previous comments", "voir les commentaires précédents",
                            "réponse", "réponses", "reply", "replies", "afficher les", "view all", "plus de",
                            "voir plus", "voir tout"
                        ]
                        for label in view_more_labels:
                            btns = page.get_by_text(re.compile(label, re.I))
                            count = await btns.count()
                            if count > 0:
                                for btn_idx in range(min(count, 3)):
                                    btn = btns.nth(btn_idx)
                                    if await btn.is_visible():
                                        await btn.click(timeout=1000)
                                        await page.wait_for_timeout(800)
                                        logger.info(f"Clicked 'view more' button hit: {label}")
                                        break
                    except Exception:
                        pass

                    body_text = await page.locator("body").inner_text()
                    current_batch = extract_comments_from_body_text(body_text)
                    if len(current_batch) < 6:
                        dom_comments = await extract_structured_comments_from_page(page)
                        if len(dom_comments) > len(current_batch):
                            current_batch = dom_comments
                    
                    # Accumulate unique comments globally
                    new_found = 0
                    for c in current_batch:
                        key = (c["user"].lower(), c["text"].lower())
                        if key not in seen_global:
                            all_unique_comments.append(c)
                            seen_global.add(key)
                            new_found += 1
                    
                    if new_found > 0:
                        stable_rounds = 0
                        logger.info(f"Found {new_found} new unique comments (Total: {len(all_unique_comments)})")
                    else:
                        stable_rounds += 1

                    lowered_body = normalize_scraped_text(body_text).lower()
                    if any(marker in lowered_body for marker in FACEBOOK_END_MARKERS):
                        logger.info("Detected end-of-thread markers in Facebook mobile view; stopping scroll loop.")
                        break

                    viewport_height = profile["viewport"]["height"]
                    # Perform multiple small scrolls to trigger lazy loading better
                    for _ in range(2):
                        await page.mouse.wheel(0, int(viewport_height * 0.8))
                        await page.wait_for_timeout(800)
                    
                    # Force a JS scroll as well
                    await page.evaluate("window.scrollBy(0, 1000)")
                    await page.wait_for_timeout(1500)
                    await wait_for_facebook_loading_to_finish(page)

                    if any(marker in lowered_body for marker in FACEBOOK_GATE_MARKERS):
                        close_attempted = await close_facebook_popup_x(page)
                        logger.info(f"detected login gate; close attempted={close_attempted} via label-button")
                        await recover_mobile_post_page(page, target_url)

                    # Only stop if we've been stable for a long time AND we have at least some comments
                    # or if we've been stable for a VERY long time and have nothing.
                    if stable_rounds >= max_stable_threshold:
                        if len(all_unique_comments) > 25 or stable_rounds >= 60:
                            logger.info(f"Stabilized for {stable_rounds} rounds; stopping loop.")
                            break
                        else:
                            logger.info(f"Stable for {stable_rounds} rounds but only have {len(all_unique_comments)} comments; continuing search...")

                await browser.close()
        finally:
            cleanup_chrome_runtime(runtime)

    return all_unique_comments


async def _expand_and_collect(page, all_unique_comments, seen_global, max_rounds=150):
    """Shared expansion loop: click 'view more/replies', extract, scroll until
    no new comments appear. Works on the mobile and desktop Facebook views."""
    stable_rounds = 0
    for scroll_idx in range(max_rounds):
        # 1. Click "View more comments" / "X previous comments" / "Replies"
        more_selectors = [
            "Plus de commentaires", "View more comments", "voir les commentaires précédents",
            "previous comments", "réponses", "replies", "voir plus", "plus de",
            "afficher plus de commentaires", "view previous replies", "voir les réponses précédentes",
        ]
        found_button = False
        for label in more_selectors:
            try:
                btns = page.get_by_text(re.compile(label, re.I))
                count = await btns.count()
                if count > 0:
                    for i in range(min(count, 10)):
                        b = btns.nth(i)
                        if await b.is_visible():
                            await b.click(timeout=900)
                            await page.wait_for_timeout(450)
                            found_button = True
            except Exception:
                pass

        # 2. Extract using both DOM and Text heuristics
        batch = await extract_structured_comments_from_page(page)
        body_text = await page.locator("body").inner_text()
        text_batch = extract_comments_from_body_text(body_text)

        new_found = 0
        for c in (batch + text_batch):
            key = (c["user"].lower(), c["text"].lower())
            if key not in seen_global:
                all_unique_comments.append(c)
                seen_global.add(key)
                new_found += 1

        if new_found > 0:
            stable_rounds = 0
            logger.info(f"Scraper: {new_found} new (Total unique: {len(all_unique_comments)})")
        else:
            stable_rounds += 1

        lowered_body = body_text.lower()
        if any(marker in lowered_body for marker in FACEBOOK_END_MARKERS):
            logger.info("End-of-thread marker detected; stopping expansion.")
            break
        if stable_rounds >= 30 and len(all_unique_comments) > 0:
            logger.info(f"Stabilized for {stable_rounds} rounds; stopping expansion.")
            break
        if stable_rounds >= 60:
            logger.info("No comments found after long stabilization; stopping.")
            break

        # 3. Intelligent Scrolling
        if not found_button or scroll_idx % 2 == 0:
            try:
                await page.evaluate("window.scrollBy(0, 1200)")
            except Exception:
                pass
            await page.wait_for_timeout(700)

        if any(marker in lowered_body for marker in FACEBOOK_GATE_MARKERS):
            await close_facebook_popup_x(page)

    return all_unique_comments


async def scrape_facebook_comments_better_way(url):
    """
    A high-yield mobile-based scraper that uses Google Referer to bypass walls 
    and handles deep comment expansion via recursive button clicking.
    """
    logger.info(f"Using High-Yield 'Better Way' scraper for: {url}")
    target_url = to_m_facebook_url(url)
    all_unique_comments = []
    seen_global = set()

    runtime = {"display": maybe_start_virtual_display(1280, 800)}
    
    try:
        async with async_playwright() as p:
            browser = await p.chromium.launch(
                headless=True,
                args=[
                    "--no-sandbox", "--disable-setuid-sandbox", "--disable-dev-shm-usage",
                    "--disable-blink-features=AutomationControlled"
                ]
            )
            # Use high-reputation iPhone UA and Google Referer
            context = await browser.new_context(
                viewport={'width': 390, 'height': 844},
                user_agent="Mozilla/5.0 (iPhone; CPU iPhone OS 17_4 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.4 Mobile/15E148 Safari/604.1",
                extra_http_headers={"Referer": "https://www.google.com/"},
                locale="fr-FR"
            )
            page = await context.new_page()
            
            logger.info(f"Navigating to Mobile URL: {target_url}")
            await page.goto(target_url, wait_until="domcontentloaded", timeout=60000)
            await page.wait_for_timeout(2000)
            
            # Dismiss 'Open App' or generic popups if they exist
            await close_facebook_popup_x(page)

            # Early gate detection: anonymous FB often serves a login wall.
            try:
                early_text = normalize_scraped_text(await page.locator("body").inner_text()).lower()
                if any(marker in early_text for marker in FACEBOOK_GATE_MARKERS):
                    logger.warning("Better Way: login gate detected on first load.")
            except Exception:
                pass
            
            # Recursive expansion loop (shared helper)
            await _expand_and_collect(page, all_unique_comments, seen_global)

            await browser.close()
    except Exception as e:
        logger.error(f"High-Yield Error: {e}")
    finally:
        cleanup_chrome_runtime(runtime)
        
    return all_unique_comments


async def scrape_facebook_comments_mbasic(url):
    """
    Last-resort fallback using mbasic.facebook.com: server-rendered plain HTML
    with 'View more comments' pagination links. Often works when the JS-driven
    m/www views hit a login wall. No JavaScript extraction needed.
    """
    logger.info(f"Using mbasic fallback scraper for: {url}")
    parsed = urlparse(to_www_facebook_url(url))
    netloc = parsed.netloc.replace("www.", "mbasic.") if parsed.netloc.startswith("www.") else "mbasic." + parsed.netloc
    target_url = urlunparse((parsed.scheme or "https", netloc, parsed.path, parsed.params, parsed.query, ""))
    all_unique_comments = []
    seen_global = set()

    try:
        async with async_playwright() as p:
            browser = await p.chromium.launch(
                headless=True,
                args=["--no-sandbox", "--disable-setuid-sandbox", "--disable-dev-shm-usage",
                      "--disable-blink-features=AutomationControlled"]
            )
            context = await browser.new_context(
                viewport={'width': 320, 'height': 568},
                user_agent=("Mozilla/5.0 (Linux; Android 10; SM-G975F) AppleWebKit/537.36 "
                            "(KHTML, like Gecko) Chrome/124.0.0.0 Mobile Safari/537.36"),
                extra_http_headers={"Referer": "https://www.google.com/"},
                locale="fr-FR"
            )
            page = await context.new_page()
            await page.goto(target_url, wait_until="domcontentloaded", timeout=60000)
            await page.wait_for_timeout(2500)

            max_pages = 40
            for page_idx in range(max_pages):
                body_text = await page.locator("body").inner_text()
                batch = extract_comments_from_body_text(body_text)
                new_found = 0
                for c in batch:
                    key = (c["user"].lower(), c["text"].lower())
                    if key not in seen_global:
                        all_unique_comments.append(c)
                        seen_global.add(key)
                        new_found += 1
                if new_found:
                    logger.info(f"mbasic: {new_found} new (total {len(all_unique_comments)})")

                lowered = normalize_scraped_text(body_text).lower()
                if any(marker in lowered for marker in FACEBOOK_GATE_MARKERS):
                    logger.warning("mbasic: login gate detected; stopping.")
                    break

                # Follow the next 'View more comments' pagination link if present
                next_link = page.locator(
                    'a[href*=\"more\" i]', has_text=re.compile(
                        r"view more comments|voir plus de commentaires|afficher plus de commentaires|voir les commentaires suivants",
                        re.I)
                ).first
                try:
                    if await next_link.count():
                        href = await next_link.get_attribute("href")
                        if href:
                            await page.goto(urljoin("https://mbasic.facebook.com", href),
                                            wait_until="domcontentloaded", timeout=60000)
                            await page.wait_for_timeout(1500)
                            continue
                except Exception as e:
                    logger.debug(f"mbasic pagination step failed: {e}")
                break

            await browser.close()
    except Exception as e:
        logger.error(f"mbasic scraper error: {e}")

    return normalize_comment_records(all_unique_comments)


async def scrape_facebook_comments_logged_session(url):
    """Authenticated scrape via the dedicated EMODZ Chrome profile (FB session
    cookies). This is the high-reliability path: the page renders as for a real
    logged-in user, with full comment access and deep-thread expansion."""
    logger.info(f"Using logged-session scraper for: {url}")
    target_url = to_m_facebook_url(url)
    all_unique_comments = []
    seen_global = set()
    headless = os.environ.get("EMODZ_SESSION_HEADLESS", "1") != "0"

    try:
        runtime = await launch_session_chrome(target_url, headless=headless)
    except Exception as e:
        logger.error(f"Could not launch session Chrome: {e}")
        return all_unique_comments

    try:
        async with async_playwright() as p:
            browser = await p.chromium.connect_over_cdp(f"http://127.0.0.1:{runtime['port']}")
            if not await facebook_session_logged_in(browser):
                logger.warning("Session profile has no Facebook cookies; run the login step first.")
                await browser.close()
                return all_unique_comments
            context, page = await get_facebook_page_and_context(browser, target_url)
            await page.wait_for_load_state("domcontentloaded")
            await page.wait_for_timeout(2500)
            await close_facebook_popup_x(page)

            # Gate check: if even the session is gated (checkpoint etc.), bail out.
            body_text = normalize_scraped_text(await page.locator("body").inner_text()).lower()
            if any(marker in body_text for marker in FACEBOOK_GATE_MARKERS):
                logger.warning("Logged session still hit a login/checkpoint wall; trying mbasic via session next.")
                await browser.close()
                return all_unique_comments

            await _expand_and_collect(page, all_unique_comments, seen_global)
            await browser.close()
    except Exception as e:
        logger.error(f"Logged-session scraper error: {e}")
    finally:
        cleanup_chrome_runtime(runtime)

    return normalize_comment_records(all_unique_comments)


async def scrape_facebook_comments_mbasic_session(url):
    """mbasic.facebook.com pagination using the authenticated session profile.
    mbasic is the plain-HTML view; with valid cookies it lists comments with
    a 'View more comments' link, so we simply follow it page by page."""
    logger.info(f"Using mbasic + session scraper for: {url}")
    parsed = urlparse(to_www_facebook_url(url))
    netloc = parsed.netloc.replace("www.", "mbasic.") if parsed.netloc.startswith("www.") else "mbasic." + parsed.netloc
    target_url = urlunparse((parsed.scheme or "https", netloc, parsed.path, parsed.params, parsed.query, ""))
    all_unique_comments = []
    seen_global = set()
    headless = os.environ.get("EMODZ_SESSION_HEADLESS", "1") != "0"

    try:
        runtime = await launch_session_chrome(target_url, headless=headless)
    except Exception as e:
        logger.error(f"Could not launch session Chrome: {e}")
        return all_unique_comments

    try:
        async with async_playwright() as p:
            browser = await p.chromium.connect_over_cdp(f"http://127.0.0.1:{runtime['port']}")
            if not await facebook_session_logged_in(browser):
                logger.warning("Session profile has no Facebook cookies; mbasic session scrape aborted.")
                await browser.close()
                return all_unique_comments
            context, page = await get_facebook_page_and_context(browser, target_url)
            await page.wait_for_load_state("domcontentloaded")
            await page.wait_for_timeout(2000)

            max_pages = 60
            for page_idx in range(max_pages):
                body_text = await page.locator("body").inner_text()
                batch = extract_comments_from_body_text(body_text)
                new_found = 0
                for c in batch:
                    key = (c["user"].lower(), c["text"].lower())
                    if key not in seen_global:
                        all_unique_comments.append(c)
                        seen_global.add(key)
                        new_found += 1
                if new_found:
                    logger.info(f"mbasic+session: {new_found} new (total {len(all_unique_comments)})")

                lowered = normalize_scraped_text(body_text).lower()
                if any(marker in lowered for marker in FACEBOOK_GATE_MARKERS):
                    logger.warning("mbasic+session: login gate detected; stopping.")
                    break

                next_link = page.locator(
                    'a[href*="story.php"], a[href*="more"]',
                    has_text=re.compile(
                        r"view more comments|voir plus de commentaires|afficher plus de commentaires|voir les commentaires suivants",
                        re.I)
                ).first
                try:
                    if await next_link.count():
                        href = await next_link.get_attribute("href")
                        if href:
                            await page.goto(urljoin("https://mbasic.facebook.com", href),
                                            wait_until="domcontentloaded", timeout=60000)
                            await page.wait_for_timeout(1500)
                            continue
                except Exception as e:
                    logger.debug(f"mbasic pagination step failed: {e}")
                break

            await browser.close()
    except Exception as e:
        logger.error(f"mbasic+session scraper error: {e}")
    finally:
        cleanup_chrome_runtime(runtime)

    return normalize_comment_records(all_unique_comments)


async def scrape_and_extract_comments(url, use_session=False):
    logger.info(f"Starting scrape_and_extract_comments for URL: {url} (use_session={use_session})")
    url = (url or "").strip()

    if "facebook.com" not in url and "fb.com" not in url:
        return json.dumps({"comments": [], "error": "Only Facebook post URLs are supported right now. Paste a public Facebook post permalink (facebook.com/.../posts/... or permalink.php?story_fbid=...)."})

    try:
        comments = []

        # 0. Authenticated session path (most reliable; works on gated posts)
        if use_session:
            logged = await ensure_facebook_logged_session()
            if logged:
                comments = await scrape_facebook_comments_logged_session(url)
                if not comments or len(comments) < 5:
                    comments = await scrape_facebook_comments_mbasic_session(url)
            else:
                logger.warning("Facebook login was not completed; falling back to anonymous scraping.")

        # 1. Primary anonymous: Playwright mobile-view "Better Way"
        if not comments or len(comments) < 5:
            comments = await scrape_facebook_comments_better_way(url)

        # 2. Fallback: mbasic plain HTML (server-rendered, no JS needed)
        if not comments or len(comments) < 5:
            logger.info("Better Way yielded too few; attempting mbasic fallback...")
            mbasic_comments = await scrape_facebook_comments_mbasic(url)
            if mbasic_comments and len(mbasic_comments) > len(comments or []):
                comments = mbasic_comments

        # 3. Fallback: real Chrome CDP mobile profile (last resort, slower)
        if not comments or len(comments) < 5:
            logger.info("mbasic yielded too few; attempting Chrome CDP mobile fallback...")
            mobile_comments = await scrape_facebook_comments_mobile(url)
            if mobile_comments and len(mobile_comments) > len(comments or []):
                comments = mobile_comments

        if comments:
            logger.info(f"Facebook extraction complete: {len(comments)} comments total.")
            return json.dumps({"comments": comments, "error": None})

        return json.dumps({
            "comments": [],
            "error": (
                "No comments could be extracted. Facebook often blocks anonymous scraping behind a login wall. "
                "Make sure the post is PUBLIC and the URL is a direct post permalink. "
                "If the post is public but still blocked, open it in your logged-in Chrome browser and try again "
                "— the scraper will reuse an attached Chrome session when available."
            ),
        })
    except Exception as e:
        logger.exception(f"Scrape execution error: {e}")
        return json.dumps({"comments": [], "error": f"Scraping failed: {e}"})


EMOTION_META = {
    'Satisfaction':        {'emoji': '😊', 'color': '#22c55e'},
    'Frustration':         {'emoji': '😤', 'color': '#f97316'},
    'Urgency':             {'emoji': '🚨', 'color': '#ef4444'},
    'Sarcasm':             {'emoji': '😏', 'color': '#a855f7'},
    'Inquiry':             {'emoji': '🤔', 'color': '#3b82f6'},
    'Disappointment':      {'emoji': '😞', 'color': '#64748b'},
    'Gratitude':           {'emoji': '🙏', 'color': '#10b981'},
    'Anger':               {'emoji': '😡', 'color': '#dc2626'},
    'Confusion':           {'emoji': '😕', 'color': '#eab308'},
    'Suggestion / Feedback': {'emoji': '💡', 'color': '#06b6d4'},
    'Humor / Joking':      {'emoji': '😂', 'color': '#f59e0b'},
}

PREMIUM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800;900&family=Inter:wght@300;400;500;600;700&family=Noto+Sans+Arabic:wght@300;400;500;600;700;800;900&display=swap');

:root {
    --bg-dark: #0a0a0a;
    --sidebar-bg: #111111;
    --card-bg: rgba(255, 255, 255, 0.03);
    --border-color: rgba(255, 255, 255, 0.08);
    --accent-color: #ffffff;
    --text-primary: #f0f0f0;
    --text-secondary: #9ca3af;
    --primary-font: 'Inter', 'Noto Sans Arabic', sans-serif;
    --heading-font: 'Outfit', 'Noto Sans Arabic', sans-serif;
}

/* Global Reset & Typography */
html, body, .stApp, .stMarkdown, .stText, p, h1, h2, h3, h4, h5, h6, li, label, .stSidebar, .stButton button, .stTextInput input, .stTextArea textarea, .stSelectbox {
    font-family: var(--primary-font) !important;
}

/* Allow Material Icons to render correctly */
.material-symbols-rounded, .material-icons, span[class*="icon"], span[class*="material"], [data-testid="collapsedControl"] span {
    font-family: 'Material Symbols Rounded', 'Material Icons', sans-serif !important;
}

.stApp {
    background: var(--bg-dark);
    color: var(--text-primary);
}

/* Sidebar Styling */
[data-testid="stSidebar"] {
    background-color: var(--sidebar-bg);
    border-right: 1px solid var(--border-color);
}
[data-testid="stSidebar"] section {
    padding-top: 2rem;
}

/* Content Width & Alignment */
.block-container {
    max-width: 900px !important;
    padding-top: 4rem !important;
}

/* Sophisticated Header */
.local-badge {
    display: inline-block;
    background: rgba(34, 197, 94, 0.1);
    border: 1px solid rgba(34, 197, 94, 0.2);
    color: #4ade80;
    padding: 2px 10px;
    border-radius: 4px;
    font-size: 0.65rem;
    font-weight: 700;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    margin-bottom: 1.5rem;
}
.top-kicker {
    font-size: 0.7rem;
    color: var(--text-secondary);
    text-transform: uppercase;
    letter-spacing: 0.3em;
    font-weight: 600;
    margin-bottom: 0.5rem;
    text-align: center;
}
.gradient-title {
    font-family: var(--heading-font) !important;
    font-size: 4rem;
    font-weight: 800;
    letter-spacing: -2px;
    line-height: 1;
    margin-bottom: 0.75rem;
    text-align: center;
    color: #ffffff;
}
.subtitle {
    font-size: 0.9rem;
    color: var(--text-secondary);
    text-align: center;
    max-width: 600px;
    margin: 0 auto 3rem;
    line-height: 1.5;
}

/* Tabs UI */
.stTabs [data-baseweb="tab-list"] {
    gap: 1rem;
    border-bottom: 1px solid var(--border-color);
    margin-bottom: 2rem;
}
.stTabs [data-baseweb="tab"] {
    height: 45px;
    background-color: transparent !important;
    border: none !important;
    color: var(--text-secondary) !important;
    font-weight: 600 !important;
    font-size: 0.85rem !important;
    padding: 0 1.5rem;
}
.stTabs [aria-selected="true"] {
    color: #ffffff !important;
    border-bottom: 2px solid #ffffff !important;
}

/* Refined Form Controls */
.stTextInput input, .stTextArea textarea {
    background: rgba(255, 255, 255, 0.04) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: 6px !important;
    color: #ffffff !important;
    padding: 12px 16px !important;
    font-size: 0.95rem !important;
}
.stTextInput label, .stTextArea label {
    font-size: 0.85rem !important;
    font-weight: 600 !important;
    color: #ffffff !important;
    margin-bottom: 8px !important;
}

/* Premium Primary Button */
.stButton button[kind="primary"] {
    background: #ffffff !important;
    color: #000000 !important;
    border-radius: 6px !important;
    padding: 10px 24px !important;
    font-weight: 700 !important;
    font-size: 0.85rem !important;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    width: 100%;
    margin-top: 1rem;
    border: none !important;
    transition: transform 0.2s;
}
.stButton button[kind="primary"]:hover {
    transform: translateY(-1px);
    background-color: #f3f4f6 !important;
}

/* Sidebar Info Cards */
.info-box {
    background: rgba(255, 255, 255, 0.03);
    border: 1px solid var(--border-color);
    padding: 1.25rem;
    border-radius: 8px;
    margin-bottom: 1rem;
}
.info-title {
    font-size: 0.7rem;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: #ffffff;
    margin-bottom: 0.75rem;
    display: flex;
    align-items: center;
    gap: 8px;
}
.info-content {
    font-size: 0.8rem;
    color: var(--text-secondary);
    line-height: 1.5;
}

/* Analysis KPIs */
.kpi-row {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
    gap: 1rem;
    margin: 3rem 0;
}
.kpi-card {
    background: rgba(255, 255, 255, 0.02);
    border: 1px solid var(--border-color);
    padding: 1.5rem;
    border-radius: 8px;
    text-align: center;
}
.kpi-value {
    font-size: 2.5rem !important;
    font-weight: 800 !important;
    color: #ffffff !important;
}
.kpi-label {
    font-size: 0.65rem !important;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: var(--text-secondary) !important;
    margin-top: 0.5rem;
    font-weight: 600 !important;
}

/* Section Dividers */
.section-title {
    font-size: 0.75rem !important;
    font-weight: 700 !important;
    text-transform: uppercase;
    letter-spacing: 0.15em;
    color: #6b7280 !important;
    margin: 4rem 0 1.5rem;
    padding-bottom: 0.75rem;
    border-bottom: 1px solid var(--border-color);
}
/* Premium Comment Cards */
.comment-card {
    background: rgba(255, 255, 255, 0.03);
    border: 1px solid rgba(255, 255, 255, 0.05);
    border-radius: 4px;
    padding: 20px;
    margin-bottom: 16px;
    transition: background 0.2s;
}
.comment-card:hover {
    background: rgba(255, 255, 255, 0.05);
}
.comment-header {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    margin-bottom: 12px;
}
.comment-time {
    font-size: 0.75rem;
    color: #666;
    font-family: var(--primary-font);
    letter-spacing: 0.05em;
}
.comment-badges {
    display: flex;
    gap: 8px;
}
.status-badge {
    padding: 4px 10px;
    border-radius: 4px;
    font-size: 0.7rem;
    font-weight: 700;
    text-transform: uppercase;
}
.comment-body {
    color: #ffffff;
    font-size: 1.05rem;
    line-height: 1.6;
    direction: auto;
}
</style>
"""


def run_emotion_analysis(comments_data, tokenizer, model):
    # First pass: normalize/filter, collecting valid texts so inference can be
    # batched (one forward pass per 32 comments instead of one per comment).
    valid = []
    for idx, item in enumerate(comments_data):
        if isinstance(item, dict):
            text = item.get("text", "")
            timestamp = item.get("timestamp", "Unknown")
            user = item.get("user", "")
        else:
            text = str(item)
            timestamp = "Unknown"
            user = ""
            
        text = clean_comment_text(text)
        if not text or not text.strip():
            continue
        if looks_like_profile_name_only(text, user=user):
            logger.info(f"Skipping name-only candidate at position {idx+1}: {text}")
            continue
        valid.append({"text": text, "timestamp": timestamp, "user": user})

    emotions = predict_emotions_batch([v["text"] for v in valid], tokenizer, model)

    results = []
    for v, emotion in zip(valid, emotions):
        is_high_priority = emotion in HIGH_PRIORITY_EMOTIONS
        results.append({
            "Timestamp": v["timestamp"],
            "Comment": v["text"],
            "Emotion": emotion,
            "High Priority": "🚨 YES" if is_high_priority else "NO"
        })
    return results

def format_ai_brief_error(error):
    message = str(error)
    lowered = message.lower()
    if "memory layout cannot be allocated" in lowered or "out of memory" in lowered:
        return "⚠️ Could not generate AI brief: Ollama is running, but the local model ran out of memory. Close other heavy apps, restart Ollama, or use a smaller Ollama model."
    if "apiconnectionerror" in lowered or "connection refused" in lowered or "failed to connect" in lowered:
        return "⚠️ Could not generate AI brief: Ollama is not reachable on http://localhost:11434."
    return f"⚠️ Could not generate AI brief: {message}"

def generate_executive_brief_stream(df):
    """
    Generates a 3-sentence summary of the comments using Ollama/Gemma3 with streaming support.
    """
    try:
        top_issues_all = df[df["High Priority"] == "🚨 YES"]["Comment"].tolist()
        general_all = df["Comment"].tolist()
        
        # Model preference: small quantized models are far faster on laptop
        # CPUs/GPUs with small VRAM (MX150 2GB cannot fit gemma3:4b in VRAM).
        # Override with the EMODZ_OLLAMA_MODEL environment variable.
        ollama_model = os.environ.get("EMODZ_OLLAMA_MODEL", "gemma3:1b")
        # Optimized attempts: Start with reasonable context, then shrink.
        # Candidate models: preferred model first, then known-good fallbacks
        # already present locally, so the brief works even if only 4b is pulled.
        model_candidates = [ollama_model]
        for fallback in ("gemma3:1b", "gemma3:4b"):
            if fallback not in model_candidates:
                model_candidates.append(fallback)
        attempts = [
            {"top_n": 6, "general_n": 10, "num_ctx": 512},
            {"top_n": 3, "general_n": 5, "num_ctx": 512},
        ]
        
        for attempt in attempts:
            top_issues = top_issues_all[:attempt["top_n"]]
            general = general_all[:attempt["general_n"]]
            
            prompt = (
                "You are an expert Social Media Sentiment Analyst for the Algerian market. "
                "Write a strict 3-sentence executive brief based on these comments. "
                "CRITICAL: Start your response IMMEDIATELY with the first sentence of the brief. "
                "DO NOT include any introductory phrases like 'Here is the brief' or 'Analyzing the sentiment'. "
                "Mention the main source of frustration or anger if present, the overall sentiment, "
                "and one short business takeaway. Keep it concise and professional.\n\n"
                f"High Priority Comments: {top_issues}\n"
                f"General Comments: {general}"
            )
            
            for candidate in model_candidates:
                try:
                    # Use litellm with stream=True
                    response = litellm.completion(
                        model=f"ollama/{candidate}",
                        messages=[{"role": "user", "content": prompt}],
                        api_base="http://localhost:11434",
                        num_ctx=attempt["num_ctx"],
                        stream=True,
                        timeout=35 # Fast failover if model is hanging
                    )
                    got_content = False
                    for chunk in response:
                        content = chunk.choices[0].delta.content
                        if content:
                            got_content = True
                            yield content
                    if got_content:
                        return # Successful completion
                    logger.warning(f"AI brief: model {candidate} returned no content; trying next candidate.")
                except Exception as error:
                    logger.warning(f"AI brief attempt failed (model={candidate}, ctx={attempt['num_ctx']}): {error}")
            if attempt == attempts[-1]:
                yield f"Analysis partially failed: No local Ollama model answered (tried: {', '.join(model_candidates)})."
                return
    except Exception as e:
        logger.error(f"Error in streaming AI Brief: {e}")
        yield "An unexpected error occurred during AI analysis."


def render_results(results):
    if not results:
        st.warning("No comments to display.")
        return

    df_base = pd.DataFrame(results)
    
    # ── Interactive Sidebar Filters ────────────────────────────────────────
    st.sidebar.markdown("""
        <div style='background:rgba(255,255,255,0.03); padding:16px; border-radius:12px; border:1px solid rgba(255,255,255,0.1); margin-bottom:20px;'>
            <div style='font-weight:700; color:#fff; font-size:0.9rem; margin-bottom:12px;'>🔍 INSIGHT FILTERS</div>
        </div>
    """, unsafe_allow_html=True)
    
    with st.sidebar:
        # 1. Emotion Filter
        emotions_available = sorted(df_base["Emotion"].unique().tolist())
        selected_emotions = st.multiselect("Filter by Emotion:", emotions_available, default=emotions_available)
        
        # 2. Priority Filter
        prio_only = st.toggle("🚨 High Priority Only", value=False)
        
        # 3. Keyword Search
        search_query = st.text_input("Find in comments...", placeholder="e.g. 'Ramy', 'Sucre'")

    # Apply Filters
    df = df_base[df_base["Emotion"].isin(selected_emotions)].copy()
    if prio_only:
        df = df[df["High Priority"] == "🚨 YES"]
    if search_query:
        df = df[df["Comment"].str.contains(search_query, case=False, na=False)]

    if df.empty:
        st.info("No comments match your current filters. Try broadening your search!")
        return

    logger.info(f"Rendering {len(df)} filtered results.")

    high_prio_count = (df["High Priority"] == "🚨 YES").sum()
    top_emotion = df["Emotion"].value_counts().index[0] if len(df) > 0 else "N/A"
    top_meta = EMOTION_META.get(top_emotion, {'emoji': '❓', 'color': '#94a3b8'})

    # ── KPI Cards ──────────────────────────────────────────────────────────
    st.markdown(f"""
    <div class="kpi-row">
        <div class="kpi-card">
            <div class="kpi-value">{len(df)}</div>
            <div class="kpi-label">Total Comments</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-value" style="color:#ffffff;">{high_prio_count}</div>
            <div class="kpi-label">High Priority</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-value">{top_meta['emoji']}</div>
            <div class="kpi-label">Top: {top_emotion}</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-value">{df['Emotion'].nunique()}</div>
            <div class="kpi-label">Emotions</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── AI Executive Brief ──────────────────────────────────────────────────
    st.markdown('<div class="section-title">AI Executive Brief</div>', unsafe_allow_html=True)
    if st.button("Generate Summary", type="primary"):
        container = st.empty()
        # Custom briefing box styling
        container.markdown("""
            <div style="background:#181818; border:1px solid #333; padding:32px 40px; margin-bottom:2rem;">
                <div id="brief-content" style="color:#d0d0d0; font-size:0.95rem; line-height:1.8; font-family:serif; font-style:italic;">
                    Synthesizing trends...
                </div>
            </div>
        """, unsafe_allow_html=True)
        
        full_response = ""
        # Implementation of streaming display
        for chunk in generate_executive_brief_stream(df):
            full_response += chunk
            container.markdown(f"""
                <div style="background:#181818; border:1px solid #333; padding:32px 40px; margin-bottom:2rem;">
                    <div style="color:#d0d0d0; font-size:0.95rem; line-height:1.8; font-family:serif; font-style:italic;">
                        "{full_response}"
                    </div>
                </div>
            """, unsafe_allow_html=True)

    # ── Charts ─────────────────────────────────────────────────────────────
    emotion_counts = df['Emotion'].value_counts().reset_index()
    emotion_counts.columns = ['Emotion', 'Count']
    chart_colors = {e: EMOTION_META.get(e, {}).get('color', '#6366f1') for e in emotion_counts['Emotion']}

    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown('<div class="section-title">Distribution</div>', unsafe_allow_html=True)
        fig_donut = px.pie(
            emotion_counts, names='Emotion', values='Count',
            hole=0.65, color='Emotion',
            color_discrete_map=chart_colors
        )
        fig_donut.update_traces(
            textposition='inside', 
            textinfo='label+percent',
            insidetextorientation='radial',
            marker=dict(line=dict(color='#121212', width=4)),
            hovertemplate="<b>%{label}</b><br>Count: %{value}<extra></extra>"
        )
        fig_donut.update_layout(
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            font_color='#ffffff', 
            font_family='Inter',
            showlegend=False,
            margin=dict(t=10, b=10, l=10, r=10),
            height=340
        )
        st.plotly_chart(fig_donut, use_container_width=True)

    with col2:
        st.markdown('<div class="section-title">Volume</div>', unsafe_allow_html=True)
        fig_bar = px.bar(
            emotion_counts, x='Count', y='Emotion', orientation='h',
            color='Emotion',
            color_discrete_map=chart_colors
        )
        fig_bar.update_traces(
            marker_line_width=0, opacity=1.0,
            hovertemplate="<b>%{y}</b>: %{x}<extra></extra>"
        )
        fig_bar.update_layout(
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            font_color='#aaaaaa', font_family='Inter',
            showlegend=False,
            yaxis=dict(autorange="reversed", title="", showgrid=False),
            xaxis=dict(title="", showgrid=True, gridcolor='#333333'),
            margin=dict(t=10, b=10, l=10, r=20),
            height=340
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    # ── Premium Comment List (Cards) ───────────────────────────────────────
    st.markdown('<div class="section-title">Analysis Stream</div>', unsafe_allow_html=True)
    for _, row in df.iterrows():
        meta = EMOTION_META.get(row['Emotion'], {'emoji': '💬', 'color': '#6366f1'})
        border_style = "border-left: 4px solid #ef4444;" if row["High Priority"] == "🚨 YES" else "border-left: 2px solid #333;"
        
        timestamp = str(row.get('Timestamp', 'Unknown'))
        comment_text = html_lib.escape(str(row.get('Comment', '')))
        
        # Build the card HTML as a single clean string to prevent MD interference
        card_html = f"""<div class="comment-card" style="{border_style}">
<div class="comment-header">
<div class="comment-time">{timestamp}</div>
<div class="comment-badges">
<span class="status-badge" style="background:{meta['color']}22; color:{meta['color']}; border:1px solid {meta['color']}44;">{meta['emoji']} {row['Emotion']}</span>
{"<span class='status-badge' style='background:#ef444422; color:#ef4444; border:1px solid #ef444444;'>🚨 PRIORITY</span>" if row["High Priority"] == "🚨 YES" else ""}
</div>
</div>
<div class="comment-body">{comment_text}</div>
</div>"""
        st.markdown(card_html, unsafe_allow_html=True)

    # ── Download ───────────────────────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    csv_data = df.to_csv(index=False).encode('utf-8')
    st.download_button("⬇️ Download Results as CSV", csv_data, "emodz_results.csv", "text/csv")


def main():
    st.markdown(PREMIUM_CSS, unsafe_allow_html=True)

    # Sidebar
    with st.sidebar:
        st.markdown("""
        <div style='text-align:center;padding:16px 0 24px;'>
            <div style='font-size:2.5rem;margin-bottom:8px;'>🇩🇿</div>
            <div style='font-size:1.4rem;font-weight:800;color:#ffffff;font-family:"Outfit";letter-spacing:-0.5px;'>EMODZ</div>
            <div style='font-size:0.7rem;color:#888;text-transform:uppercase;letter-spacing:0.1em;font-weight:600;'>Algerian Sentiment Hub</div>
        </div>
        
        <div class="info-box">
            <div class="info-title">🛡️ Privacy & Security</div>
            <div class="info-content">
                <b>Local-First Architecture:</b> This application leverages a self-hosted AI stack. 
                All data, including comments and sentiment logs, is processed within a secure 
                local environment. No data is shared with external third-party clouds or AI APIs.
            </div>
        </div>

        <div class="info-box">
            <div class="info-title">📊 Description</div>
            <div class="info-content">
                Advanced social intelligence platform tailored for the Algerian digital landscape. 
                Analyze public sentiment across digital platforms using <b>DziriBERT</b> for nuanced emotion detection 
                in Darija, Arabic, and French.
            </div>
        </div>

        <hr style='border-color:rgba(255,255,255,0.05);margin:24px 0;'>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div style='font-size:0.75rem; color:#aaa;'>
            <p><b>Core Stack:</b></p>
            <ul style='list-style-type:none; padding:0;'>
                <li>🧠 DziriBERT (Local)</li>
                <li>🤖 Gemma 3 (Local, via Ollama)</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    # Header
    st.markdown("""
    <div style='text-align:center;'>
        <div class='local-badge'>● Local Mode Active</div>
    </div>
    <div class='top-kicker'>Social Content Analytics</div>
    <div class='gradient-title'>EMODZ</div>
    <div class='subtitle'>The definitive sentiment analysis engine for Algerian social media</div>
    """, unsafe_allow_html=True)

    # Load model
    with st.spinner("Loading offline AI engine..."):
        try:
            tokenizer, model, _model_device = load_local_model()
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            st.error(f"Error loading local model from ./saved_model: {e}")
            return

    tab1, tab2 = st.tabs(["🌐  Scrape from URL", "📋  Manual Input / CSV Upload"])

    # ── TAB 1: URL scraping ───────────────────────────────────────────────
    with tab1:
        st.markdown("Enter a **public post permalink** to auto-scrape and analyze comments.")
        url_input = st.text_input("Post URL:", key="url_input",
                                   placeholder="https://www.facebook.com/permalink.php?story_fbid=...")
        use_session = st.toggle("🔐 Use my Facebook session (recommended — reads posts behind login walls)",
                                value=True, key="use_fb_session",
                                help="First use: a Chrome window opens — log into Facebook once. The session is saved in a dedicated EMODZ profile and reused for all future scrapes. Nothing is sent anywhere: it stays on this machine.")
        start_analysis = st.button("🔍 Scrape & Analyse", type="primary", key="btn_url")

        if start_analysis and url_input:
            with st.status("Scraping page and analysing sentiments...", expanded=True) as status:
                try:
                    if use_session:
                        st.write("🔐 Facebook session mode: if a Chrome window opens, log into Facebook once — scraping starts automatically after login...")
                    st.write("Launching a full browser-driven scraper and extracting comments from the live page DOM...")
                    extracted_json_str = asyncio.run(scrape_and_extract_comments(url_input, use_session=use_session))
                    clean = (extracted_json_str or "").strip().lstrip("```json").lstrip("```").rstrip("```").strip()
                    payload = json.loads(clean) if clean else None
                    # New dict format {comments, error}; still accepts bare lists
                    # for backward compatibility.
                    if isinstance(payload, dict):
                        comments_list = payload.get("comments", [])
                        scrape_error = payload.get("error")
                    elif isinstance(payload, list):
                        comments_list = payload
                        scrape_error = None
                    else:
                        comments_list, scrape_error = [], "Scraping returned no data."
                    if scrape_error:
                        status.update(label="No content extracted.", state="error")
                        st.warning(scrape_error)
                        return
                    if not isinstance(comments_list, list) or len(comments_list) == 0:
                        status.update(label="No comments found.", state="error")
                        st.warning("Page was found but no comments were identified.")
                        return
                    st.write(f"Running DziriBERT on {len(comments_list)} comments...")
                    data_payload = [
                        {
                            "text": item.get("text", str(item)),
                            "timestamp": item.get("timestamp", "Unknown"),
                            "user": item.get("user", ""),
                        }
                        for item in comments_list
                    ]
                    results = run_emotion_analysis(data_payload, tokenizer, model)
                    st.session_state['results'] = results
                    status.update(label=f"Done! Analysed {len(results)} comments.", state="complete", expanded=False)
                except Exception as e:
                    logger.exception(f"Unexpected error: {e}")
                    status.update(label=f"Analysis failed. Is Ollama running?", state="error")
                    st.error(f"Error during extraction or classification: {e}")
                    st.info("Make sure you have Ollama installed and running. Recommended fast model for this machine: `ollama run gemma3:1b` (override with the EMODZ_OLLAMA_MODEL environment variable).")

    # ── TAB 2: Manual + CSV ───────────────────────────────────────────────
    with tab2:
        st.markdown("Analyse comments **without scraping** — paste them or upload a CSV.")
        input_method = st.radio("Input method:", ["✏️ Type / Paste Comments", "📂 Upload CSV File"], horizontal=True)

        comments_texts = []
        run_analysis = False

        if input_method == "✏️ Type / Paste Comments":
            manual_text = st.text_area(
                "One comment per line:",
                height=220,
                placeholder="طبيعي مكش تجيبه؟\nبتوفيق انشاء الله\nC'est vraiment bien!"
            )
            if st.button("🔍 Analyse Comments", type="primary", key="btn_manual"):
                comments_texts = [{"text": l.strip(), "timestamp": "Unknown"} for l in manual_text.splitlines() if l.strip()]
                run_analysis = True

        else:
            uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"])
            if uploaded_file:
                try:
                    df_csv = pd.read_csv(uploaded_file)
                    st.success(f"Loaded {len(df_csv)} rows — columns: {list(df_csv.columns)}")
                    col_name = None
                    for c in ["comment", "comments", "text", "Comment", "Comments", "Text", "تعليق", "تعليقات"]:
                        if c in df_csv.columns:
                            col_name = c
                            break
                    if not col_name:
                        col_name = st.selectbox("Which column contains the comments?", df_csv.columns.tolist())
                    if col_name:
                        st.info(f"Using column: **{col_name}**")
                        st.dataframe(df_csv[[col_name]].head(8), width='stretch')
                        
                        date_col = None
                        for c in ["date", "time", "timestamp", "Date", "Time", "Timestamp", "تاريخ"]:
                            if c in df_csv.columns:
                                date_col = c
                                st.info(f"Auto-detected time column: **{date_col}**")
                                break
                                
                        if st.button("🔍 Analyse CSV", type="primary", key="btn_csv"):
                            comments_texts = []
                            for _, row in df_csv.iterrows():
                                if pd.notnull(row[col_name]):
                                    comments_texts.append({
                                        "text": str(row[col_name]),
                                        "timestamp": str(row[date_col]) if date_col and pd.notnull(row[date_col]) else "Unknown"
                                    })
                            run_analysis = True
                except Exception as e:
                    st.error(f"Error reading CSV: {e}")

        if run_analysis and comments_texts:
            with st.spinner(f"Predicting emotions for {len(comments_texts)} comments..."):
                results = run_emotion_analysis(comments_texts, tokenizer, model)
                st.session_state['results'] = results
            st.success(f"✅ Analysed {len(results)} comments.")
        elif run_analysis and not comments_texts:
            st.warning("No comments found. Please paste some text or upload a valid CSV.")

    if 'results' in st.session_state and st.session_state['results']:
        render_results(st.session_state['results'])

if __name__ == "__main__":
    main()
