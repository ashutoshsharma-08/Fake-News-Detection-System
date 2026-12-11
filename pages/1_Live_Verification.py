import os
import re
import json
import time
from datetime import date

import requests
import streamlit as st

st.set_page_config(page_title="Live Verification", page_icon="🌐", layout="centered")

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
# Tried in order; the first one that exists for your key is used.
DEFAULT_MODELS = ["gemini-2.5-flash", "gemini-flash-latest", "gemini-2.0-flash"]
MAX_CHECKS_PER_SESSION = 10


# ---------- helpers ----------
def get_key(name: str) -> str:
    try:
        if name in st.secrets:
            return st.secrets[name]
    except Exception:
        pass
    return os.environ.get(name, "")


def parse_json_block(text: str) -> dict:
    text = re.sub(r"```(?:json)?", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("no json")
    return json.loads(text[start:end + 1])


def ai_verify(claim: str, key: str) -> dict:
    """Gemini + Google Search grounding: checks the claim against live web results."""
    prompt = f"""Today's date is {date.today().isoformat()}.
You are a careful fact-checker. Use Google Search to verify the news claim below
against reputable outlets, official sources and fact-checking organisations.
Prefer several independent sources. Do not trust a single low-quality site.

NEWS CLAIM:
\"\"\"{claim}\"\"\"

Reply with ONLY a JSON object (no markdown, no extra text) in this shape:
{{
  "verdict": "REAL" | "FAKE" | "MISLEADING" | "UNVERIFIED",
  "confidence": <integer 0-100>,
  "summary": "<2-4 sentence explanation in simple English>",
  "evidence": ["<key finding 1>", "<key finding 2>"],
  "red_flags": ["<sensational wording, no named source, etc. if any>"]
}}
Use UNVERIFIED when reputable sources neither confirm nor refute the claim."""

    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "tools": [{"google_search": {}}],
        "generationConfig": {"temperature": 0.2},
    }
    headers = {"x-goog-api-key": key, "Content-Type": "application/json"}

    models = [m for m in [get_key("GEMINI_MODEL")] if m] + DEFAULT_MODELS
    data, grounded, last_429, search_err = None, True, "", ""
    # First try WITH Google Search. If every model is out of quota, retry WITHOUT search.
    for use_search in (True, False):
        req = body
        if not use_search:
            req = {k: v for k, v in body.items() if k != "tools"}
            note = ("\n\n(Web search is unavailable right now. Answer from your own knowledge, "
                    "and lower your confidence for anything recent.)")
            req["contents"] = [{"parts": [{"text": prompt + note}]}]
        for model in models:
            r = None
            for attempt in range(2):  # Google sometimes answers 503 "high demand": wait, retry once
                r = requests.post(GEMINI_URL.format(model=model), headers=headers, json=req, timeout=90)
                if r.status_code in (500, 502, 503, 504) and attempt < 1:
                    time.sleep(4)
                    continue
                break
            if r.status_code == 200:
                data, grounded = r.json(), use_search
                break
            if r.status_code == 404:  # model name not available -> try the next one
                continue
            if r.status_code in (429, 500, 502, 503, 504):  # busy or quota used up -> try the next one
                try:
                    last_429 = r.json()["error"]["message"][:300]
                except Exception:
                    last_429 = r.text[:300]
                continue
            raise RuntimeError(f"Gemini API error {r.status_code}: {r.text[:300]}")
        if data is not None:
            break
        if use_search:
            search_err = last_429
    if data is None:
        if last_429:
            raise RuntimeError(f"Gemini is busy or its free limit is reached. "
                               f"Please try again in a minute. Google says: {last_429}")
        raise RuntimeError("No Gemini model was available for this API key.")

    cand = (data.get("candidates") or [{}])[0]
    parts = cand.get("content", {}).get("parts", [])
    text = "".join(p.get("text", "") for p in parts)

    # real source links come from Google's grounding metadata, not from the model's text
    sources, seen = [], set()
    for ch in cand.get("groundingMetadata", {}).get("groundingChunks", []):
        web = ch.get("web", {})
        uri = web.get("uri")
        if uri and uri not in seen:
            seen.add(uri)
            sources.append({"title": web.get("title") or uri, "url": uri})

    try:
        result = parse_json_block(text)
    except Exception:
        result = {"verdict": "UNVERIFIED", "confidence": 0,
                  "summary": text.strip() or "The model returned no answer.",
                  "evidence": [], "red_flags": []}
    result["sources"] = sources
    result["grounded"] = grounded
    result["search_error"] = search_err
    if not grounded:  # an answer from memory must not claim near-certainty
        try:
            result["confidence"] = min(int(result.get("confidence", 0)), 70)
        except (TypeError, ValueError):
            result["confidence"] = 0
    return result


def google_fact_check(query: str, key: str):
    """Published fact-checks (Snopes, PolitiFact, AFP, BOOM ...). Free API."""
    try:
        r = requests.get(
            "https://factchecktools.googleapis.com/v1alpha1/claims:search",
            params={"query": query[:200], "key": key, "pageSize": 5},
            timeout=15,
        )
        r.raise_for_status()
        return r.json().get("claims", [])
    except Exception:
        return []


VERDICT_STYLE = {
    "REAL": ("✅ Likely REAL", st.success),
    "FAKE": ("🚫 Likely FAKE", st.error),
    "MISLEADING": ("⚠️ MISLEADING", st.warning),
    "UNVERIFIED": ("❓ UNVERIFIED", st.info),
}

# ---------- UI ----------
st.title("🌐 Live News Verification")
st.caption("Checks any headline or claim against live web sources and published fact-checks. "
           "Works for news from anywhere in the world.")

gemini_key = get_key("GEMINI_API_KEY")
fc_key = get_key("GOOGLE_FACTCHECK_API_KEY")

with st.sidebar:
    st.header("Settings")
    if not gemini_key:
        gemini_key = st.text_input("Gemini API key", type="password",
                                   help="Free key from aistudio.google.com/apikey")
    st.caption("Always double-check important news with official sources.")

news = st.text_area("Enter the news headline or text", height=160,
                    placeholder="e.g. NASA confirms Earth will experience 6 days of darkness in December")

if "checks" not in st.session_state:
    st.session_state.checks = 0

if st.button("🔍 Check News", type="primary", use_container_width=True):
    if len(news.strip()) < 15:
        st.warning("Please enter a longer news headline or text.")
        st.stop()
    if not gemini_key:
        st.info("Add a Gemini API key to enable live verification.")
        st.stop()
    if st.session_state.checks >= MAX_CHECKS_PER_SESSION:
        st.warning("Check limit reached for this session. Please reload the page later.")
        st.stop()
    st.session_state.checks += 1

    with st.spinner("Searching the web and cross-checking sources..."):
        try:
            result = ai_verify(news.strip(), gemini_key)
        except Exception as e:
            st.error(str(e))
            st.stop()

    if not result.get("grounded", True):
        st.warning("Live web search is unavailable right now (Google is busy or the free limit is "
                   "reached), so this answer comes from the AI's own knowledge and may be outdated. "
                   "Try again in a minute for a live-search result.")
        if result.get("search_error"):
            st.caption(f"Google said: {result['search_error']}")

    verdict = str(result.get("verdict", "UNVERIFIED")).upper()
    label, box = VERDICT_STYLE.get(verdict, VERDICT_STYLE["UNVERIFIED"])
    try:
        conf = max(0, min(100, int(result.get("confidence", 0))))
    except (TypeError, ValueError):
        conf = 0
    box(f"**{label}**  ·  Confidence: {conf}%")
    st.progress(conf / 100)

    st.subheader("Why")
    st.write(result.get("summary", ""))

    if result.get("evidence"):
        st.subheader("Key findings")
        for ev in result["evidence"]:
            st.markdown(f"- {ev}")

    if result.get("red_flags"):
        st.subheader("Red flags")
        for rf in result["red_flags"]:
            st.markdown(f"- 🚩 {rf}")

    if result.get("sources"):
        st.subheader("Sources searched")
        for s in result["sources"][:8]:
            st.markdown(f"- [{s['title']}]({s['url']})")

    if fc_key:
        claims = google_fact_check(news.strip(), fc_key)
        st.subheader("Published fact-checks")
        shown = False
        for c in claims:
            for rev in c.get("claimReview", []):
                shown = True
                pub = rev.get("publisher", {}).get("name", "Unknown")
                st.markdown(f"- **{rev.get('textualRating', '?')}** — {pub}: "
                            f"[{rev.get('title', 'Read')}]({rev.get('url', '')})")
        if not shown:
            st.caption("No matching fact-checks found.")

    st.caption("AI-generated verdict. It can be wrong, especially on very new or obscure stories.")
