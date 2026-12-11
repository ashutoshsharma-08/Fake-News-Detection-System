import os
import re
import json
from datetime import date

import requests
import streamlit as st

st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="centered")


# ---------- helpers ----------
def get_key(name: str) -> str:
    try:
        if name in st.secrets:
            return st.secrets[name]
    except Exception:
        pass
    return os.environ.get(name, "")


@st.cache_resource
def load_local_model():
    """Optional offline classifier trained with train_model.py"""
    try:
        import joblib
        return joblib.load("model.joblib")
    except Exception:
        return None


def local_predict(model, text: str):
    proba = model.predict_proba([text])[0]
    classes = list(model.classes_)
    real_p = proba[classes.index("REAL")]
    return real_p


def google_fact_check(query: str, key: str):
    """Searches published fact-checks (Snopes, PolitiFact, AFP, BOOM, etc.)"""
    try:
        r = requests.get(
            "https://factchecktools.googleapis.com/v1alpha1/claims:search",
            params={"query": query[:200], "key": key, "pageSize": 5},
            timeout=15,
        )
        r.raise_for_status()
        return r.json().get("claims", [])
    except Exception as e:
        st.warning(f"Fact Check API error: {e}")
        return []


def ai_verify(claim: str, key: str) -> dict:
    """Uses Claude with live web search to verify the claim against current sources."""
    import anthropic

    client = anthropic.Anthropic(api_key=key)
    prompt = f"""Today's date is {date.today().isoformat()}.
You are a careful fact-checker. Verify the news claim below by searching the web
for reporting from reputable outlets, official sources and fact-checking
organisations. Prefer multiple independent sources. Do not trust a single
low-quality site.

NEWS CLAIM:
\"\"\"{claim}\"\"\"

Finish with ONLY a JSON object (no markdown) in this shape:
{{
  "verdict": "REAL" | "FAKE" | "MISLEADING" | "UNVERIFIED",
  "confidence": <integer 0-100>,
  "summary": "<2-4 sentence explanation>",
  "evidence": [{{"point": "<finding>", "source_title": "<title>", "source_url": "<url>"}}],
  "red_flags": ["<sensational language, no sources, etc. if any>"]
}}
Use UNVERIFIED when reputable sources neither confirm nor refute it."""

    resp = client.messages.create(
        model="claude-sonnet-5-5",
        max_tokens=2000,
        tools=[{"type": "web_search_20250305", "name": "web_search", "max_uses": 6}],
        messages=[{"role": "user", "content": prompt}],
    )
    text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return {"verdict": "UNVERIFIED", "confidence": 0, "summary": text.strip(), "evidence": [], "red_flags": []}
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return {"verdict": "UNVERIFIED", "confidence": 0, "summary": text.strip(), "evidence": [], "red_flags": []}


VERDICT_STYLE = {
    "REAL": ("✅ Likely REAL", st.success),
    "FAKE": ("🚫 Likely FAKE", st.error),
    "MISLEADING": ("⚠️ MISLEADING", st.warning),
    "UNVERIFIED": ("❓ UNVERIFIED", st.info),
}

# ---------- UI ----------
st.title("📰 Fake News Detection System")
st.caption("Paste any headline, claim or article from anywhere in the world and check whether it is real or fake.")

with st.sidebar:
    st.header("Settings")
    anthropic_key = st.text_input("Anthropic API key", value=get_key("ANTHROPIC_API_KEY"), type="password",
                                  help="Used for live web verification (main engine).")
    fc_key = st.text_input("Google Fact Check API key (optional)", value=get_key("GOOGLE_FACTCHECK_API_KEY"),
                           type="password", help="Adds published fact-checks from Snopes, AFP, BOOM, etc.")
    st.markdown("---")
    st.caption("No results are stored. Always double-check important news with official sources.")

news = st.text_area("Enter the news headline or text", height=180,
                    placeholder="e.g. 'NASA confirms Earth will experience 6 days of darkness in December'")

if st.button("🔍 Check News", type="primary", use_container_width=True):
    if len(news.strip()) < 15:
        st.warning("Please enter a longer news headline or text.")
        st.stop()

    model = load_local_model()

    # 1) Live verification
    if anthropic_key:
        with st.spinner("Searching the web and cross-checking sources..."):
            try:
                result = ai_verify(news.strip(), anthropic_key)
            except Exception as e:
                st.error(f"Verification failed: {e}")
                result = None
        if result:
            verdict = str(result.get("verdict", "UNVERIFIED")).upper()
            label, box = VERDICT_STYLE.get(verdict, VERDICT_STYLE["UNVERIFIED"])
            box(f"**{label}**  ·  Confidence: {result.get('confidence', 0)}%")
            st.progress(min(max(int(result.get("confidence", 0)), 0), 100) / 100)
            st.subheader("Why")
            st.write(result.get("summary", ""))

            if result.get("evidence"):
                st.subheader("Evidence")
                for ev in result["evidence"]:
                    url = ev.get("source_url", "")
                    title = ev.get("source_title") or url
                    link = f" — [{title}]({url})" if url else ""
                    st.markdown(f"- {ev.get('point', '')}{link}")

            if result.get("red_flags"):
                st.subheader("Red flags")
                for rf in result["red_flags"]:
                    st.markdown(f"- 🚩 {rf}")
    else:
        st.info("Add an Anthropic API key in the sidebar to enable live web verification for any news worldwide.")

    # 2) Published fact-checks
    if fc_key:
        with st.spinner("Looking for published fact-checks..."):
            claims = google_fact_check(news.strip(), fc_key)
        st.subheader("Published fact-checks")
        if not claims:
            st.caption("No matching fact-checks found.")
        for c in claims:
            for rev in c.get("claimReview", []):
                pub = rev.get("publisher", {}).get("name", "Unknown")
                st.markdown(f"- **{rev.get('textualRating', '?')}** — {pub}: "
                            f"[{rev.get('title', 'Read')}]({rev.get('url', '')})")

    # 3) Offline ML model (style-based signal)
    if model is not None:
        real_p = local_predict(model, news.strip())
        st.subheader("Writing-style model (offline)")
        st.progress(float(real_p))
        st.caption(f"Resembles real news reporting: {real_p*100:.1f}%. "
                   "This only judges writing style, not facts, so trust the web verification above first.")
