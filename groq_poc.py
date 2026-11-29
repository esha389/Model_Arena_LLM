"""
/* Hallmark v2.0.0 · Console · atmospheric · job: run-arena-vote · stamp: 2026-11-29 */
/* critique: deep plum-black 3-step, muted rose-pink for human actions, soft mauve for instruments */

Streamlit UI: Gemini + Groq + LangChain + LangSmith Playground WITH Model Arena
Console theme — dark, data-first, LinkedIn portfolio piece.

Install:
    pip install streamlit langchain langchain-google-genai langchain-groq langsmith python-dotenv pandas

Run:
    streamlit run Arena_POC_groq.py

Your .env file (same folder) needs:
    GOOGLE_API_KEY=your_gemini_key
    GROQ_API_KEY=your_groq_key
    LANGSMITH_API_KEY=your_langsmith_key
    LANGSMITH_TRACING=true
    LANGSMITH_PROJECT=langchain-poc
"""

import os
import random
import time
import uuid
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tracers.context import collect_runs
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langsmith import Client

load_dotenv()

PROVIDERS = ["Google", "Groq"]

# ─── tokens ───────────────────────────────────────────────────────────────────
# Every colour and font goes through these tokens; nothing is literal past here.
_CSS = """
<style>
/* ── Google Fonts import (must be the first rule in the block) ───────────── */
@import url('https://fonts.googleapis.com/css2?family=Host+Grotesk:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

/* ── Muted pink + dark token block ──────────────────────────────────────── */
:root {
  /* paper: deep plum-black in 3 lightness steps */
  --c-ground:     #100e12;   /* step 0 – page base */
  --c-surface:    #1a161e;   /* step 1 – card / panel */
  --c-raised:     #241f2a;   /* step 2 – input / hover */
  --c-border:     #332a3c;   /* hairline rule */
  --c-border-mid: #4a3d55;   /* mid rule */

  /* ink */
  --c-ink:        #ede8f0;   /* primary text */
  --c-ink-muted:  #9b8faa;   /* captions, labels */
  --c-ink-dim:    #5c5068;   /* placeholders */

  /* signals — muted pink palette */
  --c-amber:      #d4879a;   /* primary action: muted rose-pink */
  --c-amber-dim:  #3d1f28;   /* primary action dim bg */
  --c-blue:       #c49bb8;   /* instrument: soft mauve-pink */
  --c-blue-dim:   #2b1a2e;   /* instrument dim bg */
  --c-green:      #7ecba1;   /* success, win – muted sage */
  --c-red:        #e07c8a;   /* error, fail – dusty red-pink */

  /* type */
  --f-display:    'Host Grotesk', 'Inter', system-ui, sans-serif;
  --f-body:       'Host Grotesk', 'Inter', system-ui, sans-serif;
  --f-mono:       'JetBrains Mono', 'Fira Code', monospace;

  /* scale */
  --r-panel:      10px;
  --r-control:    6px;
  --gap:          16px;
  --container:    1180px;
}

/* ── Global reset ─────────────────────────────────────────────────────────── */
html, body {
  overflow-x: clip;
  background: var(--c-ground) !important;
  color: var(--c-ink);
  font-family: var(--f-body);
  font-size: 16px;
  line-height: 1.6;
}

/* ── Streamlit shell overrides ───────────────────────────────────────────── */
.stApp {
  background: var(--c-ground) !important;
  max-width: var(--container);
  margin: 0 auto;
}

/* Main block */
.block-container {
  padding: 1.5rem 2rem 4rem !important;
  max-width: var(--container) !important;
}

/* ── Sidebar ─────────────────────────────────────────────────────────────── */
[data-testid="stSidebar"] {
  background: var(--c-surface) !important;
  border-right: 1px solid var(--c-border) !important;
}
[data-testid="stSidebar"] .block-container {
  padding: 1.5rem 1.25rem !important;
}
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
  font-family: var(--f-display);
  font-size: 0.72rem;
  font-weight: 600;
  letter-spacing: 0;
  text-transform: none;
  color: var(--c-ink-muted);
  margin-bottom: 0.5rem;
}

/* ── Headings ─────────────────────────────────────────────────────────────── */
h1 {
  font-family: var(--f-display);
  font-size: clamp(1.5rem, 3vw, 2rem);
  font-weight: 700;
  color: var(--c-ink);
  letter-spacing: -0.02em;
  line-height: 1.2;
  margin-bottom: 0.25rem;
}
h2 {
  font-family: var(--f-display);
  font-size: 1.1rem;
  font-weight: 600;
  color: var(--c-ink);
  letter-spacing: -0.01em;
}
h3 {
  font-family: var(--f-display);
  font-size: 0.95rem;
  font-weight: 500;
  color: var(--c-ink-muted);
}

/* ── Caption / label ─────────────────────────────────────────────────────── */
.stCaption, caption, small,
div[data-testid="stCaptionContainer"] {
  font-family: var(--f-body);
  font-size: 0.78rem;
  color: var(--c-ink-muted);
}

/* ── Tabs ─────────────────────────────────────────────────────────────────── */
[data-testid="stTabs"] [role="tablist"] {
  border-bottom: 1px solid var(--c-border);
  gap: 0;
}
[data-testid="stTabs"] [role="tab"] {
  font-family: var(--f-body);
  font-size: 0.82rem;
  font-weight: 500;
  color: var(--c-ink-muted);
  padding: 0.5rem 1rem;
  border-bottom: 2px solid transparent;
  background: transparent;
  transition: color 0.15s, border-color 0.15s;
}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] {
  color: var(--c-amber);
  border-bottom-color: var(--c-amber);
}
[data-testid="stTabs"] [role="tab"]:focus-visible {
  outline: 2px solid var(--c-amber);
  outline-offset: 2px;
}

/* ── Inputs ───────────────────────────────────────────────────────────────── */
textarea, input[type="text"], input[type="number"] {
  font-family: var(--f-mono) !important;
  font-size: 0.85rem !important;
  background: var(--c-raised) !important;
  border: 1px solid var(--c-border) !important;
  border-radius: var(--r-control) !important;
  color: var(--c-ink) !important;
  caret-color: var(--c-amber);
}
textarea:focus, input:focus {
  border-color: var(--c-amber) !important;
  outline: none !important;
  box-shadow: 0 0 0 2px var(--c-amber-dim) !important;
}
textarea:focus-visible, input:focus-visible {
  outline: 2px solid var(--c-amber) !important;
  outline-offset: 1px;
}
::placeholder { color: var(--c-ink-dim) !important; }

/* Labels above inputs */
[data-testid="stTextInput"] label,
[data-testid="stTextArea"] label,
[data-testid="stNumberInput"] label,
[data-testid="stSlider"] label,
[data-testid="stSelectbox"] label {
  font-family: var(--f-body);
  font-size: 0.78rem;
  color: var(--c-ink-muted);
  font-weight: 500;
}

/* ── Slider ───────────────────────────────────────────────────────────────── */
[data-testid="stSlider"] [role="slider"] {
  background: var(--c-amber) !important;
}
[data-testid="stSlider"] [data-testid="stSliderThumb"] {
  background: var(--c-amber) !important;
  border-color: var(--c-amber) !important;
}

/* ── Buttons ──────────────────────────────────────────────────────────────── */
.stButton > button {
  font-family: var(--f-body);
  font-size: 0.85rem;
  font-weight: 600;
  border-radius: var(--r-control);
  padding: 0.45rem 1.1rem;
  background: var(--c-raised);
  color: var(--c-ink);
  border: 1px solid var(--c-border);
  cursor: pointer;
  transition: background 0.12s, border-color 0.12s;
}
.stButton > button:hover {
  background: var(--c-border-mid);
  border-color: var(--c-border-mid);
}
.stButton > button:focus-visible {
  outline: 2px solid var(--c-amber);
  outline-offset: 2px;
}
/* Primary buttons: pink fill */
.stButton > button[kind="primary"],
.stButton > button[data-testid*="primary"] {
  background: var(--c-amber) !important;
  color: #100e12 !important;
  border-color: var(--c-amber) !important;
}
.stButton > button[kind="primary"]:hover {
  filter: brightness(1.08);
}

/* ── Metrics ──────────────────────────────────────────────────────────────── */
div[data-testid="stMetric"] {
  background: var(--c-surface);
  border: 1px solid var(--c-border);
  border-top: 2px solid var(--c-blue);
  border-radius: var(--r-panel);
  padding: 14px 18px;
}
div[data-testid="stMetric"] label {
  font-family: var(--f-body);
  font-size: 0.72rem;
  color: var(--c-ink-muted);
  text-transform: none;
  font-weight: 500;
}
div[data-testid="stMetric"] [data-testid="stMetricValue"] {
  font-family: var(--f-mono);
  font-size: 1.3rem;
  color: var(--c-blue);
  font-weight: 500;
}
div[data-testid="stMetric"] [data-testid="stMetricDelta"] {
  font-family: var(--f-mono);
  font-size: 0.75rem;
  color: var(--c-ink-muted);
}

/* ── Expander ─────────────────────────────────────────────────────────────── */
[data-testid="stExpander"] {
  background: var(--c-surface);
  border: 1px solid var(--c-border) !important;
  border-radius: var(--r-panel) !important;
}
[data-testid="stExpander"] summary {
  font-family: var(--f-body);
  font-size: 0.82rem;
  color: var(--c-ink-muted);
  font-weight: 500;
}
[data-testid="stExpander"] summary:focus-visible {
  outline: 2px solid var(--c-amber);
  outline-offset: 2px;
}

/* ── Bordered containers (answer panels) ─────────────────────────────────── */
[data-testid="stVerticalBlockBorderWrapper"] {
  background: var(--c-surface);
  border-color: var(--c-border) !important;
  border-radius: var(--r-panel) !important;
}

/* ── Info / success / warning / error boxes ───────────────────────────────── */
[data-testid="stAlert"] {
  border-radius: var(--r-panel);
  font-size: 0.84rem;
}
div[data-testid="stAlert"][data-baseweb="notification"][kind="info"] {
  background: var(--c-blue-dim);
  border-left: 3px solid var(--c-blue);
  color: var(--c-ink);
}
div[data-testid="stAlert"][data-baseweb="notification"][kind="success"] {
  background: rgba(34,197,94,0.1);
  border-left: 3px solid var(--c-green);
  color: var(--c-ink);
}
div[data-testid="stAlert"][data-baseweb="notification"][kind="error"] {
  background: rgba(239,68,68,0.1);
  border-left: 3px solid var(--c-red);
  color: var(--c-ink);
}

/* ── Divider ──────────────────────────────────────────────────────────────── */
hr {
  border: none;
  border-top: 1px solid var(--c-border) !important;
  margin: 1.5rem 0;
}

/* ── Dataframe ────────────────────────────────────────────────────────────── */
[data-testid="stDataFrame"] {
  border: 1px solid var(--c-border);
  border-radius: var(--r-panel);
  overflow: clip;
}

/* ── Checkbox ─────────────────────────────────────────────────────────────── */
[data-testid="stCheckbox"] span {
  font-size: 0.84rem;
  color: var(--c-ink-muted);
}

/* ── Progress bar ─────────────────────────────────────────────────────────── */
[data-testid="stProgress"] > div > div {
  background: var(--c-amber) !important;
}

/* ── Bar chart ────────────────────────────────────────────────────────────── */
[data-testid="stArrowVegaLiteChart"] {
  border: 1px solid var(--c-border);
  border-radius: var(--r-panel);
  padding: 0.5rem;
}

/* ── Arena answer panels ─────────────────────────────────────────────────── */
.arena-panel-label {
  font-family: var(--f-body);
  font-size: 0.72rem;
  font-weight: 600;
  color: var(--c-ink-muted);
  margin-bottom: 0.5rem;
}
.arena-model-tag {
  display: inline-block;
  font-family: var(--f-mono);
  font-size: 0.72rem;
  color: var(--c-blue);
  background: var(--c-blue-dim);
  border-radius: 4px;
  padding: 2px 8px;
  margin-bottom: 0.75rem;
}
.arena-meta {
  font-family: var(--f-mono);
  font-size: 0.72rem;
  color: var(--c-ink-muted);
  border-top: 1px solid var(--c-border);
  padding-top: 0.5rem;
  margin-top: 0.75rem;
}

/* ── App header wordmark ─────────────────────────────────────────────────── */
.app-wordmark {
  font-family: var(--f-mono);
  font-size: 0.72rem;
  color: var(--c-amber);
  letter-spacing: 0.08em;
  text-transform: uppercase;
  margin-bottom: 0.1rem;
}
.app-title {
  font-size: clamp(1.4rem, 2.5vw, 1.9rem);
  font-weight: 700;
  letter-spacing: -0.025em;
  color: var(--c-ink);
  line-height: 1.15;
}
.app-desc {
  font-size: 0.85rem;
  color: var(--c-ink-muted);
  margin-top: 0.3rem;
  max-width: 56ch;
}

/* ── Section headers ─────────────────────────────────────────────────────── */
.section-label {
  font-family: var(--f-body);
  font-size: 0.72rem;
  font-weight: 600;
  color: var(--c-amber);
  text-transform: none;
  letter-spacing: 0;
  margin-bottom: 0.4rem;
  border-left: 2px solid var(--c-amber);
  padding-left: 0.5rem;
}

/* ── Code / mono inline ──────────────────────────────────────────────────── */
code {
  font-family: var(--f-mono);
  font-size: 0.82rem;
  background: var(--c-raised);
  color: var(--c-blue);
  border-radius: 3px;
  padding: 1px 5px;
}

/* ── prefers-reduced-motion ───────────────────────────────────────────────── */
@media (prefers-reduced-motion: reduce) {
  * { transition: none !important; animation: none !important; }
}
</style>
"""

st.set_page_config(
    page_title="LLM Arena · Gemini + Groq",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(_CSS, unsafe_allow_html=True)

# ── App header ────────────────────────────────────────────────────────────────
st.markdown("""
<div class="app-wordmark">⚡ console · llm evaluation</div>
<div class="app-title">Gemini + Groq + LangChain Arena</div>
<div class="app-desc">
  Compare models side by side, vote on the best answer, and track tokens, latency and cost.
  Every run is traced live in LangSmith.
</div>
""", unsafe_allow_html=True)
st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)

# ── Key check ─────────────────────────────────────────────────────────────────
missing = [k for k in ["GOOGLE_API_KEY", "LANGSMITH_API_KEY"] if not os.getenv(k)]
if missing:
    st.error(f"Missing keys in your `.env` file: `{'`, `'.join(missing)}`")
    st.stop()


def groq_key_missing(providers) -> bool:
    """True if any chosen provider is Groq but GROQ_API_KEY is not in .env"""
    return "Groq" in providers and not os.getenv("GROQ_API_KEY")


# ── Session state ─────────────────────────────────────────────────────────────
for key, val in {
    "history": [],
    "last_run": None,
    "arena_round": None,
    "arena_votes": [],
}.items():
    if key not in st.session_state:
        st.session_state[key] = val

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="section-label">Model settings</div>', unsafe_allow_html=True)
    st.caption("Shared across every model in the Arena for a fair test.")

    ask_provider = st.selectbox("Provider (Ask tab)", PROVIDERS)
    model_name = st.text_input(
        "Model name (Ask tab)",
        value=os.getenv("GEMINI_MODEL", "gemini-2.0-flash-lite"),
        help="Model names change often. If you get a 404 error, update this.",
    )
    temperature = st.slider("Temperature", 0.0, 2.0, 0.7, 0.1,
                            help="Low = focused. High = creative.")
    max_tokens = st.number_input("Max output tokens", 50, 8192, 512, 50,
                                 help="Upper limit on answer length.")
    top_p = st.slider("Top-p", 0.0, 1.0, 0.95, 0.05)
    top_k = st.number_input("Top-k", 1, 100, 40, 1,
                            help="Used by Google models only. Groq ignores it.")
    system_prompt = st.text_area(
        "System prompt",
        value="You are a helpful assistant. Explain things in very simple words.",
        height=100,
    )

    st.divider()
    st.markdown('<div class="section-label">Pricing (Ask tab)</div>', unsafe_allow_html=True)
    st.caption("Example values — replace with the provider's current prices.")
    price_in = st.number_input("Input price / 1M tokens (USD)", 0.0, value=0.10, step=0.01, format="%.4f")
    price_out = st.number_input("Output price / 1M tokens (USD)", 0.0, value=0.40, step=0.01, format="%.4f")
    usd_to_inr = st.number_input("USD → INR", 1.0, value=88.0, step=0.5)

    st.divider()
    st.markdown(
        '<div style="font-family:var(--f-mono,monospace);font-size:0.68rem;color:#555c73">'
        'traces · smith.langchain.com</div>',
        unsafe_allow_html=True,
    )


# ── Helper functions ──────────────────────────────────────────────────────────
def calc_cost(input_tokens: int, output_tokens: int, p_in: float, p_out: float) -> float:
    return (input_tokens / 1_000_000) * p_in + (output_tokens / 1_000_000) * p_out


def get_text(message) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    parts = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(block.get("text", ""))
    return "".join(parts)


def get_llm(provider: str, model: str):
    """Build the right model object for the chosen provider."""
    if provider == "Groq":
        return ChatGroq(
            model=model,
            temperature=temperature,
            max_tokens=int(max_tokens),
            model_kwargs={"top_p": top_p},   # Groq has no top-k, so it is ignored
        )
    return ChatGoogleGenerativeAI(
        model=model,
        temperature=temperature,
        max_output_tokens=int(max_tokens),
        top_p=top_p,
        top_k=int(top_k),
    )


def run_llm(question: str, provider: str, model: str, p_in: float, p_out: float, tags: list) -> dict:
    llm = get_llm(provider, model)
    prompt = ChatPromptTemplate.from_messages([
        ("system", "{system_prompt}"),
        ("human", "{question}"),
    ])
    chain = prompt | llm
    start = time.time()
    with collect_runs() as cb:
        response = chain.invoke(
            {"system_prompt": system_prompt, "question": question},
            config={
                "run_name": f"{tags[0]}-{provider}-{model}",
                "tags": tags,
                "metadata": {"provider": provider, "model": model, "temperature": temperature,
                             "max_tokens": int(max_tokens), "top_p": top_p, "top_k": int(top_k)},
            },
        )
    seconds = time.time() - start
    run_id = str(cb.traced_runs[0].id) if cb.traced_runs else None
    usage = response.usage_metadata or {}
    in_tok = usage.get("input_tokens", 0)
    out_tok = usage.get("output_tokens", 0)
    return {
        "question": question,
        "answer": get_text(response),
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "total_tokens": usage.get("total_tokens", in_tok + out_tok),
        "cost_usd": calc_cost(in_tok, out_tok, p_in, p_out),
        "seconds": seconds,
        "provider": provider,
        "model": model,
        "label": f"{provider} · {model}",
        "temperature": temperature,
        "price_in": p_in,
        "price_out": p_out,
        "run_id": run_id,
    }


def record_vote(rnd: dict, winner_idx: int):
    rnd["voted"] = winner_idx
    good = [(i, r) for i, r in enumerate(rnd["results"]) if not r.get("error")]
    for i, r in good:
        st.session_state.arena_votes.append({
            "Round": rnd["id"],
            "Model": r["label"],
            "Win": 1 if i == winner_idx else 0,
            "Tie": 1 if winner_idx == -1 else 0,
            "Cost (USD)": r["cost_usd"],
            "Time (s)": r["seconds"],
            "Tokens": r["total_tokens"],
        })
    try:
        client = Client()
        for i, r in good:
            if not r.get("run_id"):
                continue
            score = 0.5 if winner_idx == -1 else (1.0 if i == winner_idx else 0.0)
            client.create_feedback(r["run_id"], "arena_human_vote", score=score,
                                   comment=f"Arena round {rnd['id']}")
    except Exception as e:
        st.warning(f"Vote saved locally but could not reach LangSmith: {e}")


# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_ask, tab_arena, tab_calc, tab_history = st.tabs([
    "Ask", "Model Arena", "Cost calculator", "Run history"
])

# ═══════════════════════════ TAB 1 · ASK ══════════════════════════════════════
with tab_ask:
    st.markdown('<div class="section-label">Ask a question</div>', unsafe_allow_html=True)
    question = st.text_area(
        "Your question",
        placeholder="Example: What is an API? Give a real-life example.",
        height=110,
        label_visibility="collapsed",
    )

    if st.button("Ask model", type="primary"):
        if not question.strip():
            st.warning("Type a question first.")
        elif groq_key_missing([ask_provider]):
            st.error("GROQ_API_KEY is missing in your `.env` file.")
        else:
            with st.spinner("Running inference…"):
                try:
                    result = run_llm(question.strip(), ask_provider, model_name,
                                     price_in, price_out, ["ask", "streamlit"])
                    st.session_state.last_run = result
                    st.session_state.history.append({
                        "Question": result["question"][:60],
                        "Provider": result["provider"],
                        "Model": result["model"],
                        "Temp": result["temperature"],
                        "Input tokens": result["input_tokens"],
                        "Output tokens": result["output_tokens"],
                        "Cost (USD)": round(result["cost_usd"], 6),
                        "Time (s)": round(result["seconds"], 2),
                    })
                except Exception as e:
                    st.error(f"Error: {e}")

    run = st.session_state.last_run
    if run:
        st.markdown('<div class="section-label" style="margin-top:1.5rem">Answer</div>',
                    unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown(run["answer"])

        st.markdown('<div class="section-label" style="margin-top:1.5rem">Usage</div>',
                    unsafe_allow_html=True)
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Input tokens", run["input_tokens"])
        c2.metric("Output tokens", run["output_tokens"])
        c3.metric("Total tokens", run["total_tokens"])
        c4.metric("Cost (USD)", f"${run['cost_usd']:.6f}")
        c5.metric("Latency", f"{run['seconds']:.2f}s")

        with st.expander("How was this cost calculated?", expanded=False):
            in_cost = (run["input_tokens"] / 1_000_000) * run["price_in"]
            out_cost = (run["output_tokens"] / 1_000_000) * run["price_out"]
            st.markdown(f"""
**Input cost** `{run['input_tokens']} ÷ 1M × ${run['price_in']} = ${in_cost:.8f}`

**Output cost** `{run['output_tokens']} ÷ 1M × ${run['price_out']} = ${out_cost:.8f}`

**Total** `${run['cost_usd']:.8f}` · ≈ ₹{run['cost_usd'] * usd_to_inr:.6f}

**At scale** — 1 000 requests: `${run['cost_usd'] * 1000:.4f}` (₹{run['cost_usd'] * 1000 * usd_to_inr:.2f})
""")
            st.caption("Output tokens can exceed the visible answer length when the model uses "
                       "reasoning or thinking tokens.")

        st.info("View the full trace in LangSmith — open smith.langchain.com and navigate to "
                "your project.")


# ═══════════════════════════ TAB 2 · ARENA ════════════════════════════════════
with tab_arena:
    st.markdown('<div class="section-label">Model Arena</div>', unsafe_allow_html=True)
    st.markdown(
        "<span style='font-size:0.84rem;color:var(--c-ink-muted)'>"
        "Same question, multiple models, blind vote. Like a blind taste test — "
        "you pick the best answer before you know who made it."
        "</span>",
        unsafe_allow_html=True,
    )
    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

    # Model slots
    st.markdown('<div class="section-label">1 · Choose models</div>', unsafe_allow_html=True)
    st.caption("Pick a provider and type the exact model name. Leave Model 3's name empty "
               "to run a 2-way comparison. Replace the example prices with real ones.")
    # (provider, model name, input price, output price)
    defaults = [
        ("Google", "gemini-2.0-flash-lite", 0.10, 0.40),
        ("Google", "gemini-2.0-flash", 0.30, 2.50),
        ("Groq", "", 0.10, 0.40),
    ]
    slots = []
    slot_cols = st.columns(3)
    for i, col in enumerate(slot_cols):
        with col:
            provider = st.selectbox(
                f"Provider {i + 1}",
                PROVIDERS,
                index=PROVIDERS.index(defaults[i][0]),
                key=f"arena_prov_{i}",
            )
            name = st.text_input(
                f"Model {i + 1}" + (" (optional)" if i == 2 else ""),
                value=defaults[i][1],
                key=f"arena_model_{i}",
            )
            p_in = st.number_input("Input / 1M (USD)", min_value=0.0, value=defaults[i][2],
                                   step=0.01, format="%.4f", key=f"arena_pin_{i}")
            p_out = st.number_input("Output / 1M (USD)", min_value=0.0, value=defaults[i][3],
                                    step=0.01, format="%.4f", key=f"arena_pout_{i}")
            if name.strip():
                slots.append({"provider": provider, "model": name.strip(),
                              "p_in": p_in, "p_out": p_out})

    st.markdown('<div class="section-label" style="margin-top:1rem">2 · Your question</div>',
                unsafe_allow_html=True)
    arena_q = st.text_area(
        "Arena question",
        key="arena_q",
        height=100,
        placeholder="Example: Explain what a credit score is to a 15-year-old.",
        label_visibility="collapsed",
    )
    blind = st.checkbox("Blind mode — hide model names until I vote", value=True)

    if st.button("Run Arena", type="primary"):
        if not arena_q.strip():
            st.warning("Type a question first.")
        elif len(slots) < 2:
            st.warning("Add at least 2 model names.")
        elif groq_key_missing([s["provider"] for s in slots]):
            st.error("You picked a Groq model, but GROQ_API_KEY is missing in your `.env` file.")
        else:
            results = []
            progress = st.progress(0.0, text="Starting…")
            for n, slot in enumerate(slots):
                progress.progress(n / len(slots), text=f"Querying {slot['provider']} · {slot['model']}…")
                try:
                    r = run_llm(arena_q.strip(), slot["provider"], slot["model"],
                                slot["p_in"], slot["p_out"], ["arena", "streamlit"])
                except Exception as e:
                    r = {"provider": slot["provider"], "model": slot["model"],
                         "label": f"{slot['provider']} · {slot['model']}", "error": str(e)}
                results.append(r)
            progress.empty()
            random.shuffle(results)
            st.session_state.arena_round = {
                "id": uuid.uuid4().hex[:8],
                "question": arena_q.strip(),
                "results": results,
                "blind": blind,
                "voted": None,
            }

    # Answer panels
    rnd = st.session_state.arena_round
    if rnd:
        voted = rnd["voted"] is not None
        hide = rnd["blind"] and not voted

        st.divider()
        st.markdown(
            f'<div style="font-size:0.82rem;color:var(--c-ink-muted);margin-bottom:0.75rem">'
            f'<span style="color:var(--c-blue);font-family:var(--f-mono)">question</span> · '
            f'{rnd["question"]}</div>',
            unsafe_allow_html=True,
        )

        ans_cols = st.columns(len(rnd["results"]))
        for idx, (col, res) in enumerate(zip(ans_cols, rnd["results"])):
            label = f"Answer {chr(65 + idx)}"
            with col:
                # One bordered container holds everything, so the panel is never empty
                with st.container(border=True):
                    model_display = "——" if hide else res.get("label", "unknown")
                    st.markdown(
                        f'<div class="arena-panel-label">{label}</div>'
                        f'<div class="arena-model-tag">{model_display}</div>',
                        unsafe_allow_html=True,
                    )
                    if res.get("error"):
                        if hide:
                            # Error text can contain the model name, so hide it in blind mode
                            st.error("This model failed to answer. Details are shown after you vote.")
                        else:
                            st.error(f"Model failed: {res['error'][:300]}")
                    else:
                        st.markdown(res["answer"])
                        if not hide:
                            st.markdown(
                                f'<div class="arena-meta">'
                                f'{res["input_tokens"]}↑ {res["output_tokens"]}↓ tokens · '
                                f'${res["cost_usd"]:.6f} · {res["seconds"]:.2f}s'
                                f'</div>',
                                unsafe_allow_html=True,
                            )
                    if not voted and not res.get("error"):
                        if st.button(f"⬆ {label} is better", key=f"vote_{rnd['id']}_{idx}"):
                            record_vote(rnd, idx)
                            st.rerun()

        if not voted:
            if st.button("↔ Tie / both are bad", key=f"tie_{rnd['id']}"):
                record_vote(rnd, -1)
                st.rerun()
        else:
            if rnd["voted"] == -1:
                st.success("Vote recorded: tie. Sent to LangSmith as human feedback.")
            else:
                winner = rnd["results"][rnd["voted"]]
                st.success(f"Vote recorded — you picked **{winner['label']}**. "
                           f"Sent to LangSmith as human feedback.")

    # Leaderboard
    st.divider()
    st.markdown('<div class="section-label">Leaderboard</div>', unsafe_allow_html=True)
    votes = st.session_state.arena_votes
    if votes:
        df = pd.DataFrame(votes)
        board = df.groupby("Model").agg(
            Rounds=("Win", "count"),
            Wins=("Win", "sum"),
            TotalCost=("Cost (USD)", "sum"),
            AvgCost=("Cost (USD)", "mean"),
            AvgTime=("Time (s)", "mean"),
            AvgTokens=("Tokens", "mean"),
        ).reset_index()
        board["WinRate"] = (board["Wins"] / board["Rounds"] * 100).round(1)
        board["CostPerWin"] = board.apply(
            lambda r: round(r["TotalCost"] / r["Wins"], 6) if r["Wins"] > 0 else None, axis=1
        )
        show = board[["Model", "Rounds", "Wins", "WinRate", "AvgCost",
                       "CostPerWin", "AvgTime", "AvgTokens"]].rename(columns={
            "WinRate": "Win rate %",
            "AvgCost": "Avg cost (USD)",
            "CostPerWin": "Cost per win (USD)",
            "AvgTime": "Avg time (s)",
            "AvgTokens": "Avg tokens",
        })
        st.dataframe(show.round(6))
        st.bar_chart(board.set_index("Model")[["WinRate"]])
        best = board.sort_values("WinRate", ascending=False).iloc[0]
        cheapest = board.sort_values("AvgCost").iloc[0]
        st.markdown(
            f"`{best['Model']}` wins most often ({best['WinRate']}%). "
            f"`{cheapest['Model']}` is cheapest per request (${cheapest['AvgCost']:.6f}). "
            "Run at least 10 different questions before trusting this board."
        )
        if st.button("Reset leaderboard"):
            st.session_state.arena_votes = []
            st.session_state.arena_round = None
            st.rerun()
    else:
        st.markdown(
            '<div style="color:var(--c-ink-muted);font-size:0.84rem">'
            'No votes yet. Run the Arena and pick the better answer.</div>',
            unsafe_allow_html=True,
        )


# ═══════════════════════════ TAB 3 · COST CALCULATOR ══════════════════════════
with tab_calc:
    st.markdown('<div class="section-label">Estimate costs before you build</div>',
                unsafe_allow_html=True)
    st.markdown(
        "<span style='font-size:0.84rem;color:var(--c-ink-muted)'>"
        "Tokens are like words on a phone bill — you pay for what you send and what you receive back."
        "</span>",
        unsafe_allow_html=True,
    )
    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

    colA, colB, colC = st.columns(3)
    ex_in = colA.number_input("Input tokens / request", 0, value=500, step=50,
                              help="System prompt + question + any documents")
    ex_out = colB.number_input("Output tokens / request", 0, value=300, step=50)
    ex_reqs = colC.number_input("Requests / day", 0, value=1000, step=100)

    per_req = calc_cost(ex_in, ex_out, price_in, price_out)
    per_day = per_req * ex_reqs
    per_month = per_day * 30

    m1, m2, m3 = st.columns(3)
    m1.metric("Per request", f"${per_req:.6f}", f"₹{per_req * usd_to_inr:.4f}")
    m2.metric("Per day", f"${per_day:.4f}", f"₹{per_day * usd_to_inr:.2f}")
    m3.metric("Per month (30 days)", f"${per_month:.2f}", f"₹{per_month * usd_to_inr:.0f}")

    st.markdown(f"""
| Step | Calculation | Result |
|---|---|---|
| Input cost | {ex_in} ÷ 1 000 000 × \\${price_in} | \\${(ex_in / 1_000_000) * price_in:.8f} |
| Output cost | {ex_out} ÷ 1 000 000 × \\${price_out} | \\${(ex_out / 1_000_000) * price_out:.8f} |
| Per request | input + output | \\${per_req:.8f} |
| Per day | per request × {ex_reqs} | \\${per_day:.4f} |
| Per month | per day × 30 | \\${per_month:.2f} |
""")
    st.caption("Rule of thumb: 1 token ≈ 4 characters ≈ ¾ of an English word. "
               "100 words ≈ 130 tokens.")


# ═══════════════════════════ TAB 4 · HISTORY ══════════════════════════════════
with tab_history:
    st.markdown('<div class="section-label">Run history (this session)</div>',
                unsafe_allow_html=True)
    if st.session_state.history:
        df_h = pd.DataFrame(st.session_state.history)
        st.dataframe(df_h)
        t1, t2, t3 = st.columns(3)
        t1.metric("Total runs", len(df_h))
        t2.metric("Total tokens",
                  int(df_h["Input tokens"].sum() + df_h["Output tokens"].sum()))
        t3.metric("Total cost (USD)", f"${df_h['Cost (USD)'].sum():.6f}")
        if st.button("Clear history"):
            st.session_state.history = []
            st.session_state.last_run = None
            st.rerun()
    else:
        st.markdown(
            '<div style="color:var(--c-ink-muted);font-size:0.84rem">'
            'No runs yet. Ask a question in the Ask tab.</div>',
            unsafe_allow_html=True,
        )