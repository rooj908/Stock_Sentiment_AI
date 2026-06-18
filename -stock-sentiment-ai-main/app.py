import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from groq import Groq
import os
from dotenv import load_dotenv
load_dotenv()
import time

# ──────────────────────────────────────────
#  PAGE CONFIG
# ──────────────────────────────────────────
st.set_page_config(
    page_title="Stock Sentiment AI",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────
#  CUSTOM CSS  (dark sidebar + card style)
# ──────────────────────────────────────────
st.markdown("""
<style>
/* Sidebar dark */
[data-testid="stSidebar"] {
    background: #0d1b2a;
    color: white;
}
[data-testid="stSidebar"] * { color: white !important; }
[data-testid="stSidebar"] .stSelectbox label,
[data-testid="stSidebar"] .stTextInput label { color: #aab4c4 !important; }

/* Main bg */
.main { background-color: #f0f4f8; }

/* Metric cards */
.card {
    background: white;
    border-radius: 14px;
    padding: 20px 24px;
    box-shadow: 0 2px 12px rgba(0,0,0,0.07);
    margin-bottom: 16px;
}
.card-dark {
    background: linear-gradient(135deg, #0d1b2a, #1a3a5c);
    border-radius: 14px;
    padding: 20px 24px;
    color: white;
    margin-bottom: 16px;
}
.card-dark h2 { color: white; margin: 0; font-size: 28px; }
.card-dark p  { color: #7eb8e8; margin: 0; font-size: 13px; }

.metric-label { font-size: 12px; color: #888; margin: 0; font-weight: 600; letter-spacing: .05em; }
.metric-value { font-size: 26px; font-weight: 700; color: #0d1b2a; margin: 4px 0 0; }
.metric-sub   { font-size: 12px; color: #aaa; }

/* Sentiment badge */
.badge-pos { background:#e6faf0; color:#1a7a4a; padding:3px 10px; border-radius:20px; font-size:12px; font-weight:600; }
.badge-neg { background:#fde8e8; color:#c0392b; padding:3px 10px; border-radius:20px; font-size:12px; font-weight:600; }
.badge-neu { background:#fef9e7; color:#b7770d; padding:3px 10px; border-radius:20px; font-size:12px; font-weight:600; }

/* Section header */
.section-title { font-size:16px; font-weight:700; color:#0d1b2a; margin:24px 0 12px; }

/* Table */
.styled-table { width:100%; border-collapse:collapse; font-size:13px; }
.styled-table th { background:#f8fafc; color:#555; font-weight:600; padding:10px 14px; text-align:left; border-bottom:1px solid #eee; }
.styled-table td { padding:10px 14px; border-bottom:1px solid #f0f0f0; color:#333; }
.styled-table tr:hover td { background:#f8fafc; }
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────
#  SIDEBAR
# ──────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📈 StockSentiment AI")
    st.markdown("---")
    st.markdown("### Navigation")
    page = st.radio("", ["🏠 Dashboard", "🔍 Analyze Text", "📊 Charts", "ℹ️ About"], label_visibility="collapsed")
    st.markdown("---")
    groq_api_key = st.text_input("🔑 Groq API Key", type="password", placeholder="gsk_...")
    # Fallback to .env if UI key is empty
    if not groq_api_key:
        groq_api_key = os.getenv("GROQ_API_KEY")
    st.caption("Get free key at console.groq.com")
    st.markdown("---")
    st.markdown("**Project by:** Hafsa")
    st.markdown("**Course:** SMIT AI/ML")
    st.markdown("**Model:** llama3-8b-8192")


# ──────────────────────────────────────────
#  SAMPLE DATA
# ──────────────────────────────────────────
data = {
    "Date":   ["Jan 01", "Jan 02", "Jan 03", "Jan 04", "Jan 05", "Jan 06"],
    "Close":  [190, 192, 188, 195, 198, 200],
    "Text": [
        "Apple stock is amazing",
        "Apple is growing fast",
        "Apple stock is weak",
        "Investors like Apple",
        "Apple earnings are excellent",
        "Apple may perform better",
    ],
    "Sentiment_Score": [0.59, 0.18, -0.44, 0.36, 0.57, 0.44],
    "Target": [1, 0, 1, 1, 1, 0],
}
df = pd.DataFrame(data)
df["Signal"] = df["Target"].map({1: "Buy", 0: "Sell"})


# ──────────────────────────────────────────
#  GROQ SENTIMENT FUNCTION
# ──────────────────────────────────────────
def analyze_with_groq(text: str, api_key: str) -> dict:
    client = Groq(api_key=api_key)
    prompt = f"""Analyze the sentiment of this stock market tweet and respond in EXACTLY this JSON format (no extra text):
{{
  "sentiment": "Positive" or "Negative" or "Neutral",
  "score": a float between -1.0 and 1.0,
  "signal": "Buy" or "Sell" or "Hold",
  "confidence": "High" or "Medium" or "Low",
  "reason": one short sentence explaining why
}}

Tweet: "{text}"
"""
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )
    import json, re
    raw = response.choices[0].message.content
    match = re.search(r"\{.*?\}", raw, re.DOTALL)
    if match:
        return json.loads(match.group())
    return {"sentiment": "Neutral", "score": 0.0, "signal": "Hold", "confidence": "Low", "reason": "Could not parse."}


# ══════════════════════════════════════════
#  PAGE: DASHBOARD
# ══════════════════════════════════════════
if "🏠 Dashboard" in page:
    st.markdown("# 📊 Dashboard")
    st.markdown("AI-powered stock sentiment analysis · Apple Inc · Jan 2024")
    st.markdown("---")

    # ── Top metric cards
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown("""<div class='card-dark'>
            <p>Portfolio Close (Latest)</p>
            <h2>$200.00</h2>
            <p>▲ +$10 since Jan 1</p>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown("""<div class='card'>
            <p class='metric-label'>MODEL ACCURACY</p>
            <p class='metric-value'>50%</p>
            <p class='metric-sub'>Logistic Regression</p>
        </div>""", unsafe_allow_html=True)
    with c3:
        st.markdown("""<div class='card'>
            <p class='metric-label'>SENTIMENT CORRELATION</p>
            <p class='metric-value'>0.61</p>
            <p class='metric-sub'>Moderate positive link</p>
        </div>""", unsafe_allow_html=True)
    with c4:
        st.markdown("""<div class='card'>
            <p class='metric-label'>BEST SENTIMENT DAY</p>
            <p class='metric-value'>Jan 01</p>
            <p class='metric-sub'>Score: 0.59 (Amazing)</p>
        </div>""", unsafe_allow_html=True)

    # ── Charts row
    col_left, col_right = st.columns([3, 2])

    with col_left:
        st.markdown("<p class='section-title'>📈 Price vs Sentiment</p>", unsafe_allow_html=True)
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=df["Date"], y=df["Close"],
            name="Close Price ($)",
            marker_color="#1a3a5c",
            yaxis="y1",
        ))
        fig.add_trace(go.Scatter(
            x=df["Date"], y=df["Sentiment_Score"],
            name="Sentiment Score",
            mode="lines+markers",
            line=dict(color="#00c896", width=2.5),
            marker=dict(size=7),
            yaxis="y2",
        ))
        fig.update_layout(
            plot_bgcolor="white", paper_bgcolor="white",
            margin=dict(l=10, r=10, t=10, b=10),
            legend=dict(orientation="h", y=1.08),
            yaxis=dict(title="Price ($)", range=[180, 210]),
            yaxis2=dict(title="Sentiment", overlaying="y", side="right", range=[-0.7, 0.8]),
            xaxis=dict(showgrid=False),
            height=300,
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_right:
        st.markdown("<p class='section-title'>🎯 Buy vs Sell Days</p>", unsafe_allow_html=True)
        signal_counts = df["Signal"].value_counts().reset_index()
        signal_counts.columns = ["Signal", "Count"]
        fig2 = px.pie(
            signal_counts, names="Signal", values="Count",
            color="Signal",
            color_discrete_map={"Buy": "#00c896", "Sell": "#e74c3c"},
            hole=0.55,
        )
        fig2.update_layout(
            margin=dict(l=10, r=10, t=10, b=10),
            height=300,
            showlegend=True,
            paper_bgcolor="white",
        )
        fig2.update_traces(textinfo="percent+label")
        st.plotly_chart(fig2, use_container_width=True)

    # ── Data table
    st.markdown("<p class='section-title'>📋 Daily Breakdown</p>", unsafe_allow_html=True)

    def badge(signal):
        if signal == "Buy":
            return "<span class='badge-pos'>▲ Buy</span>"
        return "<span class='badge-neg'>▼ Sell</span>"

    def score_badge(score):
        if score > 0.3:
            return f"<span class='badge-pos'>{score:.2f}</span>"
        elif score < 0:
            return f"<span class='badge-neg'>{score:.2f}</span>"
        return f"<span class='badge-neu'>{score:.2f}</span>"

    rows_html = ""
    for _, r in df.iterrows():
        rows_html += f"""<tr>
            <td>{r['Date']}</td>
            <td>{r['Text']}</td>
            <td>{score_badge(r['Sentiment_Score'])}</td>
            <td><b>${r['Close']}</b></td>
            <td>{badge(r['Signal'])}</td>
        </tr>"""

    st.markdown(f"""
    <table class='styled-table'>
        <thead><tr>
            <th>Date</th><th>Social Media Post</th>
            <th>Sentiment</th><th>Close</th><th>Signal</th>
        </tr></thead>
        <tbody>{rows_html}</tbody>
    </table>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════
#  PAGE: ANALYZE TEXT (Groq powered)
# ══════════════════════════════════════════
elif "🔍 Analyze Text" in page:
    st.markdown("# 🔍 Analyze Any Text with Groq AI")
    st.markdown("Enter any stock-related news or tweet to get AI sentiment analysis.")
    st.markdown("---")

    user_text = st.text_area(
        "Enter text to analyze:",
        placeholder="e.g. Apple just announced record-breaking quarterly earnings...",
        height=120,
    )

    if st.button("🚀 Analyze Sentiment", use_container_width=True):
        if not groq_api_key:
            st.error("⚠️ Please enter your Groq API Key in the sidebar first.")
        elif not user_text.strip():
            st.warning("Please enter some text to analyze.")
        else:
            with st.spinner("Analyzing with Groq LLaMA3..."):
                try:
                    result = analyze_with_groq(user_text, groq_api_key)
                    st.success("Analysis complete!")

                    c1, c2, c3, c4 = st.columns(4)
                    sentiment_emoji = {"Positive": "🟢", "Negative": "🔴", "Neutral": "🟡"}.get(result.get("sentiment",""), "⚪")
                    signal_emoji    = {"Buy": "📈", "Sell": "📉", "Hold": "⏸️"}.get(result.get("signal",""), "")

                    with c1:
                        st.metric("Sentiment", f"{sentiment_emoji} {result.get('sentiment','—')}")
                    with c2:
                        st.metric("Score", f"{result.get('score', 0):.2f}")
                    with c3:
                        st.metric("Signal", f"{signal_emoji} {result.get('signal','—')}")
                    with c4:
                        st.metric("Confidence", result.get("confidence","—"))

                    st.info(f"💡 **AI Reasoning:** {result.get('reason','')}")

                    score = result.get("score", 0)
                    fig_gauge = go.Figure(go.Indicator(
                        mode="gauge+number",
                        value=score,
                        title={"text": "Sentiment Score"},
                        gauge={
                            "axis": {"range": [-1, 1]},
                            "bar":  {"color": "#00c896" if score > 0 else "#e74c3c"},
                            "steps": [
                                {"range": [-1, -0.3], "color": "#fde8e8"},
                                {"range": [-0.3, 0.3], "color": "#fef9e7"},
                                {"range": [0.3, 1],   "color": "#e6faf0"},
                            ],
                        },
                        number={"suffix": "", "valueformat": ".2f"},
                    ))
                    fig_gauge.update_layout(height=300, margin=dict(l=20, r=20, t=40, b=20))
                    st.plotly_chart(fig_gauge, use_container_width=True)

                except Exception as e:
                    st.error(f"Error: {e}")


# ══════════════════════════════════════════
#  PAGE: CHARTS
# ══════════════════════════════════════════
elif "📊 Charts" in page:
    st.markdown("# 📊 Detailed Charts")
    st.markdown("---")

    st.markdown("### Closing Price Over Time")
    fig_line = px.line(df, x="Date", y="Close", markers=True,
                       color_discrete_sequence=["#1a3a5c"])
    fig_line.update_layout(plot_bgcolor="white", paper_bgcolor="white",
                           yaxis=dict(range=[180, 210]))
    st.plotly_chart(fig_line, use_container_width=True)

    st.markdown("### Sentiment Score per Day")
    colors = ["#00c896" if s > 0 else "#e74c3c" for s in df["Sentiment_Score"]]
    fig_bar = go.Figure(go.Bar(x=df["Date"], y=df["Sentiment_Score"],
                               marker_color=colors))
    fig_bar.update_layout(plot_bgcolor="white", paper_bgcolor="white",
                          yaxis_title="Sentiment Score")
    st.plotly_chart(fig_bar, use_container_width=True)

    st.markdown("### Correlation: Sentiment vs Close Price")
    fig_scatter = px.scatter(df, x="Sentiment_Score", y="Close",
                             text="Date", trendline="ols",
                             color_discrete_sequence=["#1a3a5c"])
    fig_scatter.update_layout(plot_bgcolor="white", paper_bgcolor="white")
    st.plotly_chart(fig_scatter, use_container_width=True)


# ══════════════════════════════════════════
#  PAGE: ABOUT
# ══════════════════════════════════════════
elif "ℹ️ About" in page:
    st.markdown("# ℹ️ About This Project")
    st.markdown("---")
    st.markdown("""
    ## 🤖 AI Stock Market Sentiment Analysis

    This project analyzes the relationship between **social media sentiment** and **stock price movement** using AI.

    ### 🔧 Tech Stack
    | Component | Technology |
    |-----------|-----------|
    | UI Framework | Streamlit |
    | AI Sentiment | Groq (LLaMA3-8b) |
    | Charts | Plotly |
    | ML Model | Logistic Regression (sklearn) |
    | Data | Pandas |

    ### 📌 How It Works
    1. **Collect** social media posts about a stock
    2. **Analyze** sentiment using Groq AI (LLaMA3)
    3. **Merge** with historical stock price data
    4. **Train** a Logistic Regression model
    5. **Predict** Buy/Sell signals based on sentiment
    ### 👩‍💻 Our Team
    **Group Members:**
    - 👩 Iffat
    - 👩 Hafsa
    - 👩 Afia

    **Course:** SMIT AI/ML Program
    **Project:** AI Stock Market Sentiment Analysis
    **Institution:** Saylani Mass IT Training (SMIT)
    """)
