"""
NEURAL ANALYTICS — Universal AI-Powered CSV Dashboard
Run:     streamlit run main.py
Install: pip install streamlit pandas plotly groq scikit-learn
Env:     export GROQ_API_KEY=gsk_...

Works with ANY CSV — finance, HR, sales, logistics, sports, health, etc.
No column names are hardcoded. Everything is driven by the Groq AI plan.
"""

import os

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import random
import numpy as np
from sklearn.linear_model import LinearRegression
from groq import Groq
import json
import re
import io
from dotenv import load_dotenv
load_dotenv()

# ─────────────────────────────────────────────
# 0. PAGE CONFIG & THEMING
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="NEURAL ANALYTICS",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
[data-testid="stAppViewContainer"] {
    background: radial-gradient(circle at 20% 10%, #111827 0%, #030712 100%);
}
.stTabs [data-baseweb="tab-list"] {
    gap: 12px;
    background-color: transparent;
}
.stTabs [data-baseweb="tab"] {
    height: 40px;
    padding: 0px 24px;
    background-color: #1f2937;
    border-radius: 20px;
    color: #9ca3af;
    border: 1px solid #374151;
    transition: all 0.3s ease;
}
.stTabs [data-baseweb="tab"]:hover {
    background-color: #374151;
    color: #ffffff;
}
.stTabs [aria-selected="true"] {
    background-color: #f0c040 !important;
    color: #000000 !important;
    border: 1px solid #f0c040 !important;
    box-shadow: 0px 4px 15px rgba(240, 192, 64, 0.3);
}
.stTabs [data-baseweb="tab-highlight-spinner"],
div[data-baseweb="tab-border"] { display: none !important; }
div[data-testid="stMetricValue"] {
    font-family: 'Inter', sans-serif;
    font-weight: 700;
    color: #f0c040;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# 1. THEME HELPERS
# ─────────────────────────────────────────────
COLORS = ["#f0c040", "#4fd1c5", "#e07070", "#a78bfa", "#60a5fa", "#86efac",
          "#f97316", "#ec4899", "#14b8a6", "#8b5cf6"]

LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color="#9ca3af", size=12, family="Inter"),
    margin=dict(l=10, r=10, t=40, b=10),
    legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor="rgba(0,0,0,0)"),
)

def style(fig, height=320):
    fig.update_layout(**LAYOUT, height=height)
    fig.update_xaxes(gridcolor="#1f2937", linecolor="#1f2937", zeroline=False)
    fig.update_yaxes(gridcolor="#1f2937", linecolor="#1f2937", zeroline=False)
    return fig


# ─────────────────────────────────────────────
# 2. SAMPLE DATA  (shown before any upload)
# ─────────────────────────────────────────────
@st.cache_data
def generate_sample_data() -> pd.DataFrame:
    random.seed(42)
    np.random.seed(42)
    categories = {
        "Food": (800, 3000), "Transport": (200, 1200), "Shopping": (500, 4000),
        "Utilities": (800, 2000), "Entertainment": (300, 2500), "Health": (200, 2000),
    }
    methods = ["UPI", "Card", "Cash", "Net Banking"]
    rows = []
    start = datetime(2024, 7, 1)
    for day_offset in range(305):
        date = start + timedelta(days=day_offset)
        for _ in range(random.randint(0, 4)):
            cat = random.choice(list(categories))
            lo, hi = categories[cat]
            rows.append({
                "date": date, "amount": round(random.uniform(lo, hi), 2),
                "category": cat, "description": f"{cat} transaction",
                "payment_method": random.choice(methods),
            })
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date", ascending=False).reset_index(drop=True)

SAMPLE_PLAN = {
    "dataset_summary": "Sample personal expense data across 10 months with 6 spending categories.",
    "dataset_type": "Personal Finance",
    "date_col": "date",
    "numeric_cols": ["amount"],
    "category_cols": ["category", "payment_method"],
    "id_cols": ["description"],
    "kpis": [
        {"label": "TOTAL SPEND",    "col": "amount",   "agg": "sum",    "format": "currency"},
        {"label": "AVG TRANSACTION","col": "amount",   "agg": "mean",   "format": "currency"},
        {"label": "TRANSACTIONS",   "col": "amount",   "agg": "count",  "format": "number"},
        {"label": "CATEGORIES",     "col": "category", "agg": "nunique","format": "number"},
    ],
    "tabs": [
        {
            "label": "❖ OVERVIEW",
            "charts": [
                {"title": "SPEND BY CATEGORY", "type": "pie",  "x": "category", "y": "amount",
                 "color": None, "agg": "sum", "time_group": None, "top_n": None,
                 "reasoning": "Shows proportional split across spending categories."},
                {"title": "MONTHLY VOLUME", "type": "bar", "x": "date", "y": "amount",
                 "color": None, "agg": "sum", "time_group": "month", "top_n": None,
                 "reasoning": "Monthly aggregated spend as a bar chart."},
            ],
        },
        {
            "label": "⚑ TRENDS",
            "charts": [
                {"title": "SPEND OVER TIME + 3M AVG", "type": "line", "x": "date", "y": "amount",
                 "color": None, "agg": "sum", "time_group": "month", "top_n": None,
                 "reasoning": "Time-series with rolling average overlay."},
                {"title": "CATEGORY TREND", "type": "area", "x": "date", "y": "amount",
                 "color": "category", "agg": "sum", "time_group": "month", "top_n": None,
                 "reasoning": "Stacked area showing each category over time."},
            ],
        },
        {
            "label": "🗂 SEGMENTS",
            "charts": [
                {"title": "SEGMENT INTENSITY", "type": "bar", "x": "amount", "y": "category",
                 "color": None, "agg": "sum", "time_group": None, "top_n": None,
                 "reasoning": "Horizontal bar ranking categories by total spend."},
                {"title": "PAYMENT METHOD MIX", "type": "pie", "x": "payment_method", "y": "amount",
                 "color": None, "agg": "sum", "time_group": None, "top_n": None,
                 "reasoning": "Shows which payment methods are used most."},
            ],
        },
        {
            "label": "◈ FORECAST",
            "charts": [],   # Forecast tab is always rendered procedurally
        },
    ],
}


# ─────────────────────────────────────────────
# 3. GROQ AI — SCHEMA + DASHBOARD PLANNER
# ─────────────────────────────────────────────
def analyse_csv_with_ai(df: pd.DataFrame) -> dict:
    """
    Sends schema + 10 sample rows to Groq llama-3.3-70b-versatile.
    Returns a complete dashboard plan including tabs, charts, and KPIs.
    Fully dataset-agnostic — no financial assumptions.
    """
    sample  = df.head(10).to_csv(index=False)
    dtypes  = df.dtypes.astype(str).to_dict()
    nunique = df.nunique().to_dict()
    nulls   = df.isnull().sum().to_dict()
    desc    = df.describe(include="all").fillna("").to_dict()

    prompt = f"""
You are a senior data analyst building a universal analytics dashboard.
Analyse this CSV and return a JSON dashboard plan that works for ANY type of dataset
(finance, HR, sales, healthcare, sports, logistics, survey, e-commerce, etc.).
Do NOT assume financial columns. Use only what exists in the data.

COLUMN METADATA:
{json.dumps({"dtypes": dtypes, "nunique": nunique, "nulls": nulls}, indent=2)}

DESCRIPTIVE STATS:
{json.dumps({k: {kk: str(vv) for kk, vv in v.items()} for k, v in desc.items()}, indent=2)}

SAMPLE ROWS (first 10):
{sample}

INSTRUCTIONS:
1. Classify every column:
   - date_col: one parseable datetime or date-like column, or null
   - numeric_cols: list of quantitative columns (sorted by analytical value)
   - category_cols: low-cardinality text/categorical columns (< 40 unique values)
   - id_cols: identifier/free-text columns to ignore in charts

2. Design 4 TABS. Each tab must have:
   - "label": a short emoji + name tab label e.g. "❖ OVERVIEW", "⚑ TRENDS"
   - "charts": list of 1–3 chart specs (see below)
   The 4 tabs should naturally cover: Overview, Distributions/Breakdown, 
   Relationships/Deep-dive, and Time-trends or Comparisons.
   If there is no date column, replace the Trends tab with a Correlations or 
   Ranking tab that makes sense for the data.

3. Each chart spec:
   - "title": ALL CAPS descriptive title
   - "type": bar | line | pie | scatter | histogram | box | area
   - "x": column name (must exist in data)
   - "y": column name or null
   - "color": column name for grouping or null
   - "agg": sum | mean | count | median | none
   - "time_group": month | week | quarter | year | null
   - "top_n": integer to limit to top N rows by y, or null
   - "reasoning": one sentence explaining the insight this chart provides

4. Design 4 KPIs:
   - "label": display name (ALL CAPS)
   - "col": column name
   - "agg": sum | mean | count | max | min | nunique
   - "format": number | percent | text

5. "dataset_summary": 1–2 sentences describing what this data is.
6. "dataset_type": short label for the dataset type.

CRITICAL RULES:
- Only reference column names that ACTUALLY EXIST in the data.
- Never assume columns like "amount", "category", "sales", "salary" unless they exist.
- Choose chart types that best reveal insights for THIS specific dataset.
- If the dataset has no numeric columns, use count aggregations.
- If the dataset has no date column, do not use time_group or line/area charts for trends.

Return ONLY valid JSON, no markdown fences, no explanation:
{{
  "dataset_summary": "...",
  "dataset_type": "...",
  "date_col": "col_or_null",
  "numeric_cols": [...],
  "category_cols": [...],
  "id_cols": [...],
  "kpis": [
    {{"label": "...", "col": "...", "agg": "...", "format": "..."}}
  ],
  "tabs": [
    {{
      "label": "...",
      "charts": [
        {{
          "title": "...", "type": "...", "x": "...", "y": "...",
          "color": null, "agg": "...", "time_group": null,
          "top_n": null, "reasoning": "..."
        }}
      ]
    }}
  ]
}}
"""

    resp = Groq(api_key=os.getenv("GROQ_API_KEY")).chat.completions.create(
        model="llama-3.3-70b-versatile",
        max_tokens=2000,
        temperature=0.2,
        messages=[
            {"role": "system", "content": "You are a data analyst. Return only valid JSON. No markdown, no explanation, no extra text."},
            {"role": "user",   "content": prompt},
        ],
    )
    raw = resp.choices[0].message.content.strip()
    raw = re.sub(r"^```[a-z]*\n?", "", raw)
    raw = re.sub(r"\n?```$",       "", raw)
    return json.loads(raw)


# ─────────────────────────────────────────────
# 4. DATA PREP HELPERS
# ─────────────────────────────────────────────
def prepare_df(df: pd.DataFrame, plan: dict) -> pd.DataFrame:
    df = df.copy()
    date_col = plan.get("date_col")
    if date_col and date_col in df.columns:
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        df["__month"] = df[date_col].dt.to_period("M").astype(str)
        df["__year"]  = df[date_col].dt.year
    for col in plan.get("numeric_cols", []):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def group_by_time(df, date_col, value_col, freq, agg):
    freq_map = {"month": "ME", "week": "W", "quarter": "QE", "year": "YE"}
    rule = freq_map.get(freq, "ME")
    series = df.dropna(subset=[date_col]).set_index(date_col)[value_col]
    grp    = series.resample(rule)
    result = {"sum": grp.sum, "mean": grp.mean,
              "count": grp.count, "median": grp.median}.get(agg, grp.sum)()
    return result.reset_index()


def apply_agg(df, x, y, agg, top_n=None, color=None):
    fn = {"sum":"sum","mean":"mean","count":"count","median":"median"}.get(agg, "sum")
    group_by = [x, color] if color and color in df.columns else [x]
    result   = df.groupby(group_by)[y].agg(fn).reset_index()
    if not color:
        result = result.sort_values(y, ascending=False)
        if top_n:
            result = result.head(int(top_n))
    return result


def fmt_value(val, fmt):
    try:
        val = float(val)
    except Exception:
        return str(val)
    if fmt == "currency":
        if val >= 1_000_000: return f"₹{val/1_000_000:.1f}M"
        if val >= 1_000:     return f"₹{val/1_000:.1f}K"
        return f"₹{val:,.0f}"
    if fmt == "percent":   return f"{val:.1f}%"
    if fmt == "number":
        if val >= 1_000_000: return f"{val/1_000_000:.1f}M"
        if val >= 1_000:     return f"{val/1_000:.1f}K"
        return f"{val:,.0f}"
    return str(val)


def forecast_series(series: pd.Series, n: int):
    X = np.arange(len(series)).reshape(-1, 1)
    y = series.values
    m = LinearRegression().fit(X, y)
    return np.maximum(m.predict(np.arange(len(series), len(series) + n).reshape(-1, 1)), 0)


# ─────────────────────────────────────────────
# 5. UNIVERSAL CHART RENDERER
#    Handles any dataset — no financial assumptions
# ─────────────────────────────────────────────
def render_chart(df: pd.DataFrame, spec: dict, plan: dict, height=320):
    ctype    = spec.get("type", "bar")
    x, y     = spec.get("x"), spec.get("y")
    color    = spec.get("color")
    agg      = spec.get("agg", "sum")
    tg       = spec.get("time_group")
    top_n    = spec.get("top_n")
    date_col = plan.get("date_col")

    # Guard: skip if referenced columns don't exist
    needed = [c for c in [x, y, color] if c and c not in df.columns]
    if needed:
        st.caption(f"⚠ Skipped `{spec.get('title','')}` — columns not found: {needed}")
        return

    # ── Charts that use raw rows (no aggregation) ──
    if ctype == "histogram":
        fig = px.histogram(df, x=x, color=color, nbins=30,
                           color_discrete_sequence=COLORS, title=spec["title"])
        st.plotly_chart(style(fig, height), use_container_width=True)
        return

    if ctype == "box":
        fig = px.box(df, x=x, y=y, color=color,
                     color_discrete_sequence=COLORS, title=spec["title"])
        st.plotly_chart(style(fig, height), use_container_width=True)
        return

    if ctype == "scatter":
        fig = px.scatter(df, x=x, y=y, color=color, opacity=0.7,
                         color_discrete_sequence=COLORS, title=spec["title"],
                         trendline="ols" if (x and y and
                             pd.api.types.is_numeric_dtype(df[x]) and
                             pd.api.types.is_numeric_dtype(df[y])) else None)
        st.plotly_chart(style(fig, height), use_container_width=True)
        return

    # ── Aggregated charts ──
    if tg and x == date_col and date_col and y:
        # Time-series with optional color grouping
        if color and color in df.columns:
            freq_map = {"month":"ME","week":"W","quarter":"QE","year":"YE"}
            rule = freq_map.get(tg, "ME")
            plot_df = (df.dropna(subset=[date_col])
                         .groupby([pd.Grouper(key=date_col, freq=rule), color])[y]
                         .agg({"sum":"sum","mean":"mean","count":"count","median":"median"}.get(agg,"sum"))
                         .reset_index())
        else:
            plot_df = group_by_time(df, date_col, y, tg, agg)
            plot_df.columns = [x, y]
            color = None
    elif agg != "none" and x and y:
        plot_df = apply_agg(df, x, y, agg, top_n, color)
        if color not in df.columns:
            color = None
    else:
        keep    = [c for c in [x, y, color] if c and c in df.columns]
        plot_df = df[keep].dropna()

    if plot_df.empty:
        st.caption(f"⚠ No data to display for `{spec.get('title','')}`.")
        return

    # ── Draw the right chart type ──
    if ctype == "bar":
        # Auto horizontal if categorical x with many values
        use_h = (x in plot_df.columns and
                 pd.api.types.is_object_dtype(plot_df[x]) and
                 len(plot_df[x].unique()) > 7)
        if use_h:
            fig = px.bar(plot_df, x=y, y=x, color=color, orientation="h",
                         color_discrete_sequence=COLORS, title=spec["title"])
        else:
            fig = px.bar(plot_df, x=x, y=y, color=color,
                         color_discrete_sequence=COLORS, title=spec["title"])
        fig.update_traces(marker_line_width=0)

    elif ctype == "line":
        fig = px.line(plot_df, x=x, y=y, color=color,
                      color_discrete_sequence=COLORS, title=spec["title"])
        fig.update_traces(line_width=2.5)

    elif ctype == "area":
        fig = px.area(plot_df, x=x, y=y, color=color,
                      color_discrete_sequence=COLORS, title=spec["title"])

    elif ctype == "pie":
        fig = px.pie(plot_df, values=y, names=x, hole=0.5,
                     color_discrete_sequence=COLORS, title=spec["title"])
        fig.update_traces(textposition="inside", textinfo="percent+label")

    else:
        fig = px.bar(plot_df, x=x, y=y, color=color,
                     color_discrete_sequence=COLORS, title=spec["title"])
        fig.update_traces(marker_line_width=0)

    st.plotly_chart(style(fig, height), use_container_width=True)


# ─────────────────────────────────────────────
# 6. ROLLING-AVERAGE TREND CHART
#    Universal — works for any numeric + date pair
# ─────────────────────────────────────────────
def render_trend_with_rolling(df, date_col, y_col, label, plan):
    mo = group_by_time(df, date_col, y_col, "month", "sum")
    mo.columns = ["period", y_col]
    mo["rolling"] = mo[y_col].rolling(3, min_periods=1).mean()
    mo["mom_pct"] = mo[y_col].pct_change() * 100

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=mo["period"], y=mo[y_col], name=label,
        line=dict(color=COLORS[1], width=3),
        fill="tozeroy", fillcolor="rgba(79,209,197,0.08)",
    ))
    fig.add_trace(go.Scatter(
        x=mo["period"], y=mo["rolling"], name="3M Rolling Avg",
        line=dict(color=COLORS[0], width=1.5, dash="dot"),
    ))
    fig.update_layout(title=f"{y_col.upper()} OVER TIME + 3M ROLLING AVG")
    st.plotly_chart(style(fig, 380), use_container_width=True)

    # MoM change bars
    mom_vals  = mo["mom_pct"].iloc[1:].round(1)
    fig_mom   = go.Figure(go.Bar(
        x=mo["period"].iloc[1:],
        y=mom_vals,
        marker_color=[COLORS[2] if v > 0 else COLORS[1] for v in mom_vals],
        text=mom_vals.astype(str) + "%",
        textposition="outside",
    ))
    fig_mom.update_layout(title="PERIOD-OVER-PERIOD CHANGE (%)", yaxis_ticksuffix="%")
    st.plotly_chart(style(fig_mom, 240), use_container_width=True)


# ─────────────────────────────────────────────
# 7. FORECAST TAB
#    Universal — forecasts any numeric time-series
# ─────────────────────────────────────────────
def render_forecast_tab(df, plan):
    num_cols = [c for c in plan.get("numeric_cols", []) if c in df.columns]
    date_col = plan.get("date_col")

    if not date_col or date_col not in df.columns:
        st.info("⚠ Forecast requires a date column. None was detected in this dataset.")
        return
    if not num_cols:
        st.info("⚠ Forecast requires at least one numeric column.")
        return

    # Let user pick which numeric col to forecast if multiple exist
    if len(num_cols) > 1:
        y_col = st.selectbox("Column to forecast", num_cols)
    else:
        y_col = num_cols[0]

    n_fc = st.select_slider("Projection Horizon", options=[3, 6, 9, 12], value=6)

    full_mo = group_by_time(df, date_col, y_col, "month", "sum")
    full_mo.columns = ["period", y_col]

    if len(full_mo) < 3:
        st.warning("Need at least 3 data points to run a forecast.")
        return

    preds    = forecast_series(full_mo[y_col], n_fc)
    last_p   = pd.Period(str(full_mo["period"].iloc[-1])[:7], freq="M")
    f_labels = [(last_p + i + 1).strftime("%Y-%m") for i in range(n_fc)]

    fig_fc = go.Figure()
    fig_fc.add_trace(go.Scatter(
        x=full_mo["period"].astype(str), y=full_mo[y_col],
        name="Historical", line=dict(color="#4b5563", width=2),
        fill="tozeroy", fillcolor="rgba(75,85,99,0.08)",
    ))
    fig_fc.add_trace(go.Scatter(
        x=[str(full_mo["period"].iloc[-1])[:7]] + f_labels,
        y=[full_mo[y_col].iloc[-1]] + list(preds),
        name="Projected", line=dict(color=COLORS[0], width=2.5, dash="dash"),
        fill="tozeroy", fillcolor="rgba(240,192,64,0.06)",
    ))
    fig_fc.update_layout(title=f"{y_col.upper()} — {n_fc}-PERIOD PROJECTION")
    st.plotly_chart(style(fig_fc, 400), use_container_width=True)

    # KPIs
    current = full_mo[y_col].iloc[-1]
    growth  = (preds[-1] - current) / (current or 1) * 100
    f1, f2, f3, f4 = st.columns(4)
    f1.metric("NEXT PERIOD EST.",       fmt_value(preds[0],   "number"))
    f2.metric(f"PERIOD +{n_fc} EST.",   fmt_value(preds[-1],  "number"))
    f3.metric("PROJECTED CHANGE",       f"{growth:+.1f}%",    delta_color="inverse")
    f4.metric("MODEL", "Linear Regression",
              help="Replace with Prophet or ARIMA for seasonality-aware forecasting.")

    # Table
    st.dataframe(
        pd.DataFrame({"Period": f_labels, f"Projected {y_col}": [fmt_value(v, "number") for v in preds]}),
        use_container_width=True, hide_index=True,
    )
    st.info("⚡ Linear Regression active. Integrate Prophet for seasonal datasets.")


# ─────────────────────────────────────────────
# 8. SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.title("NEURAL ⚡")
    st.caption("UNIVERSAL DATA INTELLIGENCE")
    st.markdown("---")
    uploaded = st.file_uploader(
        "Ingest Dataset (CSV)", type=["csv"],
        help="Drop any CSV — finance, HR, sales, sports, health, logistics, etc."
    )
    st.markdown("---")
    st.caption("⚡ Groq · llama-3.3-70b-versatile\nNo fixed schema. Any CSV works.")


# ─────────────────────────────────────────────
# 9. LOAD & ANALYSE
# ─────────────────────────────────────────────
IS_SAMPLE = uploaded is None

if IS_SAMPLE:
    df_raw = generate_sample_data()
    plan   = SAMPLE_PLAN
else:
    try:
        df_raw = pd.read_csv(uploaded)
    except Exception as e:
        st.error(f"Could not read CSV: {e}")
        st.stop()

    @st.cache_data(show_spinner=False)
    def get_plan(csv_bytes: bytes) -> dict:
        tmp = pd.read_csv(io.BytesIO(csv_bytes))
        return analyse_csv_with_ai(tmp)

    with st.spinner("⚡ Groq is reading your dataset..."):
        try:
            plan = get_plan(uploaded.getvalue())
        except json.JSONDecodeError as e:
            st.error(f"AI returned malformed JSON: {e}")
            st.stop()
        except Exception as e:
            st.error(f"AI analysis failed: {e}")
            st.stop()

df       = prepare_df(df_raw, plan)
date_col = plan.get("date_col")
num_cols = [c for c in plan.get("numeric_cols", []) if c in df.columns]
cat_cols = [c for c in plan.get("category_cols", []) if c in df.columns]


# ─────────────────────────────────────────────
# 10. SIDEBAR DYNAMIC FILTERS  (built from plan)
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("### DATA SCOPE")

    # Category filters — one per detected category column (max 2)
    for cat_col in cat_cols[:2]:
        all_vals = sorted(df[cat_col].dropna().unique())
        if len(all_vals) <= 30:
            sel = st.multiselect(f"Filter: {cat_col}", all_vals, default=all_vals)
            df  = df[df[cat_col].isin(sel)]

    # Date range filter
    if date_col and "__month" in df.columns:
        months = sorted(df["__month"].dropna().unique())
        if len(months) > 1:
            sel_months = st.select_slider("Temporal Range", options=months,
                                          value=(months[0], months[-1]))
            df = df[df["__month"].between(sel_months[0], sel_months[1])]

    # Numeric range filter for first numeric col
    if num_cols:
        nc = num_cols[0]
        lo, hi = float(df[nc].min()), float(df[nc].max())
        if lo < hi:
            sel_range = st.slider(f"Range: {nc}", lo, hi, (lo, hi))
            df = df[df[nc].between(sel_range[0], sel_range[1])]


# ─────────────────────────────────────────────
# 11. HEADER
# ─────────────────────────────────────────────
st.title(plan.get("dataset_type", "Analytics Dashboard"))

if IS_SAMPLE:
    st.caption("🟡 Showing sample expense data — upload your own CSV to analyse it.")
else:
    st.caption(
        f"📄 `{uploaded.name}` · {len(df_raw):,} rows × {len(df_raw.columns)} cols"
        f"  —  {plan.get('dataset_summary','')}"
    )

# ─────────────────────────────────────────────
# 12. KPIs  (fully AI-driven)
# ─────────────────────────────────────────────
kpis = plan.get("kpis", [])
if kpis:
    kpi_cols = st.columns(len(kpis))
    for col_ui, kpi in zip(kpi_cols, kpis):
        c   = kpi.get("col")
        agg = kpi.get("agg", "count")
        fmt = kpi.get("format", "number")
        if not c or c not in df.columns:
            continue
        try:
            val = {
                "sum":     df[c].sum(),
                "mean":    df[c].mean(),
                "count":   len(df[c].dropna()),
                "max":     df[c].max(),
                "min":     df[c].min(),
                "nunique": df[c].nunique(),
            }.get(agg, len(df[c].dropna()))
            col_ui.metric(kpi.get("label", c), fmt_value(val, fmt))
        except Exception:
            pass

st.markdown("---")


# ─────────────────────────────────────────────
# 13. TABS  (fully AI-driven — tab names & charts
#     all come from the plan, not hardcoded)
# ─────────────────────────────────────────────
tabs_plan = plan.get("tabs", [])

# Ensure there's always a Forecast tab if date + numeric exist
has_forecast_tab = any("FORECAST" in t.get("label","").upper() for t in tabs_plan)
if not has_forecast_tab and date_col and num_cols:
    tabs_plan = list(tabs_plan) + [{"label": "◈ FORECAST", "charts": []}]

if not tabs_plan:
    st.warning("No tabs were generated. Check your dataset.")
    st.stop()

tab_labels  = [t["label"] for t in tabs_plan]
tab_widgets = st.tabs(tab_labels)

for tab_widget, tab_def in zip(tab_widgets, tabs_plan):
    with tab_widget:
        label  = tab_def.get("label", "")
        charts = tab_def.get("charts", [])

        # ── FORECAST tab — always rendered procedurally ──
        if "FORECAST" in label.upper():
            render_forecast_tab(df, plan)
            continue

        # ── OVERVIEW tab — KPI summary + charts + data table ──
        if "OVERVIEW" in label.upper():
            if charts:
                if len(charts) >= 2:
                    c_l, c_r = st.columns([2, 3])
                    with c_l: render_chart(df, charts[0], plan, height=300)
                    with c_r: render_chart(df, charts[1], plan, height=300)
                    for ch in charts[2:]:
                        render_chart(df, ch, plan)
                else:
                    render_chart(df, charts[0], plan)

            # Data preview table
            st.subheader("DATA PREVIEW")
            visible_cols = [c for c in df.columns if not c.startswith("__")][:8]
            st.dataframe(df[visible_cols].head(10), use_container_width=True, hide_index=True)
            continue

        # ── TRENDS tab — if date exists, add rolling avg on top of AI charts ──
        if "TREND" in label.upper() and date_col and num_cols:
            primary_y = num_cols[0]
            render_trend_with_rolling(df, date_col, primary_y, primary_y.upper(), plan)
            # Render remaining AI charts in this tab below the trend
            for ch in charts:
                render_chart(df, ch, plan)
            continue

        # ── All other tabs — render AI charts in a 2-col grid ──
        if not charts:
            st.info("No charts defined for this tab.")
            continue

        pairs = [charts[i:i+2] for i in range(0, len(charts), 2)]
        for pair in pairs:
            cols = st.columns(len(pair))
            for col_ui, ch in zip(cols, pair):
                with col_ui:
                    render_chart(df, ch, plan)

        # Summary stats table for segment-like tabs
        if "SEGMENT" in label.upper() or "BREAKDOWN" in label.upper() or "DISTRIBUTION" in label.upper():
            if cat_cols and num_cols:
                st.subheader(f"{cat_cols[0].upper()} SUMMARY")
                summary = (df.groupby(cat_cols[0])[num_cols[0]]
                             .agg(Total="sum", Mean="mean", Min="min", Max="max", Count="count")
                             .round(2).reset_index()
                             .sort_values("Total", ascending=False))
                st.dataframe(summary, use_container_width=True, hide_index=True)


# ─────────────────────────────────────────────
# 14. EXPANDERS
# ─────────────────────────────────────────────
st.markdown("---")

with st.expander("🔍 Raw data explorer", expanded=False):
    c1, c2, c3 = st.columns(3)
    c1.markdown(f"**Date col:** `{plan.get('date_col') or '—'}`")
    c2.markdown("**Numeric:** " + " ".join([f"`{c}`" for c in plan.get("numeric_cols", [])]))
    c3.markdown("**Category:** " + " ".join([f"`{c}`" for c in plan.get("category_cols", [])]))
    visible_df = df[[c for c in df.columns if not c.startswith("__")]]
    st.dataframe(visible_df, use_container_width=True, hide_index=True)

with st.expander("🧠 AI Chart Reasoning", expanded=False):
    for tab_def in tabs_plan:
        if tab_def.get("charts"):
            st.markdown(f"**{tab_def['label']}**")
            for i, ch in enumerate(tab_def["charts"], 1):
                st.markdown(f"  {i}. *{ch.get('title','')}* — {ch.get('reasoning','')}")