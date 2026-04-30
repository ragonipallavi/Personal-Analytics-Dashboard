# ⚡ Neural Analytics — Universal AI-Powered CSV Dashboard

> Drop any CSV. The AI figures out the rest.

A Streamlit dashboard that uses **Groq + LLaMA 3.3 70B** to automatically analyse any CSV file, detect column types, and generate a fully tailored analytics dashboard — tabs, charts, KPIs, filters, and a forecast — with zero hardcoded column names.

---

## ✨ Features

- **Universal CSV support** — works with any dataset: finance, HR, sales, e-commerce, healthcare, sports, logistics, surveys, and more
- **AI-powered schema detection** — Groq reads your column names, types, and sample rows and decides what to visualise
- **Auto-generated tabs & charts** — tab names, chart types, axes, and aggregations are all chosen by the AI for your specific data
- **Dynamic KPIs** — 4 metrics surfaced automatically based on what matters in your dataset
- **Smart filters** — sidebar filters (category, date range, numeric range) built from detected columns
- **Trend analysis** — time-series line chart with 3-period rolling average and period-over-period % change
- **Linear forecast** — projects any numeric time-series forward 3–12 periods
- **AI reasoning panel** — expandable section explaining why each chart was chosen
- **Dark neural UI** — professional dark theme with pill navigation tabs and gold accent

---

## 🖥️ Demo

On launch (no CSV uploaded), the app shows a built-in sample personal expense dataset so you can explore the UI immediately.

| Tab | What it shows |
|-----|--------------|
| ❖ Overview | KPIs, two summary charts, data preview table |
| ⚑ Trends | Time-series with rolling avg + MoM change bars |
| 🗂 Segments | Category breakdown + summary stats table |
| ◈ Forecast | Linear regression projection for any numeric column |

> Tab labels and contents adapt to each dataset — an HR CSV will produce different tabs than a sales CSV.

---

## 🚀 Quick Start

### 1. Clone the repo

```bash
git clone https://github.com/your-username/neural-analytics.git
cd neural-analytics
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Set your Groq API key

```bash
export GROQ_API_KEY=gsk_...        # macOS / Linux
set GROQ_API_KEY=gsk_...           # Windows CMD
$env:GROQ_API_KEY="gsk_..."        # Windows PowerShell
```

Get a free API key at [console.groq.com](https://console.groq.com).

### 4. Run the app

```bash
streamlit run main.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## 📦 Requirements

```
streamlit
pandas
plotly
groq
scikit-learn
```

Or install directly:

```bash
pip install streamlit pandas plotly groq scikit-learn
```

---

## 📁 Project Structure

```
neural-analytics/
├── main.py          # Entire application (monolith)
├── expenses.csv     # Sample dataset to test with
├── requirements.txt
└── README.md
```

---

## 📊 Supported CSV Formats

There are **no required column names**. The AI adapts to whatever your CSV contains. Some examples of datasets that work out of the box:

| Dataset Type | Example Columns |
|---|---|
| Personal Finance | date, amount, category, payment_method |
| E-commerce Sales | order_date, revenue, product, region, quantity |
| HR / Employees | hire_date, salary, department, gender, tenure |
| Healthcare | date, diagnosis, cost, age, ward |
| Sports Stats | match_date, team, goals, assists, result |
| Survey Results | response_date, score, segment, question |
| Logistics | shipment_date, weight, destination, carrier, cost |

The only soft requirement: having at least one column with meaningful values. A date column and a numeric column unlock trends and forecasting.

---

## ⚙️ How It Works

```
CSV Upload
    │
    ▼
Groq AI (llama-3.3-70b-versatile)
    │  Receives: column names, dtypes, unique counts,
    │            null counts, descriptive stats, 10 sample rows
    │  Returns:  JSON plan with column roles, KPIs, tabs, chart specs
    │
    ▼
prepare_df()
    │  Parses dates, coerces numerics, adds __month / __year helpers
    │
    ▼
Dynamic Sidebar Filters
    │  Category multiselect, date range slider, numeric range slider
    │  All built from the AI plan — not hardcoded
    │
    ▼
Tabs + Charts + KPIs
    │  render_chart() handles: bar, line, area, pie,
    │  scatter, histogram, box — with auto aggregation
    │
    ▼
Forecast Tab
    └  Linear Regression via scikit-learn
       (swap for Prophet / ARIMA for production)
```

---

## 🔧 Configuration

| Setting | Where | Default |
|---|---|---|
| Groq model | `analyse_csv_with_ai()` | `llama-3.3-70b-versatile` |
| Max AI tokens | `analyse_csv_with_ai()` | `2000` |
| Forecast horizon options | `render_forecast_tab()` | 3, 6, 9, 12 months |
| Rolling average window | `render_trend_with_rolling()` | 3 periods |
| Max category filter values | Sidebar | 30 unique values |
| Sample rows sent to AI | `analyse_csv_with_ai()` | 10 rows |

---

## 🛣️ Roadmap

- [ ] Multi-file upload and dataset comparison
- [ ] Export dashboard as PDF report
- [ ] Prophet / ARIMA integration for seasonal forecasting
- [ ] Natural language query bar ("show me top 5 categories this month")
- [ ] Streamlit Cloud one-click deploy button
- [ ] Multi-page architecture (split from monolith)

---

## 🤝 Contributing

Pull requests are welcome. For major changes, open an issue first to discuss what you'd like to change.

1. Fork the repo
2. Create a feature branch (`git checkout -b feature/my-feature`)
3. Commit your changes (`git commit -m 'Add my feature'`)
4. Push to the branch (`git push origin feature/my-feature`)
5. Open a Pull Request

---

## 📄 License

MIT License — free to use, modify, and distribute.

---

## 🙏 Acknowledgements

- [Groq](https://groq.com) — LPU inference for near-instant AI responses
- [LLaMA 3.3 70B](https://ai.meta.com/llama/) by Meta — the model powering schema analysis
- [Streamlit](https://streamlit.io) — the app framework
- [Plotly](https://plotly.com) — interactive charts
