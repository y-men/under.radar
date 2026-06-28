# Roadmap: Oversold Stock Screening with Fine-Tuned LLMs

## Vision

Build an AI-powered system that automatically discovers oversold stocks, ranks them, and presents actionable findings with explanations. The system uses fine-tuned Gemini 2.5 Flash models on Vertex AI, orchestrated by a LangGraph agent, with a Swiss-minimalism web UI.

## Current State (as of Feb 2026)

### What exists today
- **Fine-tuning package** (`packages/finetune/`): LoRA fine-tuning of Phi-3-mini for domain Q&A. Teaches the model oversold stock vocabulary and reasoning patterns. Does NOT do actual stock screening - it's pure knowledge injection via Q&A text pairs.
- **RAG package** (`packages/rag/`): LangChain + Pinecone + GPT-4o-mini for document Q&A over value investing books. Streamlit chat UI.
- **Web UI** (`packages/web/`): FastAPI + Jinja2 presentation layer. Swiss minimalism design with card/list views, sparkline charts, expandable rows. Currently serves mock data at `GET /api/demo`. Run with `uv run web`.
- **Training data** (`data/raw/data_*.md`): Hand-written Q&A pairs about oversold stock concepts. ~20+ examples covering RSI, technical analysis, value investing patterns.

### Key architectural decision
The current Phi-3 fine-tuning only teaches the model to *talk about* oversold stocks. It cannot *find* them because it has no access to market data and no structured features. The new approach shifts to models that can actually screen and rank stocks given real market data.

---

## Target Architecture

```
                                    +------------------+
                                    |   Cloud Run Job  |
                                    |   (Periodic)     |
                                    |                  |
                                    |  Tavily scraper  |
                                    |  Market data APIs|
                                    +--------+---------+
                                             |
                                             v
                                    +------------------+
                                    |   Data Store     |
                                    |  (BigQuery or    |
                                    |   Parquet/JSON)  |
                                    +--------+---------+
                                             |
                              +--------------+--------------+
                              |                             |
                              v                             v
                    +------------------+          +------------------+
                    | Screening Model  |          | Explanation Model|
                    | (Gemini Flash    |          | (Gemini Flash    |
                    |  fine-tuned)     |          |  fine-tuned)     |
                    |                  |          |                  |
                    | Input: stock data|          | Input: stock +   |
                    | Output: score +  |          |   screening result|
                    |   signals        |          | Output: detailed |
                    +--------+---------+          |   analysis       |
                              |                   +--------+---------+
                              |                             |
                              v                             v
                    +------------------------------------------+
                    |           LangGraph Agent                |
                    |                                          |
                    |  1. Fetch latest data from store         |
                    |  2. Run screening model on candidates    |
                    |  3. Rank by oversold score               |
                    |  4. Run explanation model on top 10      |
                    |  5. Return ranked + explained results    |
                    +---------------------+--------------------+
                                          |
                                          v
                    +------------------------------------------+
                    |           Web UI (FastAPI)               |
                    |  GET /api/oversold -> top 10 results     |
                    |  GET / -> rendered UI                    |
                    +------------------------------------------+
```

---

## Implementation Plan

### Phase 1: Data Collection Pipeline
**Goal**: Periodic scraper that collects structured stock data and stores it for model training and live screening.

#### 1.1 Define data schema
Decide what data points to collect per stock. These become the "features" for the screening model.

**Technical indicators** (computed from price history):
- RSI (14-day)
- MACD (signal line crossover)
- Bollinger Band position (% distance from lower band)
- Volume vs 20-day average
- Price change: 7d, 30d, 90d
- 52-week high/low position

**Fundamental data**:
- P/E ratio (and vs sector average)
- P/B ratio
- Free cash flow yield
- Debt-to-equity
- Revenue growth YoY
- Dividend yield

**Sentiment/qualitative**:
- Recent news sentiment (via Tavily)
- Insider buying/selling activity
- Analyst rating changes
- Short interest %

**Identifiers**:
- Ticker, company name, sector, market cap

#### 1.2 Build the scraper
- Use Tavily (already in project deps) for news and web data
- Add a market data API for price/fundamentals (candidates: yfinance, Alpha Vantage, Polygon.io, Financial Modeling Prep)
- Cloud Run Job for periodic execution (daily or weekly)
- Store results in structured format (start with JSON/Parquet files, graduate to BigQuery if needed)

**Spike**: Single script that fetches data for 10 known stocks, computes technical indicators, and saves as structured JSON.

#### 1.3 Compute technical indicators
- Use a library like `ta` (Technical Analysis) or `pandas-ta` to compute RSI, MACD, Bollinger from price history
- This is the "feature engineering" step - transforming raw price data into meaningful signals

---

### Phase 2: Training Data Generation
**Goal**: Create labeled training examples for the screening model in a format suitable for Vertex AI SFT.

#### 2.1 Design the training data format
The screening model input/output format (text-based for SFT):

```
Input:
"Analyze this stock for oversold conditions:
INTC (Intel Corporation) | Sector: Semiconductors | Market Cap: 94B
Price: $22.45 | 7d: -8.2% | 30d: -18.2% | 90d: -32.1%
RSI(14): 24.5 | MACD: bearish crossover 5d ago
Bollinger: 12% below lower band | Volume: 2.3x 20d avg
P/E: 12.3 (sector avg: 22.1) | P/B: 1.1 | FCF yield: 6.2%
Insider activity: 3 buys in 30d | Short interest: 4.2%
News sentiment: -0.6 (negative)"

Output:
"oversold_score: 8.5
confidence: high
primary_signals: RSI deep oversold at 24.5, P/E 44% below sector, high insider buying
secondary_signals: extreme volume spike, below Bollinger lower band
risk_flags: ongoing foundry transition, high capex cycle
catalyst_potential: CHIPS Act funding, AI chip demand recovery
recommendation: strong oversold candidate for watchlist"
```

#### 2.2 Generate labels using Gemini Pro (distillation approach)
- Use Gemini Pro (or 2.5 Pro) as the "teacher" model
- Feed it historical stock data + known outcomes (did the stock recover within 30/60/90 days?)
- Have it generate structured screening outputs
- These become the SFT training examples for Gemini Flash

**Why distillation**: Creating expert-quality labels manually is slow. Using a larger model to label data for a smaller model is a proven approach. Flash learns to replicate Pro's reasoning at lower cost.

#### 2.3 Historical data for label validation
- Collect historical cases where stocks were oversold (RSI < 30) and track what happened next
- Positive examples: stocks that recovered 10%+ within 60 days
- Negative examples: stocks that stayed oversold or declined further (value traps)
- This gives us ground truth to validate model predictions

---

### Phase 3: Vertex AI Model Training
**Goal**: Fine-tune Gemini 2.5 Flash for screening and explanation using Vertex AI.

#### 3.1 Basic SFT (Supervised Fine-Tuning)
- Upload training data to GCS in Vertex AI's expected JSONL format
- Use Vertex AI SDK to create a fine-tuning job for Gemini 2.5 Flash
- Start with the screening model
- Validate with a held-out test set

Reference: `_prompts/2. implementing vertex AI supervised fine-tuning.md`

#### 3.2 Add evals and hyperparameter tuning
- Define evaluation metrics:
  - For screening: accuracy of oversold_score vs actual recovery
  - For explanation: quality of reasoning (human eval or LLM-as-judge)
- Experiment with hyperparameters: learning rate, epochs, batch size
- Track experiments (Vertex AI Experiments or W&B)

#### 3.3 Distillation / Preference Tuning
- Once base SFT model exists, generate preference pairs:
  - Same input, two outputs: one good screening, one bad
  - Use DPO (Direct Preference Optimization) to improve ranking quality
- Or use RLHF with human feedback on screening quality

#### 3.4 Explanation model
- Separate fine-tuning job for the explanation model
- Input: stock data + screening model's output
- Output: detailed human-readable analysis with justifications
- Training data: curated explanations (can also use distillation from Pro)

---

### Phase 4: LangGraph Agent
**Goal**: Orchestration layer that ties data, models, and presentation together.

#### 4.1 Agent design
LangGraph agent with tools:
- `fetch_market_data`: Get latest data from the data store
- `screen_stock`: Call the screening model via Vertex AI endpoint
- `explain_stock`: Call the explanation model
- `rank_results`: Sort by oversold_score, return top N

#### 4.2 Agent workflow
```
Start
  -> Fetch candidate stocks (from data store or screener universe)
  -> For each candidate: run screening model
  -> Rank by oversold_score
  -> Take top 10
  -> For each top 10: run explanation model
  -> Format results
  -> Return to API
End
```

#### 4.3 Integration with web UI
- New endpoint: `GET /api/oversold` (replaces mock `/api/demo`)
- Agent runs on-demand or returns cached results
- Results feed into the existing card/list UI

---

### Phase 5: XGBoost Screening Optimization
**Goal**: Add a fast, numerically precise pre-screening layer that filters the stock universe before the LLM models run, reducing inference costs and improving ranking accuracy.

#### 5.1 Training data from Phase 1-3
- By this point we have structured numerical features per stock (Phase 1) and labeled outcomes from the LLM screening + historical recovery data (Phase 2-3)
- This labeled dataset is exactly what XGBoost needs: rows of numerical features + a target (oversold_score or binary recovered/didn't)

#### 5.2 Feature matrix
Use the same features collected in Phase 1, but as pure numbers (no text wrapping):
- RSI(14), MACD histogram, Bollinger %B, volume ratio
- Price change 7d/30d/90d, 52-week position
- P/E ratio vs sector, P/B, FCF yield, debt-to-equity
- Short interest %, insider buy/sell ratio
- News sentiment score

#### 5.3 Model training
- Use XGBoost (or LightGBM) for binary classification or regression
- Target: oversold_score from LLM labels, or actual price recovery % as ground truth
- Fast to train, fast to iterate, interpretable feature importance
- Cross-validate with time-aware splits (no future leakage)

#### 5.4 Integration with agent pipeline
Updated workflow:
```
Start
  -> Fetch candidate universe (e.g. S&P 500)
  -> XGBoost pre-screen: score all candidates (milliseconds)
  -> Take top 30-50 by XGBoost score
  -> Run LLM screening model on shortlist (deeper analysis)
  -> Rank by combined score
  -> Take top 10
  -> Run explanation model
  -> Return to API
End
```

**Why this matters**: XGBoost can score 500 stocks in milliseconds. Running Gemini Flash on 500 stocks is slow and expensive. The hybrid approach gives you speed + depth.

#### 5.5 Feature importance feedback loop
- XGBoost gives explicit feature importance rankings
- Use this to refine what data the scraper collects and what the LLM focuses on
- If RSI and P/E dominate, maybe simplify the data pipeline
- If sentiment matters more than expected, invest in better news scraping

---

### Phase 6: Production Hardening
**Goal**: Make it reliable and observable.

- Cloud Run for the web service (already familiar infrastructure)
- Cloud Run Jobs for the periodic scraper
- Vertex AI endpoints for model serving
- Monitoring and alerting
- Cost controls on Vertex AI inference
- Rate limiting on market data APIs

---

## Tech Stack Summary

| Component | Technology | Status |
|-----------|-----------|--------|
| Web UI | FastAPI + Jinja2 | Done (mock data) |
| Data scraping | Tavily + market data API | Not started |
| Periodic jobs | Cloud Run Jobs | Not started |
| Data storage | JSON/Parquet -> BigQuery | Not started |
| Feature engineering | pandas-ta / ta library | Not started |
| Label generation | Gemini Pro (distillation) | Not started |
| Screening model | Gemini 2.5 Flash SFT (Vertex AI) | Not started |
| Explanation model | Gemini 2.5 Flash SFT (Vertex AI) | Not started |
| Agent orchestration | LangGraph | Not started |
| XGBoost pre-screening | XGBoost / LightGBM | Not started |
| Deployment | Cloud Run + Terraform | Existing patterns |

## Dependencies and API Keys Needed

- **Vertex AI**: GCP project with Vertex AI API enabled
- **Market data API**: yfinance (free), Alpha Vantage (free tier), or Polygon.io (paid)
- **Tavily**: Already configured in `.env`
- **GCS bucket**: For training data and model artifacts

## Suggested Order of Execution

1. **Phase 1.1-1.2**: Data schema + scraper spike (fetch 10 stocks, compute indicators)
2. **Phase 2.1**: Design and validate training data format
3. **Phase 2.2**: Generate training data via Gemini Pro distillation
4. **Phase 3.1**: Basic SFT on Vertex AI
5. **Phase 4.1-4.2**: LangGraph agent with screening model
6. **Phase 4.3**: Connect agent to web UI (replace mock data)
7. **Phase 3.2-3.3**: Iterate on model quality
8. **Phase 5**: XGBoost pre-screening layer
9. **Phase 6**: Production hardening

---

## Open Questions

- Which market data API to use? (yfinance is free but unreliable, paid APIs are more stable)
- How many stocks in the screening universe? (S&P 500? Russell 2000? Custom watchlist?)
- How often should the scraper run? (Daily pre-market? Weekly?)
- GCP project setup - existing project or new one?
- Budget constraints for Vertex AI fine-tuning and inference?
