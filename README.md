# Multi-Agent Business Analyst

An agentic AI business intelligence system built with LangChain and LangGraph.

A business owner does not want a chart. They want to know what is happening in their business,
why it is happening, and what to do next. This application answers those three questions by
putting a team of specialist AI analysts to work on the transaction data: a supervisor decides
who is needed, the specialists investigate in parallel using real analysis tools, a strategy
agent works out what their separate findings mean together, and a verification agent re-checks
every figure before any of it reaches the screen.

![Executive Overview](assets/screenshots/01-executive-overview.png)

---

## Contents

- [The business problem](#the-business-problem)
- [How it works](#how-it-works)
- [Architecture](#architecture)
- [Verification: how findings are checked](#verification-how-findings-are-checked)
- [Key features](#key-features)
- [Screenshots](#screenshots)
- [Technology stack](#technology-stack)
- [Installation](#installation)
- [Running the application](#running-the-application)
- [Example questions](#example-questions)
- [The dataset](#the-dataset)
- [Testing and evaluation](#testing-and-evaluation)
- [Project structure](#project-structure)
- [Business value](#business-value)
- [Limitations](#limitations)
- [Future improvements](#future-improvements)
- [Development and collaboration](#development-and-collaboration)

---

## The business problem

Most small and mid-sized businesses are sitting on years of transaction data and getting almost
nothing from it. The reporting they have tells them what the totals were. It does not tell them
that revenue grew while profit fell, that the growth came entirely from existing customers, or
that their largest category by sales is one of their worst by margin.

Answering those questions today means someone who knows pandas, SQL and enough statistics to
avoid fooling themselves. Most businesses do not have that person. This project is an attempt to
put that capability behind a text box.

The system this repository builds will, from a plain-English question:

- work out which kinds of analysis the question actually requires;
- run those analyses against the real transaction table;
- reconcile the findings against each other;
- check that every number quoted matches the calculation that produced it;
- and return a prioritised set of actions, each tied to the evidence behind it.

---

## How it works

The user asks a question. Behind the page:

1. **The Data Analyst** profiles the dataset and checks it for problems — missing values,
   duplicates, negative amounts, profit that does not reconcile to revenue minus cost. Nothing is
   concluded from data that has not been checked.

2. **The Supervisor** reads the question and decides which specialists it needs. *"Which region is
   underperforming?"* needs the sales analyst; it does not need a forecast. *"Give me a complete
   business analysis"* needs all four. Specialists that are not selected never run.

3. **The specialists investigate in parallel.** Each has its own remit and its own tools:

   | Agent | Question it answers | Tools it can call |
   |---|---|---|
   | Sales Analyst | What sold, where, and which way is it moving? | sales metrics, breakdowns by any dimension, growth, product performance, anomaly detection, trading rhythm |
   | Customer Analyst | Who is buying, how often, and is the base healthy? | customer metrics, behavioural segmentation, new vs returning, high-value customers |
   | Financial Analyst | What does the business actually earn? | profit and margin, profitability by dimension, discount impact, margin trend, high-sales/low-margin lines |
   | Forecasting Analyst | What do the next two weeks look like? | demand forecast with backtested accuracy, recent trend |

   The agents decide which tools to call; the tools run real pandas and scikit-learn calculations
   against the filtered order table and return actual numbers.

4. **The Strategy Agent** puts the reports side by side. This is where the collaboration pays
   off. The sales analyst can see a category shrinking and the financial analyst can see the same
   category carries an unusual margin, but neither alone can say what that combination means.

5. **The Verification Agent** audits the result — described in its own section below — and sends
   anything that does not reconcile back for recalculation.

6. **The report** is assembled only after that check passes, or after the retry budget is spent,
   in which case the unresolved concerns are stated in the report rather than quietly dropped.

---

## Architecture

```text
                                  User question
                                        │
                                        ▼
                              ┌──────────────────┐
                              │  inspect_data    │  Data Analyst:
                              │                  │  profile + quality check
                              └────────┬─────────┘
                                       ▼
                              ┌──────────────────┐
                              │  plan_analysis   │  Supervisor:
                              │                  │  who does this question need?
                              └────────┬─────────┘
                                       │  conditional fan-out
              ┌────────────┬───────────┴───────────┬────────────┐
              ▼            ▼                       ▼            ▼
        ┌──────────┐ ┌──────────┐          ┌───────────┐ ┌──────────┐
        │  Sales   │ │ Customer │          │ Financial │ │ Forecast │
        │  Agent   │ │  Agent   │          │   Agent   │ │  Agent   │
        └────┬─────┘ └────┬─────┘          └─────┬─────┘ └────┬─────┘
             │            │                      │            │
             └────────────┴──────────┬───────────┴────────────┘
                                     ▼
                             ┌───────────────┐
                             │  consolidate  │   branches rejoin
                             └───────┬───────┘
                                     ▼
                          ┌─────────────────────┐
                          │ strategy_synthesis  │   Strategy Agent
                          └──────────┬──────────┘
                                     ▼
                          ┌─────────────────────┐
                          │  verify_findings    │   Verification Agent
                          └──────────┬──────────┘
                                     │
                    needs revision   │   verified
                 ┌───────────────────┴──────────────────┐
                 ▼                                      ▼
        ┌─────────────────┐                   ┌──────────────────┐
        │ rerun_analyses  │ ── back to ──▶    │ generate_report  │
        │ (with feedback) │    synthesis      └────────┬─────────┘
        └─────────────────┘                            ▼
              bounded by MAX_VERIFICATION_RETRIES     END
```

The graph is a real LangGraph `StateGraph`, not a sequence of calls dressed up as one:

- **Conditional fan-out.** `plan_analysis` routes to a *list* of specialist nodes, so the
  supervisor's decision genuinely controls which agents execute. The unselected ones never run.
- **Parallel execution and a join.** The selected specialists run concurrently and `consolidate`
  waits only for the branches that were actually triggered.
- **Typed shared state.** Every node reads and writes one `BusinessAnalysisState`. Keys that
  parallel branches both write (activity log, tool calls, warnings) carry reducers so their
  updates merge instead of overwriting one another.
- **A bounded cycle.** Verification can route work back for recalculation, through synthesis and
  into verification again. The retry counter is part of the state and the router enforces the
  limit, so the loop always terminates.

---

## Verification: how findings are checked

This is the part of the project I would most want a reviewer to look at, because "an agent checks
the other agents" is usually theatre — a second model asked whether the first model seems right.

It is done differently here.

**Every figure any tool computes is recorded.** The tools run inside an analysis context that
holds the filtered order table and a *metric ledger*. When a tool returns, its result is flattened
into dotted keys and stored: `sales_by_category.Electronics.margin_pct = 16.63`.

**Agents must cite, not assert.** An agent's report is a structured object, not prose. Each
finding carries `evidence` — the metric keys and values it rests on. The agents are shown real
keys from their own tool results, so citing correctly is the path of least resistance.

**The audit is arithmetic, not opinion.** Each cited figure is looked up in the ledger and
compared against what was actually calculated, within a configurable tolerance. A claim comes back
as `ok`, `mismatch` (the number is wrong) or `unsupported` (the metric does not exist). An agent
that quoted several figures and matched none of them is flagged as unverifiable — as bad as being
wrong, because nothing it said can be checked.

**Then, and only then, a model reviews the reasoning** — for the things arithmetic cannot catch:
two analysts contradicting each other, a conclusion that overstates its evidence, a recommendation
that does not follow from any finding.

**Blocking issues go back to the analyst that made them**, with the verifier's specific objection,
and that analyst recalculates. The strategy report is rebuilt from the corrected figures before
verification runs again.

The result is visible in the interface: *"All 54 figures quoted in this analysis were re-checked
against the calculations that produced them."* When something cannot be reconciled, the report
says so on its face, and when no finding reached the verifier at all it says that instead of
claiming a clean bill of health.

The strategy agent, which synthesises rather than calculates, is given an explicit allow-list of
the figures the specialists already cited and may quote nothing else — it has no way to derive a
new number, so it is not permitted to produce one.

---

## Key features

**Agentic analysis**
- Eight agent roles with genuinely distinct remits: a supervisor, a data analyst, four
  specialists, a strategy agent and a verifier
- A supervisor that routes each question to only the specialists it needs
- LangGraph orchestration with parallel execution, conditional edges and a bounded retry cycle
- Real LangChain tool calling — every tool runs an actual calculation over the data
- Structured outputs throughout, so findings can be audited rather than skimmed

**Business intelligence**
- Sales: trend, mix, growth by category, region, channel and product, weekly and seasonal rhythm
- Customers: behavioural segmentation, retention, concentration, new against returning revenue
- Finance: margin, discount cost, promotional lift, and where sales and profit disagree
- Forecasting: 7–28 day demand and revenue outlook with a backtested accuracy figure
- An anomaly detector that reports genuine surprises rather than ordinary seasonality

**Decision support**
- A business health score built from five measured components, each shown with its own value
- Prioritised recommendations — 🔴 High Priority, 🟠 Monitor, 🟢 Opportunity — each tied to evidence
- A downloadable management report
- Plain business language throughout: *"profit margin is under pressure"*, not *"margin variance detected"*

**Engineering**
- The dashboard works with no language model configured; only the AI analyst layer needs one
- The model provider is a one-line change in `.env` — no agent imports a vendor SDK
- 123 tests covering the data, the analytics, the tools, the ledger, the agents and the graph
- A seven-question evaluation suite that scores routing, grounding and relevance end to end

---

## Screenshots

| | |
|---|---|
| ![AI Business Analyst](assets/screenshots/02-ai-business-analyst.png) | ![Analysis in progress](assets/screenshots/03-multi-agent-analysis.png) |
| **AI Business Analyst** — ask in plain English | **A completed analysis** — every figure re-checked against the data |
| ![Sales Intelligence](assets/screenshots/04-sales-intelligence.png) | ![Customer Intelligence](assets/screenshots/05-customer-intelligence.png) |
| **Sales Intelligence** | **Customer Intelligence** |
| ![Financial Intelligence](assets/screenshots/06-financial-intelligence.png) | ![Forecast](assets/screenshots/07-forecast.png) |
| **Financial Intelligence** — sales are not profit | **Forecast** — with a backtested accuracy figure |
| ![Recommendations](assets/screenshots/08-recommendations.png) | ![Analysis Details](assets/screenshots/09-analysis-details.png) |
| **Recommendations** — prioritised, with the rule behind each one | **Analysis Details** — how the workflow runs, and the data-quality check |

---

## Technology stack

| Layer | Choice |
|---|---|
| Orchestration | LangGraph — stateful multi-agent workflow with conditional routing |
| Agents and tools | LangChain — tool calling and structured output |
| Language model | Google Gemini by default; OpenAI, Anthropic or Ollama by changing one line |
| Analysis | pandas, NumPy |
| Forecasting | scikit-learn (ridge regression on calendar features) |
| Charts | Plotly |
| Interface | Streamlit |
| Testing | pytest |

---

## Installation

Requires Python 3.11 or newer.

```bash
git clone https://github.com/ZaghamAzeem/AI-Agents.git
cd AI-Agents/multi-agent-business-analyst

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

### Environment variables

```bash
cp .env.example .env
```

Then open `.env` and add the key for whichever provider you want to use:

```ini
LLM_PROVIDER=google              # google | openai | anthropic | ollama
LLM_MODEL=gemini-2.5-flash
GOOGLE_API_KEY=your_key_here
```

`.env` is listed in `.gitignore` and must never be committed. The dashboard, the analytics and
the forecast all work without a key — only the AI analyst layer needs one.

### Generate the dataset

```bash
python data/make_dataset.py
```

This writes two years of synthetic NovaMart Retail transactions to `data/business_data.csv`.
The seed is fixed, so the output is identical every time.

---

## Running the application

```bash
streamlit run app.py
```

Then open http://localhost:8501.

```bash
pytest                      # run the test suite
python scripts/evaluate.py  # score the analyst on the evaluation questions (needs a model)
```

---

## Example questions

- How are sales performing?
- Why did profit decline even though sales are growing?
- Which products are performing best?
- Which category generates the most profit?
- Which customers are most valuable?
- Which regions are underperforming?
- Are discounts helping sales?
- What should management focus on?
- What do you expect next week?
- Give me a complete business analysis

---

## The dataset

NovaMart Retail is a fictional retailer. The dataset is generated locally by
`data/make_dataset.py` — around 33,000 order lines across 20,000 orders, 5,000 customers, 48
products and two years of trading, from a fixed seed.

It is deliberately not random. The generator builds in the patterns a real retailer would show,
because an analyst that finds nothing in noise proves nothing:

- **Seasonality** — a holiday build-up through November and December, a January trough, a summer dip
- **A weekly rhythm** — Friday and Saturday well above Monday
- **Category divergence** — Electronics fading through the second year, Beauty accelerating
- **Regional divergence** — West and North growing, South declining
- **A margin squeeze** — cost inflation running ahead of price inflation, and discount depth
  growing in Electronics and Apparel
- **Promotional campaigns** — Black Friday, festive weeks, a flash sale
- **Two disruptions** — a supply problem and a payment outage, for the anomaly detector to find
- **A minor data-quality wrinkle** — a fraction of a percent of orders with no settled payment method

The result is a business with a real story: **revenue up 4.7% year on year, profit down 17.6%**,
driven by discounting and a mix shift towards a large, thin-margin category. That is the kind of
thing a manager needs to be told, and it is what the agents find.

---

## Testing and evaluation

```bash
pytest
```

123 tests, no network calls and no API key required:

| Area | What is covered |
|---|---|
| Data | Schema, date validity, non-negative amounts, profit reconciling to revenue minus cost, reproducibility of the seed, and that the generated data actually contains the patterns the agents look for |
| Data quality | Detection of broken profit, negative revenue, duplicates and an empty selection |
| Analytics | Sales totals, margins, shares summing to 100%, growth bases, segmentation, discount bands, promotional lift |
| Forecasting | Horizon length, non-negative output, the range bracketing the forecast, honest accuracy bounds, and a clear refusal on short history |
| Tools and ledger | Every tool runs; recorded figures match what the model was shown; the ledger confirms accurate claims, rejects wrong ones, rejects invented metrics and refuses ambiguous keys |
| Agents | The citation audit on known-good and known-bad reports; only blocking issues trigger rework; feedback reaches the right analyst |
| Graph | Compilation, node labelling, routing honouring the supervisor, the retry budget terminating the loop, state reducers merging parallel branches, and the whole workflow completing with no model configured |

The end-to-end evaluation is separate, because it needs a real model:

```bash
python scripts/evaluate.py
```

It runs seven representative business questions and scores each on three things: whether the
supervisor involved the specialists the question required, whether the figures quoted reconciled
with the data, and whether the answer addressed what was asked.

---

## Project structure

```text
multi-agent-business-analyst/
├── app.py                       # Streamlit entry point, navigation and filters
├── requirements.txt
├── .env.example
├── data/
│   ├── make_dataset.py          # Synthetic dataset generator (fixed seed)
│   └── business_data.csv        # Generated transactions
├── scripts/
│   └── evaluate.py              # End-to-end evaluation suite
├── src/
│   ├── config.py                # All settings and secrets, in one place
│   ├── llm.py                   # Provider-agnostic model access
│   ├── schemas.py               # Structured outputs the agents exchange
│   ├── state.py                 # The typed LangGraph state
│   ├── graph.py                 # The workflow: nodes, edges and routing
│   ├── reporting.py             # Assembling the final management report
│   ├── data_access.py           # Loading, filtering and describing the data
│   ├── agents/
│   │   ├── base.py              # The tool-calling loop and structured write-up
│   │   ├── supervisor.py        # Which specialists does this question need?
│   │   ├── specialists.py       # Sales, customer, financial, forecasting, data
│   │   ├── strategy.py          # Synthesis across the specialists
│   │   └── verifier.py          # The citation audit and reasoning review
│   ├── tools/
│   │   ├── context.py           # Analysis context and the metric ledger
│   │   ├── data_tools.py
│   │   ├── sales_tools.py
│   │   ├── customer_tools.py
│   │   ├── finance_tools.py
│   │   └── forecasting_tools.py
│   ├── analytics/
│   │   ├── quality.py           # Data quality assessment
│   │   ├── sales.py
│   │   ├── customers.py
│   │   ├── finance.py
│   │   ├── forecasting.py
│   │   └── insights.py          # The deterministic insight and health engine
│   ├── ui/
│   │   ├── theme.py             # Palette, stylesheet and chart template
│   │   ├── components.py        # Cards, pills, badges
│   │   ├── charts.py            # Plotly figures
│   │   └── views/               # One module per page
│   └── utils/helpers.py
├── tests/
└── assets/screenshots/
```

---

## Business value

For a business owner, the system turns a dataset into a decision:

- **What is happening** — revenue, profit, margin and the direction of each, without a spreadsheet
- **Why it is happening** — the mix shift or discount depth behind a margin move, not just the move
- **What is working** — the categories, regions and customers worth putting more behind
- **What needs attention** — declining lines, margin pressure, customers who have gone quiet
- **What is coming** — a short-horizon forecast with an honest accuracy figure attached
- **What to do** — prioritised actions, each carrying the evidence that justifies it

For a technical reviewer, it demonstrates a progression: data analysis, into machine learning,
into LangChain tool use, into LangGraph orchestration, into multi-agent collaboration with a
verification step that actually verifies something.

---

## Limitations

- **The dataset is synthetic.** NovaMart Retail is fictional. The patterns in the data were
  designed to be discoverable, which is what makes the system demonstrable — but it means the
  analysis has not been tested against the messiness of a real business's records.
- **This is a portfolio project, not a deployed product.** There is no authentication, no
  multi-tenancy, no database behind it and no production hardening.
- **The forecast is short-horizon and statistical.** Trend, weekday and annual seasonality, fitted
  to a couple of years of history. It has no knowledge of a planned campaign, a supplier problem
  or anything else outside the transaction table.
- **Agent output varies between runs.** Language models are not deterministic. The verification
  step is what constrains that variation — figures are checked — but the wording, and occasionally
  which findings are surfaced, will differ between two runs of the same question.
- **Free API tiers rate-limit.** A full four-agent analysis makes well over a dozen model calls,
  four agents' worth of them at once, which comfortably exceeds the 20 requests a minute a free
  Gemini key allows. Model calls are therefore paced process-wide so the quota is never exceeded
  in the first place, and anything still refused is retried using the provider's own "retry in N
  seconds" hint rather than a guess. The analysis completes either way, but on a free tier it
  takes a few minutes rather than half a minute. Set `LLM_MAX_REQUESTS_PER_MINUTE=0` on a paid key
  to remove the pacing.

---

## Future improvements

- Connect to a live source — a database or an e-commerce API — instead of a generated CSV
- Persist analyses so findings can be compared week to week and a trend in the findings tracked
- Let the verification agent request a specific recalculation rather than re-running a whole analyst
- Add a causal layer that separates price effects from volume and mix effects on margin
- Give the forecast a promotional calendar as an input feature
- Support scheduled analyses that push an exception report when a metric breaches a threshold

---

## Development and collaboration

Developed by **Zagham Azeem** with AI-assisted development and collaboration using Claude.

The analytical design, the architecture, the business framing and every decision about what the
system should do are mine. Claude was used as a development collaborator throughout — for
implementation, review and iteration.

**Zagham Azeem** — [github.com/ZaghamAzeem](https://github.com/ZaghamAzeem)
