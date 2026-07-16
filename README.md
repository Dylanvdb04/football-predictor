# Football Match Predictor

A command-line tool that predicts Premier League and Eredivisie football match outcomes using a Poisson regression model fitted on historical data. The tool compares model probabilities against bookmaker odds to identify value bets, and generates both a Rich CLI output and a dark-themed HTML report.

---

## Features

- Poisson regression model fitted via maximum likelihood estimation (scipy L-BFGS-B)
- Predicts win/draw/loss probabilities and expected goals (λ) for every match
- Converts bookmaker odds to fair implied probabilities by removing the overround
- Flags value bets where the model's probability exceeds the market's implied probability
- Backtests predictions against actual results when historical data is available
- Rich CLI tables for terminal output
- Self-contained HTML report with embedded charts (attack/defense ratings, EV distribution)
- Supports any train/test season split via CLI arguments
- Handles newly promoted teams gracefully via average parameter fallback

---

## Project Structure

football-predictor/

├── data/

│   ├── premier_league/        # CSV files from football-data.co.uk (E0)

│   └── eredivisie/            # CSV files from football-data.co.uk (N1)

├── models/

│   ├── loader.py              # Load and clean CSV data

│   ├── poisson_model.py       # Fit attack/defense parameters, predict matches

│   └── predictor.py           # Attach model predictions to DataFrame

├── analytics/

│   ├── odds.py                # Convert bookmaker odds to implied probabilities

│   └── value.py               # Compute EV, flag value bets, backtest

├── views/

│   ├── display.py             # Rich CLI tables

│   └── html_report.py         # Matplotlib charts + Jinja2 HTML report

├── templates/

│   └── report.html            # Jinja2 HTML template

├── cli.py                     # Click CLI entry point

└── requirements.txt

---

## Installation

**1. Clone the repository**
```bash
git clone https://github.com/Dylanvdb04/football-predictor.git
cd football-predictor
```

**2. Create and activate a virtual environment**
```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

**4. Download data**

Download CSV files from [football-data.co.uk](https://www.football-data.co.uk/englandm.php) and place them in the correct folders:

- Premier League (`E0`): `data/premier_league/` — name files e.g. `2024-25.csv`
- Eredivisie (`N1`): `data/eredivisie/` — name files e.g. `2024-25.csv`

At least 3 seasons of training data is recommended.

---

## Usage

**Predict — display results in the terminal**
```bash
python cli.py predict --league "Premier League" --test-season "2025-26"
python cli.py predict --league "Eredivisie" --test-season "2025-26"
```

**Report — generate an HTML report**
```bash
python cli.py report --league "Premier League" --test-season "2025-26"
python cli.py report --league "Eredivisie" --test-season "2025-26"
```

**Help**
```bash
python cli.py --help
python cli.py predict --help
python cli.py report --help
```

The `--test-season` argument controls the train/test split. All seasons except the test season are used for training. If the test season has no results yet (future fixtures), backtesting is automatically skipped.

---

## How It Works

**Poisson Model**

Goals in football are modelled as Poisson-distributed random variables. Each team is assigned an attack strength and defense weakness parameter. Expected goals for a match are computed as:

λ_home = exp(home_advantage + attack_home - defense_away)
λ_away = exp(attack_away - defense_home)

Parameters are fitted by maximising the log-likelihood of observed scorelines across all training matches using scipy's L-BFGS-B optimizer.

A score matrix is built from the Poisson distributions of both teams, and win/draw/loss probabilities are derived by summing the relevant cells.

**Value Betting**

Bookmaker odds imply a probability for each outcome, but include a margin (overround) that inflates the probabilities above 100%. We remove this margin by normalising:

P_fair = (1 / odds) / sum(1 / odds for all outcomes)

Expected value is then computed as:

EV = (model_probability × decimal_odds) - 1

A positive EV indicates the model believes the outcome is underpriced by the market.

---

## Backtesting Results (Premier League 2025-26)

| Metric | Value |
|---|---|
| Overall Accuracy | 178/380 (46.8%) |
| Value Bet Win Rate | 72/276 (26.1%) |
| Simulated Profit | -€61.77 on €276 staked |

Note: The basic Poisson model is a strong baseline but does not account for team form, injuries, or lineup changes. Profitability can be improved with Dixon-Coles correction and recency weighting.

---

## Tech Stack

| Library | Purpose |
|---|---|
| pandas | Data loading and manipulation |
| numpy | Numerical operations |
| scipy | Maximum likelihood optimisation |
| matplotlib | Chart generation |
| rich | Terminal tables and formatting |
| click | CLI framework |
| jinja2 | HTML report templating |
| requests | (available for future data fetching) |

---

## Author

Dylan van den Bergen — Quantitative Finance & Actuarial Science, Tilburg University
