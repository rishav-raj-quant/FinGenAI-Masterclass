# FinGenAI Masterclass

A set of notebooks exploring how language models and quantitative finance tools can be used in financial-data workflows. The repository also includes a Python package with several portfolio-risk calculations.

## Notebooks

| File | Subject |
|---|---|
| `01_Financial_Data_Acquisition.ipynb` | Collecting and preparing financial data |
| `02_Financial_RAG_System.ipynb` | Retrieving information from financial documents |
| `03_Sentiment_Signal_Extraction.ipynb` | Extracting structured sentiment from text |
| `04_Autonomous_execution_Agent.ipynb` | A simulated agent workflow with risk checks |
| `05_Institutional_Risk_Management.ipynb` | Portfolio-risk methods and stress scenarios |

## Risk management package

The `risk_management/` directory contains separate implementations for:

- VaR and Expected Shortfall calculations.
- Kelly-style position sizing.
- Volatility targeting and drawdown circuit breakers.
- Liquidity-adjusted risk and stress scenarios.
- Hierarchical risk parity and covariance estimation.

The `engine.py` module brings these components together for a pre-trade risk check. The tests in `test_risk_management.py` use synthetic return series to exercise the calculations.

## Setup

Use Python 3.10 or later. Create a virtual environment and install the packages:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Run the risk-module tests:

```bash
python -m unittest test_risk_management.py
```

Open the notebooks in JupyterLab. Some data-acquisition and language-model examples may require API keys. Keep keys in a local `.env` file and do not commit credentials.

## Scope

This is an educational and research repository. The execution-agent notebook describes a simulated workflow; it is not a live brokerage integration. The risk calculations are implementations to study and test, not a substitute for an institution's validated risk framework, model governance or investment process.

No claim of production deployment or independently validated investment performance is made.
