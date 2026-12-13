# Contributing

Contributions are welcome through GitHub issues and pull requests.

## Development setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
pytest
```

## Scope

Changes should preserve the central methodological distinction between treatment propensity and untreated prognosis. New matching methods should document their estimand, replacement rule, overlap restriction, and distance or stratification rule.
