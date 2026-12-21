# Contributing

Thanks for considering a contribution to TradeGuard.

## Before opening a pull request

1. Open an issue for substantial features so the scope and assumptions can be discussed.
2. Keep changes focused and document any trading, timestamp, or broker-specific assumptions.
3. Add tests for new behavior and regression cases.
4. Run `python -m pytest` locally.
5. Do not include broker credentials, account identifiers, API keys, private datasets, or personal trading history.

## Development setup

```bash
python -m pip install -e ".[all]"
python -m pytest
```

## Pull request checklist

- [ ] The change has a clear problem statement.
- [ ] Tests cover normal and invalid inputs.
- [ ] Public functions have docstrings and type hints.
- [ ] Any assumptions and limitations are documented.
- [ ] No secrets or private market data are included.
