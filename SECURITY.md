# Security policy

## Reporting a vulnerability

Please use GitHub's private vulnerability reporting or open a private security
advisory for this repository. Do not post credentials, exploit details, wallet
material, or personal data in a public issue.

## Secrets

Never commit `.env` files, wallet private keys, API credentials, OAuth secrets,
SMTP passwords, JWT secrets, local user databases, or admin identity files.
Use the tracked `.env.example` files as templates and keep real values only in
ignored local files or a secret manager.

Any credential that appears in Git history must be rotated at its provider;
deleting the file in a later commit is not sufficient.

## Trading safety

Training, backtesting, and paper trading are the recommended paths. Real-order
modules require explicit credentials and operator intent. Treat all external
responses as untrusted, apply independent risk limits, and never assume a
backtest establishes safe live behavior.
