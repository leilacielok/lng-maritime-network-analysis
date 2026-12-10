FIXED-ORIGIN FORECASTING (IID models)
Run from repository root. Replace scripts/models with this directory after backing up.
Pilot (no config, so CLI sampling settings apply):
python scripts/models/forecasting.py --node-type chokepoint --model baseline --run-name pilot --chains 2 --tune 100 --draws 100 --predictive-draws-per-chain 100
Final six fits (config overrides sampling CLI settings):
python scripts/models/forecasting.py --node-type all --model all --config scripts/models/forecast_config.json --run-name forecast_2024 --resume

Origin December 2023, 12 months. No full-data warm start. Original model priors and IID factors; rank two triangular. Training-only scaling. Forecast grid contains every training estimation node for every horizon. Persistence uses last eligible training row, including lagged predictors (which may be older than December); no observed 2024 predictors are used. Calendar encoding is copied from training. Terminal age assumes years (increment 1/12 per month); verify panel units, use --age-per-month 1 if months, or 0 if age is fixed. Capacity and exporter dummy held fixed. This is a conditional criticality forecast, not an activity or network forecast. Test eligibility follows original panel filters; unseen nodes excluded and coverage recorded. Point forecast is Monte Carlo posterior predictive mean (conditional response means averaged over new factors and parameter draws); intervals and continuous CRPS use simulated outcomes; binary CRPS is Brier. All scores on original response scale. No pooled cross-response score. Forecasts condition on plug-in covariates, ignoring their uncertainty. MAE uses same mean forecast as RMSE. The original full-data estimation and AR1 scripts remain unchanged. Resume checks input and code hashes; use a new run name after changes. Config retains previous sampling budgets, which can be reduced for pilots. Do not compare runs with different forecast settings under the same run name.

Panel-specific update: use latest valid historical lag (dated one month earlier)
when contemporaneous covariates are absent. Chokepoint distance and terminal
role use contemporaneous history. Never read January 2024 lag values for forecasts.
Terminal age defaults to calendar year minus start year, matching the panels.
Two point benchmarks use last eligible training response and node historical mean.
Use a new run name after updating code: resume checks code hashes.
