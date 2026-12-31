# IV Surface Learning

Hour-ahead forecasting of the Bitcoin option implied-volatility (IV) surface with deep learning. Given the past 12 hours of Deribit call and put IV surfaces plus market features, the models predict the full call (or put) IV surface for the next hour.

![MR-ViT-Mamba architecture](call_result/vitmambaae_anchored_fc/architecture/mr_vit_mamba_architecture.png)

## Approach

Hourly IV changes are small and hard to predict, so every main model predicts a correction on top of a strong baseline:

```
forecast = PALS base + learned residual
```

**PALS** (Persistence-Anchored Low-rank Surface forecaster) carries forward each cell's last quote and fills unquoted cells with a low-rank PCA completion. In the residual models this base has no learned temporal component.

| Model | Result folder | Description |
|---|---|---|
| ViT | `vit_anchored` | Vision Transformer residual |
| ViT-Mamba | `vitmamba_anchored` | Attention along moneyness, bidirectional Mamba along expiry |
| MR-ViT | `vit_anchored_fc` | ViT with simulated mean-reverting (MR) surfaces as extra input channels |
| MR-ViT-Mamba | `vitmambaae_anchored_fc` | MR surfaces pass through a denoising autoencoder, are aligned and fused with the ViT features (InfoNCE and cross-attention), then go through Mamba |

In file names, `anchored` means PALS + residual, and `fc` means the MR surfaces are used as inputs. Mamba, CNN and LSTM variants, and direct (non-residual) versions of several models, are also included. The Mamba block is a plain PyTorch implementation, so `mamba-ssm` is not needed.

## Data

| File | Contents |
|---|---|
| `dataset/Data/deribit_btcusdc_1h.csv` | Hourly BTC/USDC prices and volume (confidential, not included) |
| `dataset/Data/deribit_btc_options_mark_price_1h.csv` | Hourly BTC option prices and volume by contract (confidential, not included) |
| `dataset/Output/{call,put}_IV_surface.csv` | Observed IV surfaces |
| `dataset/Output/{call,put}_IV_surface_t+1.csv` | Next-hour surfaces simulated by the MR model |
| `dataset/Output/{call,put}_IV_surface_t+1_kappa_tau.csv` | The (κ, τ) variant of the MR simulation |

The raw market data in `dataset/Data/` is confidential and is not included in this repository. See [`dataset/Data/README.md`](dataset/Data/README.md) for the expected files.

- **Grid:** 20 expiries (τ = 0.01 to 0.20 years) × 19 log-moneyness levels (x = ln(K/S) from -0.45 to 0.45).
- **Period:** 729 hours, 2026-03-17 00:00 to 2026-04-16 08:00.
- **Missing quotes:** an IV of 0 means "not quoted". About 28% of call cells are quoted, and only quoted cells count in the loss and metrics.
- **Timestamps:** in the `t+1` files, the timestamp is the hour being forecast.
- **Market features:** BTC return, 24-hour realized volatility, BTC volume, call volume, put volume, and put share of option volume.

The split is chronological (target hours shown):

| Split | Samples | Target hours |
|---|---|---|
| Train | 498 | 03-17 12:00 to 04-07 05:00 |
| Validation | 108 | 04-07 07:00 to 04-11 18:00 |
| Test | 108 | 04-11 20:00 to 04-16 07:00 |

The code that builds the IV surfaces and runs the MR simulation is not in this repository; only its output files are.

## Results

Test set, quoted cells only. WAPE is total absolute error divided by total actual IV.

| Model | Call RMSE | Call MAE | Call WAPE | Put RMSE | Put MAE | Put WAPE |
|---|---|---|---|---|---|---|
| Persistence | 0.02122 | 0.00230 | 1.256% | – | – | – |
| MR simulation | 0.01603 | 0.00160 | 0.876% | 0.01985 | 0.00220 | 1.084% |
| MR simulation (κ, τ) | 0.01645 | 0.00379 | 2.068% | 0.01809 | 0.00368 | 1.812% |
| PALS | 0.01553 | **0.00152** | **0.830%** | – | – | – |
| ViT | 0.01552 | 0.00154 | 0.844% | 0.01757 | 0.00182 | 0.895% |
| ViT-Mamba | 0.01552 | 0.00156 | 0.850% | 0.01757 | 0.00198 | 0.975% |
| MR-ViT | 0.01552 | 0.00154 | 0.839% | 0.01757 | **0.00177** | **0.873%** |
| MR-ViT-Mamba | **0.01551** | 0.00164 | 0.895% | **0.01754** | 0.00182 | 0.897% |

– = not run for puts.

**Reading these numbers:** most of the gain over persistence comes from the PALS base. On calls, the neural residuals change RMSE by about 0.1% or less relative to PALS, and PALS has the lowest MAE. The largest errors are in newly quoted cells: for calls, RMSE is about 0.149 there, against 0.007 for cells quoted in the previous hour. MAPE is dominated by cells with IV near zero, so WAPE is the more reliable percentage metric.

Full tables are in `call_result/model_comparison/split_metrics.csv` and `put_result/model_comparison/split_metrics.csv`.

## Risk measure: delta hedging

[`dataset/rev1-risk-mitigate_tau01-02.ipynb`](dataset/rev1-risk-mitigate_tau01-02.ipynb) produces the numerical results for the risk measure used in the paper's discussion. It delta-hedges BTC calls for one hour at a time and compares the hedging error when the Black-Scholes delta uses the IV from:

- the MR-ViT-Mamba forecast for hour t+1,
- the mean-reverting (MR) simulation for hour t+1, or
- the observed IV at hour t (benchmark).

**Set-up:** test period, 108 hourly hedges, 3,545 grid-point calls with 0.05 ≤ x ≤ 0.25 and 0.10 ≤ τ ≤ 0.20. Option values are recovered from the observed IV surface with Black-Scholes (r = 0), not taken from Deribit option prices. dΠ_t is the hourly profit and loss of a portfolio holding one hedged short call at every grid point.

| IV used for the delta | Σ\|dΠ_t\| | vs. benchmark | RMS dΠ_t | Σ dΠ_t |
|---|---|---|---|---|
| MR-ViT-Mamba forecast | **47.93** | **-18.1%** | **0.65** | **3.90** |
| MR simulation | 59.39 | +1.5% | 0.83 | 4.58 |
| Observed IV at t (benchmark) | 58.53 | – | 0.82 | 4.56 |

Values are in USDC. Lower Σ|dΠ_t| and RMS mean less hedging error, and Σ dΠ_t is better closer to 0. The notebook compares these three deltas only and has no unhedged baseline.

**To run it:** the notebook expects a different folder layout from this repository. In `dataset/`, copy `best_result/MR-ViT-Mamba_call_forecast_t+1.csv` into `Output/ML-result/` and create an empty folder named `Claude generated/`, where the figure is saved. Then run the notebook from `dataset/`.

## Setup

```bash
git clone https://github.com/puyun321/iv_surface_learning.git
cd iv_surface_learning
pip install torch numpy pandas scipy scikit-learn matplotlib seaborn optuna python-pptx lxml
```

Developed with Python 3.14 and PyTorch 2.11 (CUDA 12.8) on Windows. A GPU is used when available. The `.sh` scripts need Bash (Git Bash works on Windows).

## Usage

Run everything from the repository root. Training, tuning and several analysis scripts need the confidential files in `dataset/Data/`. Training overwrites the existing checkpoints and results.

**Train one model** with its saved hyperparameters (5 seeds, best validation seed kept):

```bash
python model/pals.py                     # persistence and PALS
python model/vit_anchored.py             # ViT
python model/vit_mamba_anchored.py       # ViT-Mamba
python model/vit_anchored_fc.py          # MR-ViT
python model/vit_mamba_ae_anchored.py    # MR-ViT-Mamba
```

**Forecast puts instead of calls**, reusing the hyperparameters tuned on calls:

```bash
python model/patch_forecasters.py --arch vitmambaae --mode anchored --forecast-inputs --target put
bash run_put.sh                          # all four put models in parallel
```

**Tune hyperparameters** with Optuna (uses train and validation data only):

```bash
python hpo/hpo_patch.py --arch vitmambaae --mode anchored --forecast-inputs
```

The other `run_*.sh` scripts run tuning followed by training for groups of models.

**Evaluate and plot.** Add `put` to use the put results:

```bash
python sim_benchmark.py                  # score the MR simulations as forecasts
python plot_split_metrics.py             # metrics by split
python plot_mr_comparison.py             # models with and without MR inputs
python trend_accuracy.py                 # up/down accuracy
python plot_direction_skill.py           # directional skill
python plot_input_gradients.py           # input gradients
python factor_importance.py              # input importance
```

`make_graphical_abstract_pptx_v1.py`, `plot_call_put_merged.py` and `merge_gradient_call_put.py` write to a hard-coded folder on `F:\`. Change `OUT_DIR` at the top of the script before running them elsewhere.

## Repository layout

```
iv_common.py      Data loading, model definitions, training and evaluation
model/            Training scripts and tuned hyperparameters (best_hparams_*.json)
hpo/              Optuna tuning script and study databases
dataset/          IV surfaces and MR simulations, plus the risk-measure notebook
checkpoints/      Trained weights (put models in checkpoints/put/)
call_result/      Call predictions, metrics and figures
put_result/       Put predictions, metrics and figures
best_result/      MR-ViT-Mamba forecasts and matching observations
logs/             Training and tuning logs
archive/          Older models and code no longer in use
*.py, run_*.sh    Analysis, plotting and batch scripts
```
