"""比較 MODEL_DIRS 裡列出的每個模型的表現:
1) 整體 (train/val/test) 跟逐一 test sample 的 MSE/RMSE/MAE/R2, 存成 CSV。
   REFERENCE_DIRS 的模型只進整體表格, 不畫圖。
2) 每個 test sample 一張 3D 比較圖 (每個模型各自的誤差曲面, 用同一組 color/z scale 方便跨模型
   比較), 存到
   call_result/model_comparison/testing_figure/iv_curve_compare_sample_XXX.png。圖的 x 範圍固定是 X_PLOT_RANGE,
   只影響畫圖, 所有指標都還是算全部有報價的格子。
3) 一張 violin plot, 比較各模型「每個 test sample」的 MSE/RMSE/MAE/R2 分布
   (108 個 sample 各一個值), 存到 call_result/model_error_distribution.png。
4) test 誤差拆成「上一小時有報價」與「新出現報價」的格子, 以及相對 BOOTSTRAP_BASELINE 的 block bootstrap
   信賴區間, 存到 call_result/model_comparison_breakdown.csv。

各模型的 test_predictions.csv 是用同一份 data.test_starts / 同一個 mask 跑出來的,
tau/x/actual 逐列完全相同, 只有 predicted 不同 -- 所以可以直接用同一套 sample 切分邏輯
(tau 下降代表新樣本開始, 詳見 plot_predictions.py 的說明) 對齊三個模型。
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.interpolate import griddata
from scipy.stats import spearmanr
from matplotlib.ticker import MaxNLocator

import iv_common as ivc

sys.stdout.reconfigure(encoding="utf-8")

RESULT_DIR = 'call_result'
COMPARISON_DIR = os.path.join(RESULT_DIR, 'model_comparison')  # 模型比較的圖都放這裡 (超參數比較圖見 plot_hpo_comparison.py)
TESTING_FIGURE_DIR = os.path.join(COMPARISON_DIR, 'testing_figure')
os.makedirs(TESTING_FIGURE_DIR, exist_ok=True)

MODEL_DIRS = {
    'ViT-Anchored': os.path.join(RESULT_DIR, 'vit_anchored'),
    'Mamba-Anchored': os.path.join(RESULT_DIR, 'mamba_anchored'),
    'CNN2D-Anchored': os.path.join(RESULT_DIR, 'cnn_anchored'),
    'LSTM-Anchored': os.path.join(RESULT_DIR, 'lstm_anchored'),
    'ViT-Mamba-Anchored': os.path.join(RESULT_DIR, 'vitmamba_anchored'),
    'ViT': os.path.join(RESULT_DIR, 'vit'),
    'Mamba': os.path.join(RESULT_DIR, 'mamba'),
    'ViT-Mamba': os.path.join(RESULT_DIR, 'vitmamba'),
    # +FC: 輸入多加 dataset/Output/*_t+1*.csv 的模擬曲面 (iv_common.load_data(forecast_inputs=True))
    'ViT-Mamba-Anchored+FC': os.path.join(RESULT_DIR, 'vitmamba_anchored_fc'),
    'Mamba-Anchored+FC': os.path.join(RESULT_DIR, 'mamba_anchored_fc'),
    'ViT+FC': os.path.join(RESULT_DIR, 'vit_fc'),
    'CNN2D+FC': os.path.join(RESULT_DIR, 'cnn_fc'),
    'LSTM+FC': os.path.join(RESULT_DIR, 'lstm_fc'),
    # 模擬曲面另走去噪 autoencoder, code 對齊 ViT 特徵後再進 Mamba (iv_common.SurfaceViTMambaAE)
    'ViT-Mamba-AE-Anchored': os.path.join(RESULT_DIR, 'vitmambaae_anchored_fc'),
    'ViT-Mamba-AE': os.path.join(RESULT_DIR, 'vitmambaae_fc'),
}
MODEL_COLORS = {
    'ViT-Anchored': 'tab:blue', 'Mamba-Anchored': 'tab:green', 'CNN2D-Anchored': 'tab:red', 'LSTM-Anchored': 'tab:brown',
    'ViT-Mamba-Anchored': 'tab:cyan', 'ViT-Mamba': 'tab:pink',
    'ViT': 'tab:orange', 'Mamba': 'tab:purple',
    'ViT-Mamba-Anchored+FC': 'navy', 'Mamba-Anchored+FC': 'tab:olive', 'ViT+FC': 'gold', 'CNN2D+FC': 'tab:gray', 'LSTM+FC': 'peru',
    'ViT-Mamba-AE-Anchored': 'darkmagenta', 'ViT-Mamba-AE': 'crimson',
}
REFERENCE_DIRS = {}  # 例: {'PALS': os.path.join(RESULT_DIR, 'pals')}
# 3D 比較圖 (testing_figure/iv_curve_compare_sample_*.png) 只畫這幾個模型, 依序排列:
#   圖上顯示名稱 -> test_dfs 裡的名稱 (MODEL_DIRS 的鍵, 或 PLOT_EXTRA_DIRS 的鍵)
# PLOT_EXTRA_DIRS 是只進圖、不在 MODEL_DIRS 裡的模型
PLOT_MODELS = {
    'MR-ViT-Mamba': 'ViT-Mamba-AE-Anchored',  # call_result/vitmambaae_anchored_fc
    'MR-ViT': 'MR-ViT',                       # call_result/vit_anchored_fc
    'ViT-Mamba': 'ViT-Mamba-Anchored',        # call_result/vitmamba_anchored
    'ViT': 'ViT-Anchored',                    # call_result/vit_anchored
}
PLOT_EXTRA_DIRS = {'MR-ViT': os.path.join(RESULT_DIR, 'vit_anchored_fc')}
BOOTSTRAP_BASELINE = 'ViT-Anchored'  # bootstrap 信賴區間是「各模型 - 這個模型」的差
X_PLOT_RANGE = (-0.4, 0.4)
VIEW_ELEV, VIEW_AZIM = 15, 45  # 3D 視角; azim=0 是 x 軸正對讀者, 再往左轉 45 度
BOOTSTRAP_BLOCK_HOURS = 12
BOOTSTRAP_RESAMPLES = 5000


def compute_metrics(df):
    resid = df['predicted'] - df['actual']
    mse = float((resid ** 2).mean())
    ss_res = float((resid ** 2).sum())
    ss_tot = float(((df['actual'] - df['actual'].mean()) ** 2).sum())
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
    return dict(
        n_points=len(df), mse=mse, rmse=np.sqrt(mse),
        mae=float(resid.abs().mean()), max_abs_error=float(resid.abs().max()), r2=r2,
    )


# ---------- 1) 整體 train/val/test 表現比較 ----------
overall_rows = []
for split in ['train', 'val', 'test']:
    for model_name, result_dir in {**MODEL_DIRS, **REFERENCE_DIRS}.items():
        df = pd.read_csv(os.path.join(result_dir, f'{split}_predictions.csv'))
        overall_rows.append({'split': split, 'model': model_name, **compute_metrics(df)})

overall_df = pd.DataFrame(overall_rows)
overall_df.to_csv(os.path.join(RESULT_DIR, 'model_comparison.csv'), index=False)
print('=== Overall train/val/test comparison ===')
print(overall_df.to_string(index=False))

# ---------- 2) 每個 test sample 的表現比較 ----------
test_dfs = {}
for model_name, result_dir in {**MODEL_DIRS, **PLOT_EXTRA_DIRS}.items():
    df = pd.read_csv(os.path.join(result_dir, 'test_predictions.csv'))
    df['sample'] = (df['tau'].diff() < 0).cumsum()
    test_dfs[model_name] = df

base = test_dfs[next(iter(MODEL_DIRS))]  # 任何一個都可以, tau/x/actual 逐列完全相同
sample_ids = sorted(base['sample'].unique())
for model_name, df in test_dfs.items():  # 各模型的 test 列必須逐列對齊才能直接比較
    assert np.allclose(df[['tau', 'x', 'actual']].to_numpy(), base[['tau', 'x', 'actual']].to_numpy()), model_name

# 每一列在 12 小時窗口內的最後一筆報價 (算 rank IC 用的「變化」= 值 - 最後報價)。
# 列順序跟 save_predictions_csv 一樣: 依 test 小時, 每小時內是 mask 為 1 的 (tau, x) 格子。
_data = ivc.load_data()
_X, _M = _data.X.numpy(), _data.M.numpy() > 0
_th = np.array([i + ivc.SEQ_LEN for i in _data.test_starts])
_hi, _h, _w = np.nonzero(_M[_th])
_last = np.full(_M[_th].shape, np.nan)
for _k, _t in enumerate(_th):
    for _lag in range(1, ivc.SEQ_LEN + 1):
        _f = _M[_t - _lag] & np.isnan(_last[_k])
        _last[_k][_f] = _X[_t - _lag][_f]
LAST_QUOTE = _last[_hi, _h, _w]
assert len(LAST_QUOTE) == len(base) and np.array_equal(_hi, base['sample'].to_numpy()), "列順序跟 test 小時對不起來"


def sample_scores(df, sample_id):
    """單一 sample (一小時) 的 MAPE (%)、RMSE、rank IC。
    rank IC = 該小時內所有有變動格子的「預測變化」與「實際變化」的 Spearman 相關。
    CSV 是 float32 字串, 先轉回 float32 再比, 避免 ~1e-9 的假變化。"""
    m = (df['sample'] == sample_id).to_numpy()
    y = df['actual'].to_numpy()[m].astype(np.float32).astype(np.float64)
    p = df['predicted'].to_numpy()[m].astype(np.float32).astype(np.float64)
    last = LAST_QUOTE[m]
    ok = np.isfinite(last) & (y != last)
    dp, da = p[ok] - last[ok], y[ok] - last[ok]
    ic = spearmanr(dp, da).statistic if ok.sum() >= 3 and dp.std() > 0 and da.std() > 0 else np.nan
    return dict(mape=float(np.mean(np.abs(p - y) / np.abs(y)) * 100),
                rmse=float(np.sqrt(np.mean((p - y) ** 2))), ic=float(ic))

per_sample_rows = []
for sample_id in sample_ids:
    grp0 = base[base['sample'] == sample_id]
    row = {
        'sample': sample_id, 'n_points': len(grp0),
        'tau_min': grp0['tau'].min(), 'tau_max': grp0['tau'].max(),
        'x_min': grp0['x'].min(), 'x_max': grp0['x'].max(),
    }
    for model_name, df in test_dfs.items():
        prefix = model_name.lower().replace('-', '_')
        m = compute_metrics(df[df['sample'] == sample_id])
        row[f'{prefix}_mse'] = m['mse']
        row[f'{prefix}_rmse'] = m['rmse']
        row[f'{prefix}_mae'] = m['mae']
        row[f'{prefix}_r2'] = m['r2']
    per_sample_rows.append(row)

per_sample_df = pd.DataFrame(per_sample_rows)
per_sample_df.to_csv(os.path.join(RESULT_DIR, 'performance_metrics_comparison.csv'), index=False)
print(f"\nPer-sample comparison saved to call_result/performance_metrics_comparison.csv ({len(sample_ids)} samples)")

# ---------- 3) 每個 test sample 一張 3D 比較圖 ----------
# 誤差曲面 (predicted - actual) 的 color/z scale 三個模型共用同一個 sample 內的 scale
# (才能公平比較同一個 sample 上哪個模型誤差比較大), 但每個 sample 各自訂自己的 scale
# (不是全部 108 個 sample 共用) -- 全域共用會被少數離群 sample/model 的極端誤差撐大,
# 導致大多數 sample 的誤差曲面看起來都被壓成一片平的, 反而看不出差異。
for stale in os.listdir(TESTING_FIGURE_DIR):
    if stale.startswith('iv_curve_compare_sample_') and stale.endswith('.png'):
        os.remove(os.path.join(TESTING_FIGURE_DIR, stale))

for sample_id in sample_ids:
    grp0 = base[base['sample'] == sample_id]
    tau_values = np.sort(grp0['tau'].unique())
    # griddata 仍用全部的點內插, 只是評估網格限制在 X_PLOT_RANGE, 邊界不會因裁切而失真
    x_values = np.sort(grp0['x'].unique())
    x_values = x_values[(x_values >= X_PLOT_RANGE[0] - 1e-9) & (x_values <= X_PLOT_RANGE[1] + 1e-9)]
    tau_grid, x_grid = np.meshgrid(tau_values, x_values)

    actual_grid = griddata((grp0['tau'], grp0['x']), grp0['actual'], (tau_grid, x_grid), method='cubic')

    error_grids = {}
    for model_name, key in PLOT_MODELS.items():
        grp = test_dfs[key][test_dfs[key]['sample'] == sample_id]
        pg = griddata((grp['tau'], grp['x']), grp['predicted'], (tau_grid, x_grid), method='cubic')
        error_grids[model_name] = pg - actual_grid

    # Shared error color/z scale for this sample's 3 error panels: the *median* of each
    # model's 98th-percentile |error|. Using the plain max (or the worst model) lets one
    # model that is an order of magnitude worse flatten every other panel to near-white;
    # the median keeps the better models' error structure visible while the worst model
    # simply saturates (colorbar drawn with extend='both', surfaces clipped to range).
    per_model_p98 = [
        float(np.percentile(np.abs(g[np.isfinite(g)]), 98))
        for g in error_grids.values() if np.isfinite(g).any()
    ]
    sample_error_vmax = max(float(np.median(per_model_p98)) if per_model_p98 else 0.0, 1e-6)

    # 每個子圖標 MAPE / RMSE / rank IC (用這個 sample 的原始格點算, 不是內插後的網格)
    scores = {name: sample_scores(test_dfs[key], sample_id) for name, key in PLOT_MODELS.items()}

    # All 3D: one error surface per model, all sharing this sample's error color/z scale so
    # the panels are directly comparable side by side.
    n_cols = int(np.ceil(len(PLOT_MODELS) / 2))
    fig = plt.figure(figsize=(10 * n_cols, 16))
    FS_TITLE, FS_LABEL, FS_TICK, FS_LEG = 24, 20, 16, 18

    # ---- one error-surface panel per model, all sharing the same scale
    for pos, model_name in enumerate(PLOT_MODELS, start=1):
        ax = fig.add_subplot(2, n_cols, pos, projection='3d')
        err_surf = ax.plot_surface(
            tau_grid, x_grid, np.clip(error_grids[model_name], -sample_error_vmax, sample_error_vmax),
            cmap='coolwarm', vmin=-sample_error_vmax, vmax=sample_error_vmax, edgecolor='none',
        )
        ax.set_zlim(-sample_error_vmax * 1.1, sample_error_vmax * 1.1)
        ax.set_ylim(*X_PLOT_RANGE)
        ax.view_init(elev=VIEW_ELEV, azim=VIEW_AZIM)
        ax.xaxis.set_major_locator(MaxNLocator(3))  # tau 軸在深處, 刻度太多會疊在一起
        ax.set_xlabel('tau', fontsize=FS_LABEL, labelpad=12)
        ax.set_ylabel('x', fontsize=FS_LABEL, labelpad=12)
        ax.tick_params(axis='both', labelsize=FS_TICK - 2)  # 不設 z label: 會跟 colorbar 的標籤疊在一起, colorbar 已經寫了
        sc = scores[model_name]
        ax.set_title(f'{model_name}\nMAPE {sc["mape"]:.2f}%   RMSE {sc["rmse"]:.5f}   rank IC {sc["ic"]:+.3f}',
                     fontsize=FS_TITLE - 4, linespacing=1.5)

    fig.suptitle(f'Sample {sample_id}', fontsize=FS_TITLE + 4)
    # tight_layout 對 3D 軸會把左側的 z 刻度裁掉, 改成手動留邊
    fig.subplots_adjust(left=0.03, right=0.97, top=0.9, bottom=0.13, wspace=0.08, hspace=0.12)
    # 所有面板共用同一個刻度, 所以只放一條水平 colorbar 在整張圖下方
    cax = fig.add_axes([0.3, 0.05, 0.4, 0.022])
    cb = fig.colorbar(err_surf, cax=cax, orientation='horizontal', extend='both')
    cb.set_label('Predicted - Actual', fontsize=FS_LABEL)
    cb.ax.tick_params(labelsize=FS_TICK)
    plot_filename = os.path.join(TESTING_FIGURE_DIR, f'iv_curve_compare_sample_{sample_id:03d}.png')
    plt.savefig(plot_filename, dpi=100)
    plt.close(fig)

print(f'{len(PLOT_MODELS)}-model comparison plots saved in {TESTING_FIGURE_DIR}')

# ---------- 4) Violin plot: per-sample error distribution across the models ----------
# Each violin is built from 108 values (one MSE/RMSE/MAE/R2 per test sample), not from raw
# pointwise residuals -- this shows how consistent each model is sample-to-sample, not just
# a single pooled number. MSE/RMSE/MAE use a log y-axis since BPNN's errors are ~1-2 orders
# of magnitude larger than the other two and would otherwise flatten them at the bottom.
metrics = ['mse', 'rmse', 'mae', 'r2']
metric_labels = {'mse': 'MSE (log scale)', 'rmse': 'RMSE (log scale)', 'mae': 'MAE (log scale)', 'r2': 'R2'}
model_order = list(MODEL_DIRS.keys())
palette = {m: MODEL_COLORS[m] for m in model_order}

long_rows = []
for model_name in model_order:
    prefix = model_name.lower().replace('-', '_')
    for metric in metrics:
        for value in per_sample_df[f'{prefix}_{metric}']:
            long_rows.append({'model': model_name, 'metric': metric, 'value': value})
long_df = pd.DataFrame(long_rows)

fig, axes = plt.subplots(2, 2, figsize=(4 * len(model_order) + 2, 12))
for ax, metric in zip(axes.flat, metrics):
    sub = long_df[long_df['metric'] == metric]
    sns.violinplot(data=sub, x='model', y='value', hue='model', order=model_order,
                    palette=palette, legend=False, cut=0, ax=ax)
    sns.stripplot(data=sub, x='model', y='value', order=model_order,
                   color='black', size=3, alpha=0.4, ax=ax)
    if metric != 'r2':
        ax.set_yscale('log')
    ax.set_title(f'Per-sample {metric_labels[metric]} distribution (test set, n=108 samples)', fontsize=18)
    ax.set_xlabel('', fontsize=14)
    ax.set_ylabel(metric.upper(), fontsize=16)
    ax.tick_params(axis='both', labelsize=14)

fig.suptitle(f'{" vs ".join(model_order)} - per-sample error distribution (test set)', fontsize=24)
fig.tight_layout(rect=[0, 0.03, 1, 0.95])
dist_plot_path = os.path.join(RESULT_DIR, 'model_error_distribution.png')
fig.savefig(dist_plot_path, dpi=150)
plt.close(fig)
print(f'Per-sample error distribution violin plot saved to {dist_plot_path}')

# ---------- 5) 誤差拆解 + 相對 BOOTSTRAP_BASELINE 的 block bootstrap ----------
# 列的順序跟 save_predictions_csv 一樣是逐 (t,h,w) 掃過 mask, 所以可以直接對齊回時間與 mask。
data = ivc.load_data()
M = data.M.numpy() > 0
target_hours = [i + ivc.SEQ_LEN for i in data.test_starts]
target_mask = M[target_hours]
is_new = (target_mask & ~M[[t - 1 for t in target_hours]])[target_mask]
hour_id = np.repeat(np.arange(len(target_hours)), target_mask.sum((1, 2)))

errors = {}
for model_name, result_dir in {**MODEL_DIRS, **REFERENCE_DIRS}.items():
    df = pd.read_csv(os.path.join(result_dir, 'test_predictions.csv'))
    assert len(df) == len(is_new), f'{model_name}: 列數跟 test mask 對不起來'
    errors[model_name] = (df['predicted'] - df['actual']).to_numpy()


def hourly_sum(values):
    return np.bincount(hour_id, weights=values, minlength=len(target_hours))


# 同一組 block 用在所有模型上, 才是配對比較。區塊不跨越 test 頭尾 (不環繞)。
n_hours = len(target_hours)
rng = np.random.default_rng(0)
n_blocks = int(np.ceil(n_hours / BOOTSTRAP_BLOCK_HOURS))
block_starts = rng.integers(0, n_hours - BOOTSTRAP_BLOCK_HOURS + 1, size=(BOOTSTRAP_RESAMPLES, n_blocks))
boot_idx = (block_starts[:, :, None] + np.arange(BOOTSTRAP_BLOCK_HOURS)).reshape(BOOTSTRAP_RESAMPLES, -1)[:, :n_hours]
hourly_n = hourly_sum(np.ones(len(is_new)))
boot_n = hourly_n[boot_idx].sum(1)
base_se = hourly_sum(errors[BOOTSTRAP_BASELINE] ** 2)[boot_idx].sum(1)
base_ae = hourly_sum(np.abs(errors[BOOTSTRAP_BASELINE]))[boot_idx].sum(1)

rows = []
for model_name, err in errors.items():
    boot_rmse = np.sqrt(hourly_sum(err ** 2)[boot_idx].sum(1) / boot_n) - np.sqrt(base_se / boot_n)
    boot_mae = (hourly_sum(np.abs(err))[boot_idx].sum(1) - base_ae) / boot_n
    rows.append({
        'model': model_name,
        'rmse': np.sqrt((err ** 2).mean()), 'mae': np.abs(err).mean(),
        'rmse_quoted_prev_hour': np.sqrt((err[~is_new] ** 2).mean()),
        'mae_quoted_prev_hour': np.abs(err[~is_new]).mean(),
        'rmse_newly_quoted': np.sqrt((err[is_new] ** 2).mean()),
        'mae_newly_quoted': np.abs(err[is_new]).mean(),
        'rmse_minus_baseline_ci_low': np.percentile(boot_rmse, 2.5),
        'rmse_minus_baseline_ci_high': np.percentile(boot_rmse, 97.5),
        'mae_minus_baseline_ci_low': np.percentile(boot_mae, 2.5),
        'mae_minus_baseline_ci_high': np.percentile(boot_mae, 97.5),
    })
breakdown = pd.DataFrame(rows)
breakdown.to_csv(os.path.join(RESULT_DIR, 'model_comparison_breakdown.csv'), index=False)
print(f'\n=== Test breakdown (CI = model minus {BOOTSTRAP_BASELINE}; newly quoted cells: {int(is_new.sum())}/{len(is_new)}) ===')
print(breakdown.to_string(index=False, float_format=lambda v: f'{v:.5f}'))
