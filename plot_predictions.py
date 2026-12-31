import pandas as pd
import matplotlib.pyplot as plt
import argparse
import numpy as np
from scipy.interpolate import griddata
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import os

X_PLOT_RANGE = (-0.4, 0.4)  # x 軸顯示範圍; 只影響曲面圖, performance_metrics.csv 仍算全部格子
VIEW_ELEV, VIEW_AZIM = 15, 45  # 3D 視角; azim=0 是 x 軸正對讀者, 再往左轉 45 度

# Parse command-line arguments
parser = argparse.ArgumentParser(description='Plot predictions.')
parser.add_argument('--output_dir', type=str, required=True, help='Directory to save the plot')
args = parser.parse_args()

# Load the CSV files
train_data = pd.read_csv('call_result/train_predictions.csv')
val_data = pd.read_csv('call_result/val_predictions.csv')
test_data = pd.read_csv('call_result/test_predictions.csv')

# Plotting the train, validation, and test data in a 2x2 grid
# Set larger font sizes globally for these plots
plt.rcParams.update({
    'font.size': 14,
    'axes.titlesize': 20,
    'axes.labelsize': 16,
    'xtick.labelsize': 14,
    'ytick.labelsize': 14,
    'legend.fontsize': 14
})

plt.figure(figsize=(16, 12))

# Plotting the train data
plt.subplot(2, 2, 1)
plt.plot(train_data['actual'], label='Real', color='blue')
plt.plot(train_data['predicted'], label='Predicted', color='red')
plt.title('Train Data: Real vs Predicted', fontsize=20)
plt.xlabel('Index', fontsize=16)
plt.ylabel('Value', fontsize=16)
plt.legend(fontsize=14)

# Plotting the validation data
plt.subplot(2, 2, 2)
plt.plot(val_data['actual'], label='Real', color='blue')
plt.plot(val_data['predicted'], label='Predicted', color='red')
plt.title('Validation Data: Real vs Predicted', fontsize=20)
plt.xlabel('Index', fontsize=16)
plt.ylabel('Value', fontsize=16)
plt.legend(fontsize=14)

# Plotting the test data
plt.subplot(2, 2, 3)
plt.plot(test_data['actual'], label='Real', color='blue')
plt.plot(test_data['predicted'], label='Predicted', color='red')
plt.title('Test Data: Real vs Predicted', fontsize=20)
plt.xlabel('Index', fontsize=16)
plt.ylabel('Value', fontsize=16)
plt.legend(fontsize=14)

# Adjust layout and save plot
plt.tight_layout()
output_dir = os.path.join(args.output_dir, 'predictions.png')
plt.savefig(output_dir, dpi=150)

# Load the test predictions data
data = pd.read_csv('call_result/test_predictions.csv')
print("Data loaded successfully:", data.head())

# Create a directory for individual test figures
testing_figure_dir = os.path.join(args.output_dir, 'testing_figure')
os.makedirs(testing_figure_dir, exist_ok=True)
for stale in os.listdir(testing_figure_dir):
    if stale.startswith('iv_curve_sample_') and stale.endswith('.png'):  # compare_models.py 的圖也在這個資料夾
        os.remove(os.path.join(testing_figure_dir, stale))

# test_predictions.csv has no explicit sample/timestamp column: it is many IV-surface
# snapshots (one per predicted hour) stacked back to back, each row a (tau, x) grid cell.
# Within one snapshot tau only ever increases (it comes from an ascending tau grid with
# some cells masked out for missing quotes), so a drop in tau marks the start of the next
# snapshot. This reliably recovers the 108 test samples (verified against logs/run_log.txt).
data['sample'] = (data['tau'].diff() < 0).cumsum()

# Fixed error color/z scale shared by every sample's error panel, so error surfaces are
# visually comparable across samples. Based on raw per-point residuals (not the
# interpolated grid, which cubic interpolation can slightly overshoot near edges).
in_range = data['x'].between(X_PLOT_RANGE[0] - 1e-9, X_PLOT_RANGE[1] + 1e-9)
global_error_vmax = np.abs(data.loc[in_range, 'predicted'] - data.loc[in_range, 'actual']).max()
global_error_vmax = max(global_error_vmax, 1e-6)

# Calculate per-sample performance metrics and plot one IV surface per sample
performance_metrics = []

for sample_id, group in data.groupby('sample'):
    resid = group['predicted'] - group['actual']
    mse = float((resid ** 2).mean())
    ss_res = float((resid ** 2).sum())
    ss_tot = float(((group['actual'] - group['actual'].mean()) ** 2).sum())
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
    performance_metrics.append({
        'sample': sample_id,
        'n_points': len(group),
        'tau_min': group['tau'].min(),
        'tau_max': group['tau'].max(),
        'x_min': group['x'].min(),
        'x_max': group['x'].max(),
        'mse': mse,
        'rmse': np.sqrt(mse),
        'mae': float(resid.abs().mean()),
        'max_abs_error': float(resid.abs().max()),
        'r2': r2,
    })

    # Build the tau/x grid from this sample's own data only (not the whole file)
    tau_values = np.sort(group['tau'].unique())
    # griddata 仍用全部的點內插, 只是評估網格限制在 X_PLOT_RANGE, 邊界不會因裁切而失真
    x_values = np.sort(group['x'].unique())
    x_values = x_values[(x_values >= X_PLOT_RANGE[0] - 1e-9) & (x_values <= X_PLOT_RANGE[1] + 1e-9)]
    tau_grid, x_grid = np.meshgrid(tau_values, x_values)

    # Interpolate predicted and actual values on the grid
    predicted_grid = griddata((group['tau'], group['x']), group['predicted'], (tau_grid, x_grid), method='cubic')
    actual_grid = griddata((group['tau'], group['x']), group['actual'], (tau_grid, x_grid), method='cubic')
    error_grid = predicted_grid - actual_grid

    title_suffix = f'sample {sample_id}, tau {tau_values.min():.2f}-{tau_values.max():.2f}'
    fig = plt.figure(figsize=(18, 8))

    # ---- Left panel: actual as a solid surface, predicted overlaid as a wireframe.
    # Two alpha-blended surfaces on top of each other are hard to read; a solid
    # surface + wireframe makes it easy to see exactly where the wireframe pokes
    # above/below the surface.
    ax1 = fig.add_subplot(121, projection='3d')
    surf = ax1.plot_surface(tau_grid, x_grid, actual_grid, cmap='viridis', edgecolor='none', alpha=0.9)
    ax1.plot_wireframe(tau_grid, x_grid, predicted_grid, color='red', linewidth=0.8)
    cb1 = fig.colorbar(surf, ax=ax1, shrink=0.6, pad=0.1)
    cb1.set_label('Actual IV', fontsize=16)
    cb1.ax.tick_params(labelsize=14)
    ax1.set_xlabel('tau', fontsize=16)
    ax1.set_ylabel('x', fontsize=16)
    ax1.set_zlabel('IV', fontsize=16)
    ax1.set_ylim(*X_PLOT_RANGE)
    ax1.view_init(elev=VIEW_ELEV, azim=VIEW_AZIM)
    ax1.xaxis.set_major_locator(MaxNLocator(3))  # tau 軸在深處, 刻度太多會疊在一起
    ax1.set_yticks(np.arange(X_PLOT_RANGE[0], X_PLOT_RANGE[1] + 1e-9, 0.2))
    ax1.set_title(f'Actual (surface) vs Predicted (wireframe)\n{title_suffix}', fontsize=18)
    ax1.legend(handles=[
        Patch(color='tab:green', label='Actual'),
        Line2D([0], [0], color='red', label='Predicted'),
    ], fontsize=14)

    # ---- Right panel: the error surface itself (predicted - actual), diverging
    # colormap centered on zero, so the size/location of misses is read directly
    # off the z-axis and color instead of inferred from two overlapping surfaces.
    # vmin/vmax/zlim use global_error_vmax (fixed across all samples) so error
    # magnitude is comparable from one sample's figure to the next.
    ax2 = fig.add_subplot(122, projection='3d')
    err_surf = ax2.plot_surface(
        tau_grid, x_grid, error_grid, cmap='coolwarm',
        vmin=-global_error_vmax, vmax=global_error_vmax, edgecolor='none',
    )
    ax2.set_zlim(-global_error_vmax * 1.1, global_error_vmax * 1.1)
    cb2 = fig.colorbar(err_surf, ax=ax2, shrink=0.6, pad=0.1)
    cb2.set_label('Predicted - Actual', fontsize=16)
    cb2.ax.tick_params(labelsize=14)
    ax2.set_xlabel('tau', fontsize=16)
    ax2.set_ylabel('x', fontsize=16)
    ax2.set_zlabel('Error', fontsize=16)
    ax2.set_ylim(*X_PLOT_RANGE)
    ax2.view_init(elev=VIEW_ELEV, azim=VIEW_AZIM)
    ax2.xaxis.set_major_locator(MaxNLocator(3))  # tau 軸在深處, 刻度太多會疊在一起
    ax2.set_yticks(np.arange(X_PLOT_RANGE[0], X_PLOT_RANGE[1] + 1e-9, 0.2))
    ax2.set_title(f'Prediction Error Surface\n{title_suffix}', fontsize=18)

    # Save the plot
    plot_filename = os.path.join(testing_figure_dir, f'iv_curve_sample_{sample_id:03d}.png')
    plt.savefig(plot_filename, dpi=150)
    plt.close(fig)

# Save performance metrics to a CSV file
performance_df = pd.DataFrame(performance_metrics)
performance_df.to_csv(os.path.join(args.output_dir, 'performance_metrics.csv'), index=False)
print(f'Performance metrics saved to performance_metrics.csv ({data["sample"].nunique()} samples)')
print('Individual IV curve plots saved in testing_figure directory')
