import sys
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, median_absolute_error,
    r2_score, explained_variance_score, max_error, mean_absolute_percentage_error,
)

sys.stdout.reconfigure(encoding="utf-8")  # Windows console 預設編碼不是 utf-8, R² 這種字元會炸掉

# Load the CSV files
train_data = pd.read_csv('call_result/train_predictions.csv')
val_data = pd.read_csv('call_result/val_predictions.csv')
test_data = pd.read_csv('call_result/test_predictions.csv')


def calculate_metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "MSE": mean_squared_error(actual, predicted),
        "RMSE": mean_squared_error(actual, predicted) ** 0.5,
        "MedAE": median_absolute_error(actual, predicted),  # 對離群值穩健, 不受少數極端報價影響
        "MaxError": max_error(actual, predicted),  # 單一格子最差的預測誤差
        "MAPE": mean_absolute_percentage_error(actual, predicted),  # 相對誤差, IV 接近 0 時容易失真, 僅供參考
        "Bias(ME)": float(np.mean(predicted - actual)),  # 系統性偏高/偏低, 正值代表整體偏高估
        "R2": r2_score(actual, predicted),
        "ExplainedVariance": explained_variance_score(actual, predicted),
        "PearsonR": pearsonr(actual, predicted)[0],  # 線性相關程度, 對整體平移/縮放不敏感, R2 的補充視角
    }


results = {
    "Train": calculate_metrics(train_data['actual'], train_data['predicted']),
    "Validation": calculate_metrics(val_data['actual'], val_data['predicted']),
    "Test": calculate_metrics(test_data['actual'], test_data['predicted']),
}

for name, m in results.items():
    print(f"{name} Performance:")
    for k, v in m.items():
        print(f"{k}: {v}")
    print()

# Save the performance metrics
summary = pd.DataFrame(results).T
summary.index.name = "dataset"
summary.to_csv("call_result/performance_summary.csv")
print("已存到 call_result/performance_summary.csv")
