import os, sys
root = os.path.dirname(os.path.abspath(__file__))
os.chdir(root); sys.path.insert(0, root)
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import iv_common as ivc

MODELS = {"ViT": "vit_anchored", "ViT-Mamba": "vitmamba_anchored", "Mamba": "mamba_anchored",
          "CNN2D": "cnn_anchored", "LSTM": "lstm_anchored",
          "MR-ViT": "vit_anchored_fc", "MR-ViT-Mamba": "vitmambaae_anchored_fc"}
TARGET = sys.argv[1] if len(sys.argv) > 1 else "call"   # python direction_metrics.py put -> put_result/
assert TARGET in ("call", "put"), TARGET
RESULT_DIR = f"{TARGET}_result"
# put 只訓練了部分模型: 沒有結果的模型略過
MODELS = {k: v for k, v in MODELS.items() if os.path.exists(f"{RESULT_DIR}/{v}/test_predictions.csv")}
data = ivc.load_data(target=TARGET)
X, M = data.X.numpy(), data.M.numpy() > 0


def frame(starts):
    th = np.array([i + ivc.SEQ_LEN for i in starts])
    tm = M[th]
    hi, h, w = np.nonzero(tm)
    last = np.full(tm.shape, np.nan)
    for k, t in enumerate(th):
        for lag in range(1, ivc.SEQ_LEN + 1):
            f = M[t - lag] & np.isnan(last[k]); last[k][f] = X[t - lag][f]
    return hi, last[hi, h, w]


def mcc(pred_up, true_up):
    tp = np.sum(pred_up & true_up); tn = np.sum(~pred_up & ~true_up)
    fp = np.sum(pred_up & ~true_up); fn = np.sum(~pred_up & true_up)
    den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return 0.0 if den == 0 else (tp * tn - fp * fn) / den


rows = []
for split, starts in [("val", data.val_starts), ("test", data.test_starts)]:
    hi, y_last = frame(starts)
    for name, d in MODELS.items():
        df = pd.read_csv(f"{RESULT_DIR}/{d}/{split}_predictions.csv")
        a = df.actual.to_numpy().astype(np.float32).astype(np.float64)
        p = df.predicted.to_numpy().astype(np.float32).astype(np.float64)
        ok = np.isfinite(y_last) & (a != y_last)
        da, dp, hrs = (a - y_last)[ok], (p - y_last)[ok], hi[ok]
        true_up, pred_up = da > 0, dp > 0
        hit = np.sign(dp) == np.sign(da)
        # 每小時的截面 rank IC (同一小時內, 預測變化排序 vs 實際變化排序), 再對小時取平均
        ics = []
        for hh in np.unique(hrs):
            m = hrs == hh
            if m.sum() >= 10 and np.std(dp[m]) > 0 and np.std(da[m]) > 0:
                ics.append(spearmanr(dp[m], da[m]).statistic)
        ics = np.array(ics)
        rows.append(dict(
            model=name, split=split,
            hit=hit.mean(),
            balanced=(hit[true_up].mean() + hit[~true_up].mean()) / 2,
            mcc=mcc(pred_up, true_up),
            weighted_acc=(np.abs(da) * hit).sum() / np.abs(da).sum(),
            pooled_corr=np.corrcoef(dp, da)[0, 1],
            hourly_ic=ics.mean(), hourly_ic_t=ics.mean() / (ics.std(ddof=1) / np.sqrt(len(ics))),
            ic_pos_share=(ics > 0).mean(),
            pred_up_share=pred_up.mean(),
        ))
t = pd.DataFrame(rows)
pd.set_option("display.width", 250)
for c in [c for c in t.columns if c not in ("model", "split")]:
    pv = t.pivot(index="model", columns="split", values=c).loc[list(MODELS), ["val", "test"]]
    print(f"\n== {c} ==")
    print(pv.to_string(float_format=lambda v: f"{v:.4f}"))
os.makedirs(f"{RESULT_DIR}/model_comparison", exist_ok=True)
t.to_csv(f"{RESULT_DIR}/model_comparison/direction_metrics.csv", index=False)
print(f"saved {RESULT_DIR}/model_comparison/direction_metrics.csv")
