"""st_transformer.py 和 hpo.py 共用的資料載入 / 模型 / 訓練與評估邏輯。
資料載入 (load_data) 跟超參數/seed 無關, 只需要跑一次, 之後可以重複拿來訓練不同設定的模型。
"""
import copy
import csv
import math
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

CSV_PATH = Path("dataset/Output/call_IV_surface.csv")
PUT_CSV = Path("dataset/Output/put_IV_surface.csv")
SPOT_CSV = Path("dataset/Data/deribit_btcusdc_1h.csv")
OPT_CSV = Path("dataset/Data/deribit_btc_options_mark_price_1h.csv")
ROLL_WINDOW = 24  # 已實現波動率用幾小時滾動窗口

SEQ_LEN = 12
VAL_FRAC = 0.15
TEST_FRAC = 0.15
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True  # 固定 cudnn 演算法選擇, 同一個 seed 在 GPU 上才能重現
    torch.backends.cudnn.benchmark = False


def load_data():
    """讀 call/put IV 曲面 + 現貨/選擇權市場資料, 全部對齊到同一條時間軸, 打包成 tensor。"""
    df = pd.read_csv(CSV_PATH).rename(columns={
        "year_to_expiry (tau)": "tau", "ln_K_over_S (x)": "x", "implied_volatility (y)": "iv",
    })
    df["tau"] = df["tau"].round(2)
    df["x"] = df["x"].round(4)
    df.loc[df["iv"] <= 1e-6, "iv"] = np.nan  # iv<=0 代表沒報價, 當成缺值而非真的 0
    df["datetime"] = pd.to_datetime(df["datetime"])

    tau_grid = np.sort(df["tau"].unique())
    x_grid = np.sort(df["x"].unique())

    pivot = df.pivot_table(index="datetime", columns=["tau", "x"], values="iv")
    pivot = pivot.reindex(columns=pd.MultiIndex.from_product([tau_grid, x_grid])).sort_index()

    T, H, W = len(pivot), len(tau_grid), len(x_grid)
    mask = (~pivot.isna()).to_numpy().reshape(T, H, W).astype("float32")
    value = pivot.fillna(0).to_numpy().reshape(T, H, W).astype("float32")

    train_end = T - int(T * VAL_FRAC) - int(T * TEST_FRAC)  # 照時間順序切 train/val/test, 不 shuffle 跨過切點
    val_end = T - int(T * TEST_FRAC)

    # ---------- put IV 曲面: 額外的輸入 channel (target 仍然是 call IV 曲面) ----------
    put_df = pd.read_csv(PUT_CSV).rename(columns={
        "year_to_expiry (tau)": "tau", "ln_K_over_S (x)": "x", "implied_volatility (y)": "iv",
    })
    put_df["tau"] = put_df["tau"].round(2)
    put_df["x"] = put_df["x"].round(4)
    put_df.loc[put_df["iv"] <= 1e-6, "iv"] = np.nan
    put_df["datetime"] = pd.to_datetime(put_df["datetime"])

    put_pivot = put_df.pivot_table(index="datetime", columns=["tau", "x"], values="iv")
    put_pivot = put_pivot.reindex(columns=pd.MultiIndex.from_product([tau_grid, x_grid])).reindex(pivot.index)
    assert put_pivot.notna().to_numpy().sum() > 0, "put IV 曲面對齊後全部是缺值, 檢查時間軸/網格是否對得起來"

    put_mask = (~put_pivot.isna()).to_numpy().reshape(T, H, W).astype("float32")
    put_value = put_pivot.fillna(0).to_numpy().reshape(T, H, W).astype("float32")

    # ---------- 額外輸入: 現貨報酬率/已實現波動率/成交量, 選擇權 call/put 成交量 ----------
    spot = pd.read_csv(SPOT_CSV)
    spot["datetime_utc"] = pd.to_datetime(spot["datetime_utc"])
    spot = spot.set_index("datetime_utc").sort_index()
    spot["ret"] = np.log(spot["close"]).diff()
    spot["rvol"] = spot["ret"].rolling(ROLL_WINDOW).std()
    spot["vol_z"] = np.log1p(spot["volume"])

    opt = pd.read_csv(OPT_CSV, usecols=["datetime_utc", "option_type", "volume"])
    opt["datetime_utc"] = pd.to_datetime(opt["datetime_utc"])
    opt_vol = opt.groupby(["datetime_utc", "option_type"])["volume"].sum().unstack(fill_value=0)
    opt_vol["call_vol"] = np.log1p(opt_vol.get("C", 0))
    opt_vol["put_vol"] = np.log1p(opt_vol.get("P", 0))
    opt_vol["pc_ratio"] = opt_vol.get("P", 0) / (opt_vol.get("C", 0) + opt_vol.get("P", 0) + 1e-8) - 0.5

    exo = pd.concat([spot[["ret", "rvol", "vol_z"]], opt_vol[["call_vol", "put_vol", "pc_ratio"]]], axis=1)
    exo = exo.reindex(pivot.index)  # 對齊到 IV surface 的時間軸
    assert exo.isna().sum().sum() == 0, "額外特徵有缺值, 表示時間軸沒對齊, 檢查資料涵蓋範圍"

    exo_n = exo.to_numpy().astype("float32")  # 不做 z-score, 保留原始尺度

    X = torch.tensor(value)  # (T, H, W)
    M = torch.tensor(mask)
    PX = torch.tensor(put_value)
    PM = torch.tensor(put_mask)
    EXO = torch.tensor(exo_n)  # (T, K)
    K = EXO.shape[1]

    train_starts = list(range(0, train_end - SEQ_LEN - 1))
    val_starts = list(range(train_end - SEQ_LEN, val_end - SEQ_LEN - 1))
    test_starts = list(range(val_end - SEQ_LEN, T - SEQ_LEN - 1))

    return SimpleNamespace(
        X=X, M=M, PX=PX, PM=PM, EXO=EXO, K=K, H=H, W=W, T=T,
        tau_grid=tau_grid, x_grid=x_grid, pivot=pivot, exo_columns=list(exo.columns),
        train_starts=train_starts, val_starts=val_starts, test_starts=test_starts,
    )


def make_batch(data, starts, seq_len=SEQ_LEN, device=DEVICE):
    """把每個起點 i 組成 (曲面輸入窗口, exo 輸入窗口, 目標曲面, 目標 mask), 疊成一個 batch。
    曲面 (call/put iv + mask) 跟 exo (市場狀態) 分開回傳, 不在這裡合併 broadcast --
    模型內部才用各自的 embedding/attention 處理, 這樣 exo 對每個輸入的 attention weight 才算得出來。"""
    X, M, PX, PM, EXO = data.X, data.M, data.PX, data.PM, data.EXO
    surf_b = torch.stack([
        torch.cat([
            X[i:i + seq_len].unsqueeze(-1),
            M[i:i + seq_len].unsqueeze(-1),
            PX[i:i + seq_len].unsqueeze(-1),
            PM[i:i + seq_len].unsqueeze(-1),
        ], dim=-1)
        for i in starts
    ])  # (B, T, H, W, 4)
    exo_b = torch.stack([EXO[i:i + seq_len] for i in starts])  # (B, T, K)
    yb = torch.stack([X[i + seq_len] for i in starts])
    mb = torch.stack([M[i + seq_len] for i in starts])
    return surf_b.to(device), exo_b.to(device), yb.to(device), mb.to(device)


class TemporalLSTM(nn.Module):
    """拿來換掉 STTransformer 的 temporal self-attn 的替代方案: 單層 LSTM 沿著 T 掃過去,
    輸出形狀跟 MultiheadAttention self-attn 一樣是 (B*N, T, D), 好直接接到同一個殘差/norm 架構上。"""

    def __init__(self, d_model):
        super().__init__()
        self.lstm = nn.LSTM(d_model, d_model, batch_first=True)

    def forward(self, x):  # x: (B*N, T, D)
        out, _ = self.lstm(x)
        return out


class TemporalMamba(nn.Module):
    """簡化版 selective state-space (Mamba/S6) block, 純 PyTorch 實作 -- 官方 mamba-ssm 套件依賴
    causal-conv1d/Triton 客製 CUDA kernel, 在 Windows 上很難裝, 這裡改用序列迴圈做 selective scan,
    T (=SEQ_LEN, 這裡是個位數~十幾) 很短所以迴圈開銷可以忽略。

    跟一般 (固定權重的) RNN 不同的地方 ("selective"): 每個時間步的離散化步長 Δ 、輸入矩陣 B、
    輸出矩陣 C 都是由當下輸入內容投影出來的 (input-dependent), 不是訓練完就固定的常數矩陣,
    讓模型可以依內容決定「這個時間點該記多少、忘多少」。A 用 -exp(A_log) 保證是負的, 離散化後
    狀態轉移係數 exp(Δ*A) 一定在 (0,1) 之間, 遞迴穩定不會發散。
    """

    def __init__(self, d_model, state_dim=16):
        super().__init__()
        self.d_model, self.state_dim = d_model, state_dim
        self.in_proj = nn.Linear(d_model, d_model)  # 取代原論文裡的 causal conv (T 太短沒必要用 conv)
        self.delta_proj = nn.Linear(d_model, d_model)
        self.B_proj = nn.Linear(d_model, state_dim)
        self.C_proj = nn.Linear(d_model, state_dim)
        self.A_log = nn.Parameter(torch.randn(d_model, state_dim) * 0.1)
        self.D = nn.Parameter(torch.ones(d_model))  # skip connection, 跟原論文一樣

    def forward(self, x):  # x: (B*N, T, D)
        Bn, T, D = x.shape
        u = F.silu(self.in_proj(x))
        delta = F.softplus(self.delta_proj(u))  # (Bn, T, D), 一定 > 0
        Bc = self.B_proj(u)  # (Bn, T, S)
        Cc = self.C_proj(u)  # (Bn, T, S)
        A = -torch.exp(self.A_log)  # (D, S), 一定 < 0 -> 遞迴穩定

        state = x.new_zeros(Bn, D, self.state_dim)
        ys = []
        for t in range(T):
            dA = torch.exp(delta[:, t].unsqueeze(-1) * A)  # (Bn, D, S) -- zero-order-hold 離散化
            dBu = delta[:, t].unsqueeze(-1) * Bc[:, t].unsqueeze(1) * u[:, t].unsqueeze(-1)  # (Bn, D, S)
            state = state * dA + dBu
            ys.append((state * Cc[:, t].unsqueeze(1)).sum(-1) + self.D * u[:, t])  # (Bn, D)
        return torch.stack(ys, dim=1)  # (Bn, T, D)


class SpatialCNNEmbed(nn.Module):
    """CNN-Transformer 變體用: 拿來換掉逐格獨立的 Linear in_proj。每個 (tau,x) 格子一開始
    只看得到自己這格的 4 個 channel (call/put iv + mask), 用小 kernel 的 2D conv 過幾層,
    讓每個格子的 token 在進 attention 之前就先吃到鄰居格子的局部資訊 (CNN 的局部先驗),
    之後再送進跟 STTransformer 一樣的 temporal/exo/spatial attention 堆疊 --
    「CNN 當前端局部特徵抽取器, attention 當後端長程混合器」的組合, 所以叫 CNN-Transformer。"""

    def __init__(self, surf_dim, d_model, n_layers=2):
        super().__init__()
        layers = []
        c_in = surf_dim
        for _ in range(n_layers):
            layers += [nn.Conv2d(c_in, d_model, kernel_size=3, padding=1), nn.GELU()]
            c_in = d_model
        self.conv = nn.Sequential(*layers)

    def forward(self, surf):  # surf: (B, T, H, W, surf_dim)
        B, T, H, W, C = surf.shape
        x = surf.reshape(B * T, H, W, C).permute(0, 3, 1, 2)  # (B*T, C, H, W)
        x = self.conv(x)  # (B*T, d_model, H, W)
        return x.permute(0, 2, 3, 1).reshape(B, T, H * W, -1)  # (B, T, N, d_model)


# ---------- Model ----------
class STTransformer(nn.Module):
    """時空 attention 架構 + 獨立的 exo (市場狀態) attention 分支, 交替疊 N_LAYERS 層:

    0) 曲面先投影成 (tau,x) 格子 token (spatial_embed="linear" 用逐格獨立的 Linear,
       "cnn" 換成 SpatialCNNEmbed, 讓 token 一開始就有局部空間資訊 -- 這是 CNN-Transformer 變體)
    1) 曲面 token (call/put iv + mask, 每個 (tau,x) 格子一個 token) 對自己過去 T 小時的歷史做 temporal 混合
       (temporal_mode="attention" 用 self-attn, "lstm"/"mamba" 換成 TemporalLSTM/TemporalMamba,
       其餘三個步驟不變, 方便做「換掉時間軸的處理方式, 其他架構都一樣」的 ablation 比較)
    2) exo token: 6 個特徵各自的每個小時都是獨立一個 token (不是先加總成一個向量), 一起做 self-attn
       (T*K 個 token 互相看, 同時捕捉「時間」和「特徵之間」的關係)
    3) 曲面 token 當 query, 對全部 T*K 個 exo token 做 cross-attn --
       取代原本把 6 個 exo 特徵直接 broadcast 複製進每個格子輸入 channel 的做法。
       因為 exo 在這裡是 T*K 個獨立 token, cross-attn 的 attention weight 可以直接讀出
       「每個 (tau,x) 格子在某個時間點, 對某一小時的某一個 exo 特徵給了多少權重」。
    4) 曲面 token 對同一時刻的其他格子做 spatial self-attn

    dropout 是架構層級的正則化旋鈕 (attention 內部 dropout + 每個 sublayer 輸出 dropout)。
    """

    def __init__(self, H, W, T, surf_dim, exo_dim, d_model=64, n_heads=4, n_layers=3, dropout=0.0,
                 temporal_mode="attention", mamba_state_dim=16, spatial_embed="linear", cnn_embed_layers=2):
        super().__init__()
        N = H * W
        self.n_layers = n_layers
        self.T, self.K = T, exo_dim
        self.temporal_mode = temporal_mode
        self.spatial_embed = spatial_embed

        if spatial_embed == "linear":
            self.in_proj = nn.Linear(surf_dim, d_model)
        elif spatial_embed == "cnn":
            self.in_proj = SpatialCNNEmbed(surf_dim, d_model, n_layers=cnn_embed_layers)
        else:
            raise ValueError(f"unknown spatial_embed: {spatial_embed!r}")
        self.pos = nn.Parameter(torch.randn(N, d_model) * 0.02)
        self.time_pos = nn.Parameter(torch.randn(T, d_model) * 0.02)

        self.exo_proj = nn.Linear(1, d_model)  # 每個 exo 純量各自投影成一個 token
        self.exo_time_pos = nn.Parameter(torch.randn(T, d_model) * 0.02)
        self.exo_feat_pos = nn.Parameter(torch.randn(exo_dim, d_model) * 0.02)  # 標示是哪一個 exo 特徵

        mha = lambda: nn.MultiheadAttention(d_model, n_heads, batch_first=True, dropout=dropout)
        if temporal_mode == "attention":
            self.temporal_attn = nn.ModuleList([mha() for _ in range(n_layers)])
        elif temporal_mode == "lstm":
            self.temporal_attn = nn.ModuleList([TemporalLSTM(d_model) for _ in range(n_layers)])
        elif temporal_mode == "mamba":
            self.temporal_attn = nn.ModuleList([TemporalMamba(d_model, mamba_state_dim) for _ in range(n_layers)])
        else:
            raise ValueError(f"unknown temporal_mode: {temporal_mode!r}")
        self.exo_self_attn = nn.ModuleList([mha() for _ in range(n_layers)])
        self.exo_cross_attn = nn.ModuleList([mha() for _ in range(n_layers)])
        self.spatial_attn = nn.ModuleList([mha() for _ in range(n_layers)])

        self.temporal_norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_layers)])
        self.exo_self_norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_layers)])
        self.cross_norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_layers)])
        self.spatial_norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_layers)])

        self.sublayer_dropout = nn.Dropout(dropout)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 4), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model * 4, d_model))
        self.mlp_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)

    def forward(self, surf, exo, return_attn=False):
        """surf: (B, T, H, W, surf_dim)  exo: (B, T, K)
        return_attn=True 時額外回傳每一層各個 attention 的權重 (見 explain_attention 的用法示範)。"""
        B, T, H, W, C = surf.shape
        N = H * W
        K = self.K
        surf_tokens = surf if self.spatial_embed == "cnn" else surf.reshape(B, T, N, C)
        x = self.in_proj(surf_tokens) + self.pos[None, None] + self.time_pos[None, :, None]

        e = self.exo_proj(exo.unsqueeze(-1))  # (B, T, K, D) -- 每個 (hour, feature) 都是獨立 token
        e = e + self.exo_time_pos[None, :, None] + self.exo_feat_pos[None, None, :]
        e = e.reshape(B, T * K, -1)  # 攤平成一條長度 T*K 的 token 序列

        attn = {"temporal": [], "exo_self": [], "cross": [], "spatial": []} if return_attn else None

        for i in range(self.n_layers):
            # (1) 曲面 token 對自己的時間軸做 temporal 混合 (attention/LSTM/Mamba 三選一)
            xt = x.permute(0, 2, 1, 3).reshape(B * N, T, -1)
            xt_n = self.temporal_norms[i](xt)
            if self.temporal_mode == "attention":
                xt_out, xt_w = self.temporal_attn[i](
                    xt_n, xt_n, xt_n, need_weights=return_attn, average_attn_weights=False)
                if return_attn:
                    attn["temporal"].append(xt_w)  # (B*N, n_heads, T, T)
            else:
                xt_out = self.temporal_attn[i](xt_n)  # LSTM/Mamba 沒有 attention weight 可以記錄
            xt = xt + self.sublayer_dropout(xt_out)
            x = xt.reshape(B, N, T, -1).permute(0, 2, 1, 3)

            # (2) exo token (T*K 個) 互相看, 同時捕捉時間與特徵間的關係
            e_n = self.exo_self_norms[i](e)
            e_out, e_w = self.exo_self_attn[i](e_n, e_n, e_n, need_weights=return_attn, average_attn_weights=False)
            e = e + self.sublayer_dropout(e_out)
            if return_attn:
                attn["exo_self"].append(e_w)  # (B, n_heads, T*K, T*K)

            # (3) 曲面 token 當 query, 對全部 exo token 做 cross-attn (取代直接 broadcast concat)
            xq = x.reshape(B * T, N, -1)
            xq_n = self.cross_norms[i](xq)
            ek = e.unsqueeze(1).expand(B, T, T * K, -1).reshape(B * T, T * K, -1)
            xq_out, xq_w = self.exo_cross_attn[i](xq_n, ek, ek, need_weights=return_attn, average_attn_weights=False)
            xq = xq + self.sublayer_dropout(xq_out)
            x = xq.reshape(B, T, N, -1)
            if return_attn:
                attn["cross"].append(xq_w)  # (B*T, n_heads, N, T*K) -- 每個格子對每個 (hour,feature) 的權重

            # (4) 同一時刻不同格子互相看 (spatial attention)
            xs = x.reshape(B * T, N, -1)
            xs_n = self.spatial_norms[i](xs)
            xs_out, xs_w = self.spatial_attn[i](xs_n, xs_n, xs_n, need_weights=return_attn, average_attn_weights=False)
            xs = xs + self.sublayer_dropout(xs_out)
            x = xs.reshape(B, T, N, -1)
            if return_attn:
                attn["spatial"].append(xs_w)  # (B*T, n_heads, N, N)

        x = x + self.sublayer_dropout(self.mlp(self.mlp_norm(x)))
        last = x[:, -1]  # 最近一個時刻的 token, 已經融合過整個窗口的時空資訊
        pred = self.head(last).squeeze(-1).reshape(B, H, W)
        return (pred, attn) if return_attn else pred


class CNN2D(nn.Module):
    """把過去 T 小時的曲面攤平成 T*surf_dim 個 channel 的 2D 圖 (H=tau, W=x 當空間軸),
    用一般的 2D 卷積抽空間特徵 (時間軸用 channel 表示, 不是 3D conv/ConvLSTM)。
    exo 市場特徵展平後過一個小 MLP, 投影成幾個 channel 直接 broadcast 疊到每個 (tau,x) 格子上,
    讓卷積層也看得到當下的市場狀態。最後用 1x1 conv 把每個格子映射成一個預測值。"""

    def __init__(self, H, W, T, surf_dim, exo_dim, channels=32, exo_channels=8, n_layers=3, dropout=0.1):
        super().__init__()
        self.exo_proj = nn.Linear(T * exo_dim, exo_channels)
        conv_layers = []
        c_in = T * surf_dim + exo_channels
        for _ in range(n_layers):
            conv_layers += [nn.Conv2d(c_in, channels, kernel_size=3, padding=1), nn.ReLU(), nn.Dropout(dropout)]
            c_in = channels
        self.conv = nn.Sequential(*conv_layers)
        self.out_conv = nn.Conv2d(channels, 1, kernel_size=1)

    def forward(self, surf, exo):
        """surf: (B, T, H, W, surf_dim)  exo: (B, T, K)"""
        B, T, H, W, C = surf.shape
        x = surf.permute(0, 1, 4, 2, 3).reshape(B, T * C, H, W)  # 時間*特徵攤平成 channel

        e = self.exo_proj(exo.reshape(B, -1))  # (B, exo_channels)
        e_map = e[:, :, None, None].expand(-1, -1, H, W)
        x = torch.cat([x, e_map], dim=1)

        x = self.conv(x)
        pred = self.out_conv(x).squeeze(1)  # (B, H, W)
        return pred


def build_graph_adjacency(tau_grid, x_grid, k=8, sigma=1.0):
    """GNN 用: 把 (tau,x) 網格的每一格當一個節點, 邊的權重根據節點在「標準化過的 (tau,x) 座標」
    空間中的實際距離算 (高斯核), 不是像 CNN 那樣隱含假設規則網格的上下左右鄰接 -- 好處是就算
    grid 間距不均勻 (tau 每格 0.01, x 每格 0.05, 量級本來就不一樣, 這裡有做標準化), 或未來換成
    不規則的報價點, 這個圖結構還是講得通。每個節點只留最近的 k 個鄰居 (雙向對稱化), 加 self-loop,
    再做 Kipf & Welling 式的對稱正規化 D^-0.5 A D^-0.5, 回傳的矩陣是 forward 時直接拿來做
    graph conv 聚合用的固定 (不是學出來的) 鄰接矩陣。"""
    tau_grid = np.asarray(tau_grid, dtype=np.float64)
    x_grid = np.asarray(x_grid, dtype=np.float64)
    H, W = len(tau_grid), len(x_grid)
    tau_n = (tau_grid - tau_grid.mean()) / (tau_grid.std() + 1e-8)
    x_n = (x_grid - x_grid.mean()) / (x_grid.std() + 1e-8)
    coords = np.stack([np.repeat(tau_n, W), np.tile(x_n, H)], axis=1)  # (N,2), N 排序跟 h*W+w 一致

    diff = coords[:, None, :] - coords[None, :, :]
    dist2 = (diff ** 2).sum(-1)
    weight = np.exp(-dist2 / (2 * sigma ** 2))
    np.fill_diagonal(weight, 0.0)

    N = H * W
    idx_sorted = np.argsort(-weight, axis=1)
    mask = np.zeros_like(weight, dtype=bool)
    for i in range(N):
        mask[i, idx_sorted[i, :k]] = True
    mask = mask | mask.T  # 只要有一邊選對方當 k 近鄰就留著, 讓圖保持對稱
    A = weight * mask
    A = A + np.eye(N)  # self-loop, 權重 1

    deg = A.sum(1)
    d_inv_sqrt = 1.0 / np.sqrt(deg + 1e-8)
    A_norm = d_inv_sqrt[:, None] * A * d_inv_sqrt[None, :]
    return torch.tensor(A_norm, dtype=torch.float32)


class GNN(nn.Module):
    """把 (tau,x) 格子當圖上的節點, 用 build_graph_adjacency 算好的 (固定、非規則網格假設的)
    鄰接矩陣做 graph convolution 抽空間特徵 (Kipf & Welling 式: 先用 A_norm 聚合鄰居特徵,
    再過 Linear+ReLU), 跟 CNN2D 的角色一樣是「局部空間特徵抽取器」, 差別在鄰接關係是根據
    (tau,x) 的實際座標距離算出來的, 不是隱含假設規則網格。exo 特徵展平後過 MLP, broadcast
    加到每個節點的輸入特徵上, 處理方式跟 CNN2D 一樣。"""

    def __init__(self, H, W, T, surf_dim, exo_dim, tau_grid, x_grid,
                 hidden=64, exo_hidden=8, n_layers=3, dropout=0.1, knn_k=8, sigma=1.0):
        super().__init__()
        self.H, self.W = H, W
        A_norm = build_graph_adjacency(tau_grid, x_grid, k=knn_k, sigma=sigma)
        self.register_buffer("A_norm", A_norm)  # 固定的鄰接矩陣, 不是參數, 但要跟模型一起搬到 GPU

        self.exo_proj = nn.Linear(T * exo_dim, exo_hidden)
        in_dim = T * surf_dim + exo_hidden
        dims = [in_dim] + [hidden] * n_layers
        self.layers = nn.ModuleList([nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:])])
        self.dropout = nn.Dropout(dropout)
        self.out_proj = nn.Linear(hidden, 1)

    def forward(self, surf, exo):
        """surf: (B, T, H, W, surf_dim)  exo: (B, T, K)"""
        B, T, H, W, C = surf.shape
        N = H * W
        node_feat = surf.permute(0, 2, 3, 1, 4).reshape(B, N, T * C)  # 每個節點自己的歷史攤平

        e = self.exo_proj(exo.reshape(B, -1))
        e = e.unsqueeze(1).expand(-1, N, -1)
        x = torch.cat([node_feat, e], dim=-1)

        for layer in self.layers:
            x = torch.einsum('ij,bjc->bic', self.A_norm, x)  # 聚合鄰居 (依 A_norm 權重)
            x = F.relu(layer(x))
            x = self.dropout(x)

        pred = self.out_proj(x).squeeze(-1).reshape(B, H, W)
        return pred


def cosine_beta_schedule(n_steps, s=0.008):
    """Diffusion 用的 noise schedule (Nichol & Dhariwal 的 cosine schedule, 比原始 DDPM 的
    linear schedule 在 step 數少的時候表現更穩定)。回傳每一步的 beta_t。"""
    steps = n_steps + 1
    t = torch.linspace(0, n_steps, steps) / n_steps
    alphas_cumprod = torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0.0001, 0.9999)


def timestep_embedding(t, dim):
    """標準的 sinusoidal timestep embedding (跟 Transformer 的 positional embedding 同一招),
    讓 denoiser 知道現在是 diffusion 的第幾步 (雜訊程度), 不同 step 要學不同的去噪行為。"""
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device).float() / half)
    args = t[:, None].float() * freqs[None]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


class DiffusionContextEncoder(nn.Module):
    """把過去 T 小時的曲面 + exo 市場特徵編碼成一張 (ctx_channels, H, W) 的條件特徵圖,
    做法跟 CNN2D 完全一樣 (時間攤平成 channel + exo 展平過 MLP 再 broadcast), 只是這裡的輸出
    是拿去當 denoiser 的條件, 不是直接當預測值。"""

    def __init__(self, T, surf_dim, exo_dim, ctx_channels=32, exo_hidden=8, n_layers=2):
        super().__init__()
        self.exo_proj = nn.Linear(T * exo_dim, exo_hidden)
        layers = []
        c_in = T * surf_dim + exo_hidden
        for _ in range(n_layers):
            layers += [nn.Conv2d(c_in, ctx_channels, kernel_size=3, padding=1), nn.GELU()]
            c_in = ctx_channels
        self.conv = nn.Sequential(*layers)

    def forward(self, surf, exo):
        B, T, H, W, C = surf.shape
        x = surf.permute(0, 1, 4, 2, 3).reshape(B, T * C, H, W)
        e = self.exo_proj(exo.reshape(B, -1))
        e_map = e[:, :, None, None].expand(-1, -1, H, W)
        x = torch.cat([x, e_map], dim=1)
        return self.conv(x)  # (B, ctx_channels, H, W)


class DiffusionDenoiser(nn.Module):
    """給定「加了 t 步雜訊的曲面」+ 條件特徵圖 + 目前是第幾步, 預測「加進去的雜訊是什麼」
    (標準 DDPM 的 epsilon-prediction 目標)。用小型殘差 conv block, timestep embedding 用
    FiLM-lite (只加 shift, 不做 scale) 的方式注入每個 block, 結構比 CNN2D 稍微複雜一點但
    量級接近, 沒有用真正的 UNet 下採樣/上採樣 (H,W 只有 20x11 左右, 沒必要)。"""

    def __init__(self, ctx_channels, hidden=32, n_layers=3, time_dim=32):
        super().__init__()
        self.time_dim = time_dim
        self.time_mlp = nn.Sequential(nn.Linear(time_dim, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.in_conv = nn.Conv2d(1 + ctx_channels, hidden, kernel_size=3, padding=1)
        n_groups = 8 if hidden % 8 == 0 else 1
        self.blocks = nn.ModuleList([nn.Conv2d(hidden, hidden, kernel_size=3, padding=1) for _ in range(n_layers)])
        self.norms = nn.ModuleList([nn.GroupNorm(n_groups, hidden) for _ in range(n_layers)])
        self.out_conv = nn.Conv2d(hidden, 1, kernel_size=3, padding=1)

    def forward(self, y_t, context, t):
        """y_t: (B,H,W) 加了雜訊的曲面  context: (B,ctx_channels,H,W)  t: (B,) 整數 timestep"""
        temb = self.time_mlp(timestep_embedding(t, self.time_dim))  # (B, hidden)
        x = torch.cat([y_t.unsqueeze(1), context], dim=1)
        x = F.gelu(self.in_conv(x))
        for conv, norm in zip(self.blocks, self.norms):
            h = conv(x) + temb[:, :, None, None]
            h = F.gelu(norm(h))
            x = x + h
        return self.out_conv(x).squeeze(1)  # (B,H,W) 預測的雜訊


class ConditionalDiffusion(nn.Module):
    """Conditional DDPM: 用過去 T 小時的曲面+exo 當條件, 對「下一小時曲面」做 denoising diffusion。

    跟其他模型不一樣的地方: forward(surf, exo) 的語意仍然維持「輸入條件, 輸出 (B,H,W) 點估計」,
    這樣才能直接沿用 iv_common 既有的 evaluate()/save_predictions_csv() 等共用邏輯 -- 但背後做的
    事情是跑完整 n_diffusion_steps 步的 reverse sampling, 從純雜訊逐步還原出曲面, 重複
    n_samples 次取平均當點估計 (擴散模型典型用法: ensemble mean 當 point forecast, 順便比單次
    sampling 穩定)。

    訓練不能直接用 forward() (每個 batch 都跑完整 sampling 太貴, 也不是 DDPM 該有的訓練方式) --
    要用 training_loss(), 對應的訓練迴圈是另外寫的 train_diffusion_model(), 不是共用的
    train_model()。"""

    def __init__(self, H, W, T, surf_dim, exo_dim, ctx_channels=32, hidden=32, n_layers=3,
                 exo_hidden=8, n_ctx_layers=2, time_dim=32, n_diffusion_steps=30, n_samples=4):
        super().__init__()
        self.H, self.W = H, W
        self.n_diffusion_steps = n_diffusion_steps
        self.n_samples = n_samples

        self.context_encoder = DiffusionContextEncoder(T, surf_dim, exo_dim, ctx_channels, exo_hidden, n_ctx_layers)
        self.denoiser = DiffusionDenoiser(ctx_channels, hidden, n_layers, time_dim)

        betas = cosine_beta_schedule(n_diffusion_steps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)

    def training_loss(self, surf, exo, yb, mb):
        """標準 DDPM 訓練目標: 隨機選一個 timestep t, 對 target 加對應程度的雜訊, 讓 denoiser
        預測加了什麼雜訊, 算 MSE (只看有真實報價的格子, 用 mb 遮罩, 跟其他模型的 loss 一致)。"""
        B = surf.shape[0]
        context = self.context_encoder(surf, exo)
        t = torch.randint(0, self.n_diffusion_steps, (B,), device=surf.device)
        eps = torch.randn_like(yb)
        sqrt_ac = self.alphas_cumprod[t].sqrt().view(B, 1, 1)
        sqrt_1m_ac = (1 - self.alphas_cumprod[t]).sqrt().view(B, 1, 1)
        y_t = sqrt_ac * yb + sqrt_1m_ac * eps
        eps_hat = self.denoiser(y_t, context, t)
        return ((eps_hat - eps) ** 2 * mb).sum() / mb.sum().clamp_min(1.0)

    @torch.no_grad()
    def _sample_once(self, surf, exo):
        """從純高斯雜訊開始, 沿著 t=n_diffusion_steps-1 -> 0 做 ancestral sampling, 逐步去噪
        還原出一張曲面 (標準 DDPM reverse process)。

        用 x0-parameterization (先從 eps_hat 反推 x0_pred, 再用 x0_pred 跟 y_t 的加權組合當
        posterior mean), 不是直接用 1/sqrt(alpha_t) 那個原始公式 -- n_diffusion_steps 只有
        30 步、cosine schedule 在最後一步 alpha 會被壓到接近 0.0001, 1/sqrt(alpha) 會爆炸到
        ~100 倍, 30 步累積下來整個 sampling 會發散 (實測 test_r2 掉到 -89 萬, 就是這個原因)。
        x0-parameterization 的分母是 (1-alpha_bar_t), 除了 t=0 附近以外都遠離 0, 數值穩定
        很多, 另外把 x0_pred clip 到已知的 IV 合理值域 (寬鬆抓 [-0.5, 1.5]) 當雙重保險
        (標準 DDPM/improved-DDPM 實作常見的 static thresholding)。"""
        B = surf.shape[0]
        context = self.context_encoder(surf, exo)
        y = torch.randn(B, self.H, self.W, device=surf.device)
        one = torch.tensor(1.0, device=surf.device)
        for i in reversed(range(self.n_diffusion_steps)):
            t = torch.full((B,), i, device=surf.device, dtype=torch.long)
            eps_hat = self.denoiser(y, context, t)

            alpha_t = self.alphas[i]
            beta_t = self.betas[i]
            alpha_bar_t = self.alphas_cumprod[i]
            alpha_bar_prev = self.alphas_cumprod[i - 1] if i > 0 else one

            x0_pred = (y - (1 - alpha_bar_t).sqrt() * eps_hat) / alpha_bar_t.sqrt().clamp_min(1e-4)
            x0_pred = x0_pred.clamp(-0.5, 1.5)

            coef1 = alpha_bar_prev.sqrt() * beta_t / (1 - alpha_bar_t)
            coef2 = alpha_t.sqrt() * (1 - alpha_bar_prev) / (1 - alpha_bar_t)
            mean = coef1 * x0_pred + coef2 * y

            if i > 0:
                posterior_var = beta_t * (1 - alpha_bar_prev) / (1 - alpha_bar_t)
                y = mean + posterior_var.sqrt() * torch.randn_like(y)
            else:
                y = mean
        return y

    def forward(self, surf, exo):
        samples = torch.stack([self._sample_once(surf, exo) for _ in range(self.n_samples)], dim=0)
        return samples.mean(0)  # (B,H,W)


class BPNN(nn.Module):
    """最基本的 BP (backpropagation) 全連接網路 baseline: 把整個輸入窗口 (曲面 + exo) 攤平成
    一條向量, 過幾層 Linear+ReLU, 最後一層直接輸出 H*W 個值 reshape 回曲面 -- 不像 CNN/Transformer
    有任何空間/時間結構的先驗假設, 純粹讓全連接層自己學。"""

    def __init__(self, H, W, T, surf_dim, exo_dim, hidden=256, n_layers=3, dropout=0.1):
        super().__init__()
        self.H, self.W = H, W
        in_dim = T * H * W * surf_dim + T * exo_dim
        dims = [in_dim] + [hidden] * n_layers
        layers = []
        for a, b in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(a, b), nn.ReLU(), nn.Dropout(dropout)]
        layers.append(nn.Linear(dims[-1], H * W))
        self.net = nn.Sequential(*layers)

    def forward(self, surf, exo):
        """surf: (B, T, H, W, surf_dim)  exo: (B, T, K)"""
        B = surf.shape[0]
        x = torch.cat([surf.reshape(B, -1), exo.reshape(B, -1)], dim=1)
        pred = self.net(x).reshape(B, self.H, self.W)
        return pred


# ---------- Persistence-Anchored Low-rank Surface forecaster (PALS) ----------
# 資料探索 (見 logs/pals_run.log 開頭的分析) 的三個結論:
#   1) 「每格複製過去窗口裡最後一次有報價的值」(walk-back persistence, 零參數) 的 test 誤差
#      (R2 0.973 / RMSE 0.0212) 就已經打平最好的 GNN、打贏其他所有神經網路 baseline。
#   2) IV 曲面逐小時的變化 Δ 幾乎是不可預測的雜訊 (自我相關 ~0, 任何動量/外推規則在 Δ 上的
#      R2 都是大幅負值)。在 t-1、t 都有報價的格子上 persistence 的 RMSE 只有 0.0066。
#   3) 主要誤差集中在「上一小時沒報價、這一小時才出現」的格子 (約佔 test 目標格的 0.8%) --
#      那是個空間補洞問題, 不是時間預測問題。persistence + 低秩空間補洞 的 oracle 就有
#      R2 0.980 / RMSE 0.0183, 贏過 GNN。
# PALS 就是把這三點寫進架構: persistence 當解析 backbone, 低秩 PCA 補洞頭補上一小時沒有的
# 格子, 再加一個「在 Δ 的 PCA 子空間裡、被強烈阻尼」的低秩時間修正 (可選 GRU / Koopman-DMDc /
# soft-MoE 三種 predictor)。輸出 = backbone + basis @ (小)修正, 所以誤差從穩定核心的 ~0.007
# 起跳, 只能往下修, 不會像逐格回歸那樣爆走。

def build_pca_basis(X, M, train_end, n_level=12, n_diff=8):
    """在 train 期間 (X[:train_end]) 上做兩組 PCA, 回傳固定基底 (buffer, 不是學出來的):
      - level basis: 對曲面本身做 PCA (缺格用該格 train 期間的平均填補後置中), 給空間補洞頭用。
      - diff basis : 對曲面的逐小時一階差分做 PCA (只用 t、t-1 都有報價的格子), 給時間修正頭用 --
        Δ 的主成分就是「整體水平平移 / 期限結構扭轉 / skew 變化」這種平滑模態, 把時間修正限制在
        這個子空間裡, 修正量再大也是一張平滑的 (tau,x) 圖, 不會有逐格離群。
    """
    Xn = X[:train_end].reshape(train_end, -1).cpu().numpy().astype(np.float64)
    Mn = M[:train_end].reshape(train_end, -1).cpu().numpy().astype(bool)
    cell_mean = np.array([Xn[Mn[:, j], j].mean() if Mn[:, j].any() else 0.0
                          for j in range(Xn.shape[1])])
    Xf = np.where(Mn, Xn, cell_mean[None, :])
    level_mu = Xf.mean(0)
    _, Sl, Vl = np.linalg.svd(Xf - level_mu, full_matrices=False)

    D = np.diff(Xn, axis=0)
    Dm = Mn[1:] & Mn[:-1]
    Df = np.where(Dm, D, 0.0)
    diff_mu = Df.mean(0)
    _, Sd, Vd = np.linalg.svd(Df - diff_mu, full_matrices=False)

    return SimpleNamespace(
        level_mu=torch.tensor(level_mu, dtype=torch.float32),
        level_basis=torch.tensor(np.ascontiguousarray(Vl[:n_level].T), dtype=torch.float32),
        diff_mu=torch.tensor(diff_mu, dtype=torch.float32),
        diff_basis=torch.tensor(np.ascontiguousarray(Vd[:n_diff].T), dtype=torch.float32),
        level_evr=Sl[:n_level] ** 2 / (Sl ** 2).sum(),
        diff_evr=Sd[:n_diff] ** 2 / (Sd ** 2).sum(),
    )


class PersistenceModel(nn.Module):
    """零參數 baseline: 下一小時每一格 = 過去窗口裡該格最後一次有報價的值 (walk-back persistence),
    整個窗口都沒報過價的格子填 0。不需要 train_model(), 直接 build 完丟進 evaluate() 就好。"""

    def __init__(self, H, W):
        super().__init__()
        self.H, self.W = H, W

    def forward(self, surf, exo):
        B, T, H, W, C = surf.shape
        v, m = surf[..., 0], surf[..., 1]
        out = v.new_zeros(B, H, W)
        filled = torch.zeros(B, H, W, dtype=torch.bool, device=v.device)
        for t in range(T - 1, -1, -1):
            take = (m[:, t] > 0) & ~filled
            out = torch.where(take, v[:, t], out)
            filled = filled | take
        return out


class _PALSGRU(nn.Module):
    """diff-factor 序列 (call + put) + exo -> 下一步 diff-factor。單層 GRU, 刻意小。"""

    def __init__(self, k_diff, exo_dim, hidden, dropout):
        super().__init__()
        self.gru = nn.GRU(2 * k_diff + exo_dim, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, k_diff))

    def forward(self, fd, fpd, exo):
        h, _ = self.gru(torch.cat([fd, fpd, exo], dim=-1))
        return self.head(h[:, -1])


class _PALSKoopman(nn.Module):
    """DMD with control: 在 diff-factor 空間學一個線性一步映射 d_next = A d_last + Bu u_last。
    參數只有 k_diff^2 + k_diff*K 個 (~110), 當「因子動態基本上是線性」的極簡 predictor / ablation。"""

    def __init__(self, k_diff, exo_dim):
        super().__init__()
        self.A = nn.Parameter(torch.zeros(k_diff, k_diff))
        self.Bu = nn.Parameter(torch.zeros(k_diff, exo_dim))

    def forward(self, fd, fpd, exo):
        return fd[:, -1] @ self.A.T + exo[:, -1] @ self.Bu.T


class _PALSMoE(nn.Module):
    """先分群再預測的 soft 版本: gate 依「最近一刻的 call/put diff-factor + 市場狀態」在 E 個
    expert (各自一個小 GRU) 之間做 softmax 加權。等價於把市場切成 E 個 regime、每個 regime
    一套因子動態, 但 regime 歸屬是連續權重不是硬分群, 小樣本下比硬 KMeans 穩。"""

    def __init__(self, k_diff, exo_dim, hidden, dropout, n_experts=3):
        super().__init__()
        self.experts = nn.ModuleList(
            [_PALSGRU(k_diff, exo_dim, hidden, dropout) for _ in range(n_experts)])
        self.gate = nn.Sequential(
            nn.Linear(2 * k_diff + exo_dim, hidden), nn.ReLU(), nn.Linear(hidden, n_experts))

    def forward(self, fd, fpd, exo):
        g = torch.softmax(self.gate(torch.cat([fd[:, -1], fpd[:, -1], exo[:, -1]], dim=-1)), dim=-1)
        outs = torch.stack([e(fd, fpd, exo) for e in self.experts], dim=1)  # (B, E, k_diff)
        return (g.unsqueeze(-1) * outs).sum(1)


class PersistenceAnchoredLowRank(nn.Module):
    """persistence backbone + 低秩空間補洞 + 阻尼低秩時間修正。forward 語意跟其他模型一樣
    (吃輸入窗口, 吐 (B,H,W) 點估計), 可直接沿用 iv_common 的 train_model()/evaluate()。"""

    def __init__(self, H, W, T, exo_dim, level_mu, level_basis, diff_mu, diff_basis,
                 predictor="gru", gru_hidden=64, n_experts=3, dropout=0.1,
                 score_ridge=1e-2, corr_scale=0.1, use_residual=False, res_channels=16):
        super().__init__()
        self.H, self.W = H, W
        self.kL, self.kD = level_basis.shape[1], diff_basis.shape[1]
        self.score_ridge = score_ridge
        self.use_residual = use_residual
        self.register_buffer("level_mu", level_mu)
        self.register_buffer("level_basis", level_basis)
        self.register_buffer("diff_mu", diff_mu)
        self.register_buffer("diff_basis", diff_basis)
        self.register_buffer("eyeL", torch.eye(self.kL))
        self.register_buffer("eyeD", torch.eye(self.kD))

        kD, K = self.kD, exo_dim
        if predictor == "none":
            self.predictor = None
        elif predictor == "gru":
            self.predictor = _PALSGRU(kD, K, gru_hidden, dropout)
        elif predictor == "koopman":
            self.predictor = _PALSKoopman(kD, K)
        elif predictor == "moe":
            self.predictor = _PALSMoE(kD, K, gru_hidden, dropout, n_experts)
        else:
            raise ValueError(f"unknown predictor: {predictor!r}")

        # 修正幅度的整體縮放, 學得出來但初始壓很小 (corr_scale), 讓模型從 persistence 附近起步。
        # predictor="none" 時沒有時間修正這條路, 就不建這個參數 (模型變成零可學參數的下限版本)。
        if self.predictor is not None:
            self.log_corr_scale = nn.Parameter(torch.tensor(float(np.log(corr_scale))))

        if use_residual:
            self.res_net = nn.Sequential(
                nn.Conv2d(3, res_channels, 3, padding=1), nn.GELU(),
                nn.Conv2d(res_channels, 1, 3, padding=1))

    def _fit(self, basis, eye, x_centered, w):
        """masked 最小平方: (Bᵀ diag(w) B + ridge·I) f = Bᵀ (w ⊙ x_centered), 逐 (batch,time) 解。
        對變動的 mask 比「先固定填補再投影」穩 -- 少數格子有觀測時 ridge 讓解不爆。"""
        A = torch.einsum('nk,btn,nl->btkl', basis, w, basis) + self.score_ridge * eye
        rhs = torch.einsum('nk,btn->btk', basis, w * x_centered)
        return torch.linalg.solve(A, rhs.unsqueeze(-1)).squeeze(-1)

    def forward(self, surf, exo):
        B, T, H, W, C = surf.shape
        N = H * W
        v, m = surf[..., 0].reshape(B, T, N), surf[..., 1].reshape(B, T, N)
        pv, pm = surf[..., 2].reshape(B, T, N), surf[..., 3].reshape(B, T, N)

        # (1) persistence backbone: 每格窗口內最後一次有報價的值
        persist = v.new_zeros(B, N)
        filled = torch.zeros(B, N, dtype=torch.bool, device=v.device)
        for t in range(T - 1, -1, -1):
            take = (m[:, t] > 0) & ~filled
            persist = torch.where(take, v[:, t], persist)
            filled = filled | take

        # (2) 低秩空間補洞: 用最後一張曲面觀測到的格子擬合 level basis, 重建沒被 persistence
        #     填到的格子
        gL = self._fit(self.level_basis, self.eyeL,
                       (v[:, -1] - self.level_mu).unsqueeze(1), m[:, -1:])[:, 0]
        completion = self.level_mu + gL @ self.level_basis.t()
        base = torch.where(filled, persist, completion)

        # (3) 阻尼低秩時間修正: 在 Δ 的 PCA 子空間裡預測下一步的因子變化
        corr = v.new_zeros(B, N)
        if self.predictor is not None:
            dv, dw = v[:, 1:] - v[:, :-1], m[:, 1:] * m[:, :-1]
            dpv, dpw = pv[:, 1:] - pv[:, :-1], pm[:, 1:] * pm[:, :-1]
            fd = self._fit(self.diff_basis, self.eyeD, dv - self.diff_mu, dw)
            fpd = self._fit(self.diff_basis, self.eyeD, dpv - self.diff_mu, dpw)
            d_next = self.predictor(fd, fpd, exo[:, 1:])            # (B, kD)
            corr = self.log_corr_scale.exp() * (d_next @ self.diff_basis.t())

        out = (base + corr).reshape(B, H, W)
        if self.use_residual:
            stacked = torch.stack([out, surf[:, -1, :, :, 0], surf[:, -1, :, :, 1]], dim=1)
            out = out + 0.02 * torch.tanh(self.res_net(stacked).squeeze(1))
        return out


# ---------- Patch 式 ViT / 純 Mamba ----------
# 兩個模型都把 (tau,x) 曲面切成 2D patch, 差別在 token 怎麼混合。各有兩種模式:
#   direct  : 直接回歸整張曲面 (跟 CNN2D/GNN 同一類, 看架構本身的能力)
#   anchored: 輸出 = PALS(predictor="none") 的 base + 殘差, 殘差 head 零初始化, 所以訓練起點
#             就是 PALS, 用來回答「ViT/Mamba 能不能在 PALS 之上再多學到東西」。
class _PatchForecaster(nn.Module):
    """ViT/Mamba 共用的外殼: exo 標準化、anchor、patch 還原成曲面。子類別實作 encode()。"""

    def __init__(self, H, W, T, surf_dim, exo_dim, d_model, patch_size, exo_mean, exo_std, anchor=None):
        super().__init__()
        self.H, self.W, self.T, self.p = H, W, T, patch_size
        self.pad_h = (patch_size - H % patch_size) % patch_size  # 補到 patch_size 的倍數, 輸出時再切掉
        self.pad_w = (patch_size - W % patch_size) % patch_size
        self.grid_h = (H + self.pad_h) // patch_size
        self.grid_w = (W + self.pad_w) // patch_size
        self.n_patches = self.grid_h * self.grid_w
        self.anchor = anchor  # 零可學參數的 PALS(none), 沒有 anchor 就是 direct 模式
        self.surf_dim = surf_dim + (1 if anchor is not None else 0)  # anchored 多一個 base channel
        self.register_buffer("exo_mean", exo_mean)
        self.register_buffer("exo_std", exo_std)
        self.head = nn.Linear(d_model, patch_size * patch_size)
        if anchor is not None:  # 零初始化: 第 0 步的輸出就等於 PALS
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)

    def forward(self, surf, exo):
        """surf: (B, T, H, W, surf_dim)  exo: (B, T, K)"""
        B, T, H, W, _ = surf.shape
        exo = (exo - self.exo_mean) / self.exo_std
        base = None
        if self.anchor is not None:
            base = self.anchor(surf, exo)  # anchor 只用 surf 的值與 mask, 不看 exo
            base_ch = base[:, None, :, :, None].expand(B, T, H, W, 1)
            surf = torch.cat([surf, base_ch], dim=-1)
        x = surf.permute(0, 1, 4, 2, 3)  # (B, T, C, H, W)
        x = F.pad(x.reshape(B * T, -1, H, W), (0, self.pad_w, 0, self.pad_h)).reshape(
            B, T, -1, H + self.pad_h, W + self.pad_w)

        tokens = self.encode(x, exo)  # (B, n_patches, D)
        out = self.head(tokens).reshape(B, self.grid_h, self.grid_w, self.p, self.p)
        out = out.permute(0, 1, 3, 2, 4).reshape(B, H + self.pad_h, W + self.pad_w)[:, :H, :W]
        return out if base is None else base + out


class SurfaceViT(_PatchForecaster):
    """Vision Transformer: 整個窗口攤平成 T*C 個 channel 當一張圖切 patch, 加一個 exo token,
    過標準 pre-norm Transformer encoder。跟 ST-Transformer 不同, 沒有分開的時間/空間 attention。"""

    def __init__(self, H, W, T, surf_dim, exo_dim, d_model=64, n_heads=4, n_layers=3, dropout=0.1,
                 patch_size=2, mlp_ratio=4, **kw):
        super().__init__(H, W, T, surf_dim, exo_dim, d_model, patch_size, **kw)
        self.patch = nn.Conv2d(T * self.surf_dim, d_model, patch_size, stride=patch_size)
        self.pos = nn.Parameter(torch.randn(self.n_patches, d_model) * 0.02)
        self.exo_token = nn.Linear(T * exo_dim, d_model)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model, n_heads, d_model * mlp_ratio, dropout,
                                       activation="gelu", batch_first=True, norm_first=True)
            for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)

    def encode(self, x, exo):
        B, T, C, Hp, Wp = x.shape
        z = self.patch(x.reshape(B, T * C, Hp, Wp)).flatten(2).transpose(1, 2) + self.pos[None]
        z = torch.cat([self.exo_token(exo.reshape(B, -1)).unsqueeze(1), z], dim=1)
        for blk in self.blocks:
            z = blk(z)
        return self.norm(z[:, 1:])  # 丟掉 exo token


class SurfaceMamba(_PatchForecaster):
    """純 Mamba (完全沒有 attention), 跟 ST-Mamba 不同 -- 那個只有時間軸換成 Mamba, 空間與 exo
    還是 attention。每個小時各自切 patch, 每層依序做:
      (1) 每個 patch 沿時間軸掃描 (單向, 因為時間有方向性)
      (2) 同一小時內沿 x 軸、沿 tau 軸各做雙向掃描 (axial; 每條序列才 10 步, python 迴圈跑得動)
    exo 每小時投影後加到該小時所有 token 上。最後取最近一小時的 token 輸出。"""

    def __init__(self, H, W, T, surf_dim, exo_dim, d_model=64, n_layers=3, dropout=0.1,
                 patch_size=2, state_dim=16, **kw):
        super().__init__(H, W, T, surf_dim, exo_dim, d_model, patch_size, **kw)
        self.patch = nn.Conv2d(self.surf_dim, d_model, patch_size, stride=patch_size)
        self.pos = nn.Parameter(torch.randn(self.n_patches, d_model) * 0.02)
        self.time_pos = nn.Parameter(torch.randn(T, d_model) * 0.02)
        self.exo_proj = nn.Linear(exo_dim, d_model)
        self.dropout = nn.Dropout(dropout)
        block = lambda: TemporalMamba(d_model, state_dim)
        self.time_scan = nn.ModuleList([block() for _ in range(n_layers)])
        self.x_fwd = nn.ModuleList([block() for _ in range(n_layers)])
        self.x_bwd = nn.ModuleList([block() for _ in range(n_layers)])
        self.tau_fwd = nn.ModuleList([block() for _ in range(n_layers)])
        self.tau_bwd = nn.ModuleList([block() for _ in range(n_layers)])
        self.norms = nn.ModuleList([
            nn.ModuleList([nn.LayerNorm(d_model) for _ in range(3)]) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)

    @staticmethod
    def _bi(fwd, bwd, s):
        return fwd(s) + bwd(s.flip(1)).flip(1)

    def encode(self, x, exo):
        B, T, C, Hp, Wp = x.shape
        gh, gw, P = self.grid_h, self.grid_w, self.n_patches
        z = self.patch(x.reshape(B * T, C, Hp, Wp)).flatten(2).transpose(1, 2).reshape(B, T, P, -1)
        z = z + self.pos[None, None] + self.time_pos[None, :, None] + self.exo_proj(exo).unsqueeze(2)
        D = z.shape[-1]
        for i, (nt, nx, ntau) in enumerate(self.norms):
            s = z.permute(0, 2, 1, 3).reshape(B * P, T, D)
            s = s + self.dropout(self.time_scan[i](nt(s)))
            z = s.reshape(B, P, T, D).permute(0, 2, 1, 3)

            s = z.reshape(B * T * gh, gw, D)  # 同 tau 列, 沿 x 掃
            s = s + self.dropout(self._bi(self.x_fwd[i], self.x_bwd[i], nx(s)))
            z = s.reshape(B, T, gh, gw, D)

            s = z.permute(0, 1, 3, 2, 4).reshape(B * T * gw, gh, D)  # 同 x 行, 沿 tau 掃
            s = s + self.dropout(self._bi(self.tau_fwd[i], self.tau_bwd[i], ntau(s)))
            z = s.reshape(B, T, gw, gh, D).permute(0, 1, 3, 2, 4).reshape(B, T, P, D)
        return self.norm(z[:, -1])


class SurfaceCNN(_PatchForecaster):
    """CNN2D 的同款架構 (時間*channel 攤平成一張圖 + exo 投影後 broadcast + 幾層 2D conv),
    套進 _PatchForecaster 外殼 (patch_size=1, 每格一個 token), 所以也有 anchored 模式。
    跟原本的 CNN2D 差在: exo 有用 train 期間統計量標準化、activation 用 GELU、kernel 大小可調。"""

    def __init__(self, H, W, T, surf_dim, exo_dim, d_model=32, n_layers=3, dropout=0.1,
                 kernel_size=3, exo_channels=8, **kw):
        super().__init__(H, W, T, surf_dim, exo_dim, d_model, 1, **kw)
        self.exo_proj = nn.Linear(T * exo_dim, exo_channels)
        layers, c_in = [], T * self.surf_dim + exo_channels
        for _ in range(n_layers):
            layers += [nn.Conv2d(c_in, d_model, kernel_size, padding=kernel_size // 2), nn.GELU(),
                       nn.Dropout(dropout)]
            c_in = d_model
        self.conv = nn.Sequential(*layers)

    def encode(self, x, exo):
        B, T, C, Hp, Wp = x.shape
        e = self.exo_proj(exo.reshape(B, -1))[:, :, None, None].expand(-1, -1, Hp, Wp)
        z = self.conv(torch.cat([x.reshape(B, T * C, Hp, Wp), e], dim=1))  # (B, D, H, W)
        return z.flatten(2).transpose(1, 2)  # (B, H*W, D)


class SurfaceLSTM(_PatchForecaster):
    """每小時的曲面先過 3x3 conv (吃到鄰格) 再切 patch, 加上該小時的 exo, 每個 patch 各自用
    (多層) LSTM 沿時間軸掃過 12 小時, 取最後一步的 hidden 當 token。空間資訊只來自 conv embedding,
    時間動態全交給 LSTM -- 跟 ST-LSTM (只把 ST-Transformer 的 temporal attention 換成 LSTM) 不同。"""

    def __init__(self, H, W, T, surf_dim, exo_dim, d_model=64, n_layers=1, dropout=0.1,
                 patch_size=2, **kw):
        super().__init__(H, W, T, surf_dim, exo_dim, d_model, patch_size, **kw)
        self.embed = nn.Sequential(
            nn.Conv2d(self.surf_dim, d_model, 3, padding=1), nn.GELU(),
            nn.Conv2d(d_model, d_model, patch_size, stride=patch_size))
        self.pos = nn.Parameter(torch.randn(self.n_patches, d_model) * 0.02)
        self.exo_proj = nn.Linear(exo_dim, d_model)
        self.lstm = nn.LSTM(d_model, d_model, num_layers=n_layers, batch_first=True,
                            dropout=dropout if n_layers > 1 else 0.0)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

    def encode(self, x, exo):
        B, T, C, Hp, Wp = x.shape
        P = self.n_patches
        z = self.embed(x.reshape(B * T, C, Hp, Wp)).flatten(2).transpose(1, 2).reshape(B, T, P, -1)
        z = z + self.pos[None, None] + self.exo_proj(exo).unsqueeze(2)
        z = z.permute(0, 2, 1, 3).reshape(B * P, T, -1)
        out, _ = self.lstm(self.dropout(z))
        return self.norm(out[:, -1]).reshape(B, P, -1)


DEFAULT_HP = dict(
    seed=42, d_model=64, n_heads=4, n_layers=3, dropout=0.1,
    lr=3e-4, weight_decay=1e-3,  # weight_decay 是 AdamW 的 L2 penalty term
    epochs=150, patience=15, batch_size=4, seq_len=SEQ_LEN,
)

DEFAULT_HP_CNN = dict(
    seed=42, channels=32, exo_channels=8, n_layers=3, dropout=0.1,
    lr=3e-4, weight_decay=1e-3,
    epochs=150, patience=15, batch_size=4, seq_len=SEQ_LEN,
)

DEFAULT_HP_BPNN = dict(
    seed=42, hidden=256, n_layers=3, dropout=0.1,
    lr=3e-4, weight_decay=1e-3,
    epochs=150, patience=15, batch_size=4, seq_len=SEQ_LEN,
)

# LSTM/Mamba 變體跟 ST-Transformer 共用同一套外圍架構 (exo attention + spatial attention),
# 只有 temporal 混合方式不同, 所以直接沿用 best_hparams.json 調好的 d_model/n_layers/dropout/lr/
# weight_decay, 只把 seed 固定成 42 (不像 ST-Transformer 本身連 seed 都下去搜) --
# 這樣「temporal block 換成 LSTM/Mamba 是否更好」的比較才乾淨, 不會被不同的訓練配方混淆。
DEFAULT_HP_LSTM = dict(
    seed=42, d_model=64, n_heads=4, n_layers=3, dropout=0.27,
    lr=4.08e-4, weight_decay=2.81e-5,
    epochs=150, patience=15, batch_size=4, seq_len=SEQ_LEN,
)

DEFAULT_HP_MAMBA = dict(
    seed=42, d_model=64, n_heads=4, n_layers=3, dropout=0.27, mamba_state_dim=16,
    lr=4.08e-4, weight_decay=2.81e-5,
    epochs=150, patience=15, batch_size=4, seq_len=SEQ_LEN,
)

# CNN-Transformer 會另外跑 HPO (見 hpo_cnn_transformer.py), 這組只是 search 時的起點/預設值,
# 跟 DEFAULT_HP 的角色一樣, 真正拿去正式訓練的值會被 best_hparams_cnn_transformer.json 覆蓋。
DEFAULT_HP_CNN_TRANSFORMER = dict(
    seed=42, d_model=64, n_heads=4, n_layers=3, dropout=0.1, cnn_embed_layers=2,
    lr=3e-4, weight_decay=1e-3,
    epochs=150, patience=15, batch_size=4, seq_len=SEQ_LEN,
)

# GNN 也另外跑 HPO (見 hpo_gnn.py), 這組是 search 起點/預設值, 正式訓練會被
# best_hparams_gnn.json 覆蓋。knn_k/sigma 是圖結構本身的超參數 (幾個近鄰、高斯核寬度),
# 也一併放進 search 空間。
DEFAULT_HP_GNN = dict(
    seed=42, hidden=64, exo_hidden=8, n_layers=3, dropout=0.1, knn_k=8, sigma=1.0,
    lr=3e-4, weight_decay=1e-3,
    epochs=150, patience=15, batch_size=4, seq_len=SEQ_LEN,
)

# Diffusion 也另外跑 HPO (見 hpo_diffusion.py)。n_diffusion_steps/n_samples 不放進 search
# 空間 (架構/推論成本的旋鈕, 不是「有沒有 overfitting」那種超參數), search 只調
# lr/weight_decay/dropout(=0, 這個模型沒有 dropout 層)/hidden/n_layers/seed。
DEFAULT_HP_DIFFUSION = dict(
    seed=42, hidden=32, ctx_channels=32, exo_hidden=8, n_layers=3, n_ctx_layers=2,
    n_diffusion_steps=30, n_samples=4,
    lr=3e-4, weight_decay=1e-3,
    epochs=150, patience=15, batch_size=4, seq_len=SEQ_LEN,
)

# PALS: predictor 可切 "none" (純 persistence + 低秩補洞, 最穩的下限) / "gru" / "koopman" / "moe"。
# n_level/n_diff 是兩組 PCA 各取幾個主成分; corr_scale 是時間修正的初始縮放 (壓很小, 從
# persistence 附近起步); score_ridge 是 masked 最小平方的 ridge。lr 拉高、weight_decay 拉低,
# 因為可學參數本來就少 (幾萬個) 又有 persistence backbone 撐著, 不太會過擬合。
DEFAULT_HP_PALS = dict(
    seed=42, n_level=12, n_diff=8, predictor="gru", gru_hidden=64, n_experts=3,
    dropout=0.1, score_ridge=1e-2, corr_scale=0.1, use_residual=False, res_channels=16,
    lr=1e-3, weight_decay=1e-4,
    epochs=200, patience=25, batch_size=4, seq_len=SEQ_LEN,
)


# ViT/純 Mamba 的搜尋起點, 正式訓練會被 model/best_hparams_<name>.json 覆蓋。
DEFAULT_HP_VIT = dict(
    seed=42, d_model=64, n_heads=4, n_layers=3, dropout=0.1, patch_size=2, anchored=False,
    lr=3e-4, weight_decay=1e-3,
    epochs=150, patience=15, batch_size=4, seq_len=SEQ_LEN,
)

DEFAULT_HP_PURE_MAMBA = dict(
    seed=42, d_model=64, n_layers=3, dropout=0.1, patch_size=2, state_dim=16, anchored=False,
    lr=3e-4, weight_decay=1e-3,
    epochs=150, patience=15, batch_size=4, seq_len=SEQ_LEN,
)


def _patch_model_kwargs(data, hp):
    """exo 標準化統計量只用 train 期間; anchored 模式另外建零參數的 PALS(none) 當 backbone。"""
    train_end = data.T - int(data.T * VAL_FRAC) - int(data.T * TEST_FRAC)
    exo_train = data.EXO[:train_end]
    anchor = None
    if hp.get("anchored", False):
        b = build_pca_basis(data.X, data.M, train_end, n_level=12, n_diff=8)
        anchor = PersistenceAnchoredLowRank(
            data.H, data.W, hp.get("seq_len", SEQ_LEN), exo_dim=data.K,
            level_mu=b.level_mu, level_basis=b.level_basis,
            diff_mu=b.diff_mu, diff_basis=b.diff_basis, predictor="none")
    return dict(exo_mean=exo_train.mean(0), exo_std=exo_train.std(0).clamp_min(1e-8), anchor=anchor)


def build_model_vit(data, hp):
    return SurfaceViT(
        data.H, data.W, hp.get("seq_len", SEQ_LEN), surf_dim=4, exo_dim=data.K,
        d_model=hp.get("d_model", 64), n_heads=hp.get("n_heads", 4), n_layers=hp.get("n_layers", 3),
        dropout=hp.get("dropout", 0.1), patch_size=hp.get("patch_size", 2),
        **_patch_model_kwargs(data, hp),
    ).to(DEVICE)


def build_model_pure_mamba(data, hp):
    return SurfaceMamba(
        data.H, data.W, hp.get("seq_len", SEQ_LEN), surf_dim=4, exo_dim=data.K,
        d_model=hp.get("d_model", 64), n_layers=hp.get("n_layers", 3),
        dropout=hp.get("dropout", 0.1), patch_size=hp.get("patch_size", 2),
        state_dim=hp.get("state_dim", 16), **_patch_model_kwargs(data, hp),
    ).to(DEVICE)


DEFAULT_HP_CNN_PATCH = dict(
    seed=42, d_model=32, n_layers=3, dropout=0.1, kernel_size=3, exo_channels=8, anchored=False,
    lr=3e-4, weight_decay=1e-3,
    epochs=150, patience=15, batch_size=4, seq_len=SEQ_LEN,
)


def build_model_cnn_patch(data, hp):
    return SurfaceCNN(
        data.H, data.W, hp.get("seq_len", SEQ_LEN), surf_dim=4, exo_dim=data.K,
        d_model=hp.get("d_model", 32), n_layers=hp.get("n_layers", 3), dropout=hp.get("dropout", 0.1),
        kernel_size=hp.get("kernel_size", 3), exo_channels=hp.get("exo_channels", 8),
        **_patch_model_kwargs(data, hp),
    ).to(DEVICE)


DEFAULT_HP_LSTM_PATCH = dict(
    seed=42, d_model=64, n_layers=1, dropout=0.1, patch_size=2, anchored=False,
    lr=3e-4, weight_decay=1e-3,
    epochs=150, patience=15, batch_size=4, seq_len=SEQ_LEN,
)


def build_model_lstm_patch(data, hp):
    return SurfaceLSTM(
        data.H, data.W, hp.get("seq_len", SEQ_LEN), surf_dim=4, exo_dim=data.K,
        d_model=hp.get("d_model", 64), n_layers=hp.get("n_layers", 1), dropout=hp.get("dropout", 0.1),
        patch_size=hp.get("patch_size", 2), **_patch_model_kwargs(data, hp),
    ).to(DEVICE)


def build_model(data, hp):
    return STTransformer(
        data.H, data.W, hp.get("seq_len", SEQ_LEN), surf_dim=4, exo_dim=data.K,
        d_model=hp.get("d_model", 64), n_heads=hp.get("n_heads", 4),
        n_layers=hp.get("n_layers", 3), dropout=hp.get("dropout", 0.0),
    ).to(DEVICE)


def build_model_cnn(data, hp):
    return CNN2D(
        data.H, data.W, hp.get("seq_len", SEQ_LEN), surf_dim=4, exo_dim=data.K,
        channels=hp.get("channels", 32), exo_channels=hp.get("exo_channels", 8),
        n_layers=hp.get("n_layers", 3), dropout=hp.get("dropout", 0.0),
    ).to(DEVICE)


def build_model_bpnn(data, hp):
    return BPNN(
        data.H, data.W, hp.get("seq_len", SEQ_LEN), surf_dim=4, exo_dim=data.K,
        hidden=hp.get("hidden", 256), n_layers=hp.get("n_layers", 3), dropout=hp.get("dropout", 0.0),
    ).to(DEVICE)


def build_model_persistence(data, hp):
    return PersistenceModel(data.H, data.W).to(DEVICE)


def build_model_pals(data, hp):
    train_end = data.T - int(data.T * VAL_FRAC) - int(data.T * TEST_FRAC)
    b = build_pca_basis(data.X, data.M, train_end,
                        n_level=hp.get("n_level", 12), n_diff=hp.get("n_diff", 8))
    if hp.get("_verbose_basis", True):
        print(f"level PCA cum-evr @k={b.level_basis.shape[1]}: {float(b.level_evr.sum()):.4f}   "
              f"diff PCA cum-evr @k={b.diff_basis.shape[1]}: {float(b.diff_evr.sum()):.4f}")
    return PersistenceAnchoredLowRank(
        data.H, data.W, hp.get("seq_len", SEQ_LEN), exo_dim=data.K,
        level_mu=b.level_mu, level_basis=b.level_basis,
        diff_mu=b.diff_mu, diff_basis=b.diff_basis,
        predictor=hp.get("predictor", "gru"), gru_hidden=hp.get("gru_hidden", 64),
        n_experts=hp.get("n_experts", 3), dropout=hp.get("dropout", 0.1),
        score_ridge=hp.get("score_ridge", 1e-2), corr_scale=hp.get("corr_scale", 0.1),
        use_residual=hp.get("use_residual", False), res_channels=hp.get("res_channels", 16),
    ).to(DEVICE)


def build_model_gnn(data, hp):
    return GNN(
        data.H, data.W, hp.get("seq_len", SEQ_LEN), surf_dim=4, exo_dim=data.K,
        tau_grid=data.tau_grid, x_grid=data.x_grid,
        hidden=hp.get("hidden", 64), exo_hidden=hp.get("exo_hidden", 8),
        n_layers=hp.get("n_layers", 3), dropout=hp.get("dropout", 0.0),
        knn_k=hp.get("knn_k", 8), sigma=hp.get("sigma", 1.0),
    ).to(DEVICE)


def build_model_diffusion(data, hp):
    return ConditionalDiffusion(
        data.H, data.W, hp.get("seq_len", SEQ_LEN), surf_dim=4, exo_dim=data.K,
        ctx_channels=hp.get("ctx_channels", 32), hidden=hp.get("hidden", 32),
        n_layers=hp.get("n_layers", 3), exo_hidden=hp.get("exo_hidden", 8),
        n_ctx_layers=hp.get("n_ctx_layers", 2),
        n_diffusion_steps=hp.get("n_diffusion_steps", 30), n_samples=hp.get("n_samples", 4),
    ).to(DEVICE)


def build_model_lstm(data, hp):
    return STTransformer(
        data.H, data.W, hp.get("seq_len", SEQ_LEN), surf_dim=4, exo_dim=data.K,
        d_model=hp.get("d_model", 64), n_heads=hp.get("n_heads", 4),
        n_layers=hp.get("n_layers", 3), dropout=hp.get("dropout", 0.0),
        temporal_mode="lstm",
    ).to(DEVICE)


def build_model_mamba(data, hp):
    return STTransformer(
        data.H, data.W, hp.get("seq_len", SEQ_LEN), surf_dim=4, exo_dim=data.K,
        d_model=hp.get("d_model", 64), n_heads=hp.get("n_heads", 4),
        n_layers=hp.get("n_layers", 3), dropout=hp.get("dropout", 0.0),
        temporal_mode="mamba", mamba_state_dim=hp.get("mamba_state_dim", 16),
    ).to(DEVICE)


def build_model_cnn_transformer(data, hp):
    return STTransformer(
        data.H, data.W, hp.get("seq_len", SEQ_LEN), surf_dim=4, exo_dim=data.K,
        d_model=hp.get("d_model", 64), n_heads=hp.get("n_heads", 4),
        n_layers=hp.get("n_layers", 3), dropout=hp.get("dropout", 0.0),
        spatial_embed="cnn", cnn_embed_layers=hp.get("cnn_embed_layers", 2),
    ).to(DEVICE)


def train_model(data, hp, ckpt_path=None, verbose=True, model_builder=build_model):
    """用 train_starts 訓練、val_starts 做 early stopping, 回傳載入最佳權重的 model + 訓練紀錄。
    只碰 train/val, 不會用到 data.test_starts。model_builder 預設是 STTransformer,
    傳 build_model_cnn / build_model_bpnn 可以換成其他架構, 訓練迴圈邏輯共用。"""
    set_seed(hp["seed"])
    model = model_builder(data, hp)

    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        # 零可學參數的模型 (e.g. PersistenceModel, PALS predictor="none"): 沒東西可訓練,
        # 直接評估一次 val 就回傳, 不進訓練迴圈。
        model.eval()
        with torch.no_grad():
            surf_b, exo_b, yb, mb = make_batch(data, data.val_starts, hp.get("seq_len", SEQ_LEN))
            pred = model(surf_b, exo_b)
            val_loss = (((pred - yb) ** 2 * mb).sum() / mb.sum().clamp_min(1.0)).item()
        if verbose:
            print(f"no trainable params -> skip training, val_mse={val_loss:.6f}")
        if ckpt_path is not None:
            ckpt_path = Path(ckpt_path)
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), ckpt_path)
        return model, SimpleNamespace(best_val_mse=val_loss, history=[(0, val_loss, val_loss)], epochs_ran=0)

    opt_ = torch.optim.AdamW(trainable, lr=hp["lr"], weight_decay=hp["weight_decay"])

    batch_size = hp.get("batch_size", 4)
    epochs = hp.get("epochs", 150)
    patience = hp.get("patience", 15)
    train_starts = list(data.train_starts)  # 複製一份, shuffle 不動到原始 list

    best_val = float("inf")
    best_state = None
    bad_epochs = 0
    history = []

    for epoch in range(epochs):
        model.train()
        np.random.shuffle(train_starts)
        train_loss = 0.0
        for b in range(0, len(train_starts), batch_size):
            surf_b, exo_b, yb, mb = make_batch(data, train_starts[b:b + batch_size], hp.get("seq_len", SEQ_LEN))
            pred = model(surf_b, exo_b)
            loss = ((pred - yb) ** 2 * mb).sum() / mb.sum().clamp_min(1.0)

            opt_.zero_grad()
            loss.backward()
            opt_.step()
            train_loss += loss.item() * surf_b.size(0)
        train_loss /= len(train_starts)

        model.eval()
        with torch.no_grad():
            surf_b, exo_b, yb, mb = make_batch(data, data.val_starts, hp.get("seq_len", SEQ_LEN))
            pred = model(surf_b, exo_b)
            val_loss = (((pred - yb) ** 2 * mb).sum() / mb.sum().clamp_min(1.0)).item()

        if val_loss < best_val:
            best_val = val_loss
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1

        history.append((epoch, train_loss, val_loss))
        if verbose and (epoch % 10 == 0 or epoch == epochs - 1):
            print(f"epoch {epoch:03d}  train_mse={train_loss:.5f}  val_mse={val_loss:.5f}  bad_epochs={bad_epochs}")

        if bad_epochs >= patience:
            if verbose:
                print(f"early stop at epoch {epoch:03d} (val_mse 連續 {patience} 輪沒進步)")
            break

    model.load_state_dict(best_state)
    model.eval()

    if ckpt_path is not None:
        ckpt_path = Path(ckpt_path)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, ckpt_path)

    return model, SimpleNamespace(best_val_mse=best_val, history=history, epochs_ran=len(history))


def train_diffusion_model(data, hp, ckpt_path=None, verbose=True):
    """ConditionalDiffusion 專用訓練迴圈, 不能沿用 train_model() -- 訓練用的是 DDPM 的
    noise-prediction loss (model.training_loss()), 不是直接比較 forward() 的點估計:
    forward() 要跑完整 n_diffusion_steps 步的 reverse sampling, 每個 training step 都跑一次
    太貴, 也不是 DDPM 該有的訓練方式。early-stopping 的判斷標準也是 noise-prediction loss
    (同樣是為了不在訓練過程中跑昂貴的 sampling), 這是 diffusion 模型訓練的標準做法, 跟其他
    模型用 R2/MSE 點估計當 early-stopping 標準不完全一樣。找完最佳權重後, 外面呼叫
    evaluate() 才會真的用 forward() 做完整 sampling, 算出跟其他模型可以直接比較的 test R2。"""
    set_seed(hp["seed"])
    model = build_model_diffusion(data, hp)
    opt_ = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])

    batch_size = hp.get("batch_size", 4)
    epochs = hp.get("epochs", 150)
    patience = hp.get("patience", 15)
    train_starts = list(data.train_starts)

    best_val = float("inf")
    best_state = None
    bad_epochs = 0
    history = []

    for epoch in range(epochs):
        model.train()
        np.random.shuffle(train_starts)
        train_loss = 0.0
        for b in range(0, len(train_starts), batch_size):
            surf_b, exo_b, yb, mb = make_batch(data, train_starts[b:b + batch_size], hp.get("seq_len", SEQ_LEN))
            loss = model.training_loss(surf_b, exo_b, yb, mb)

            opt_.zero_grad()
            loss.backward()
            opt_.step()
            train_loss += loss.item() * surf_b.size(0)
        train_loss /= len(train_starts)

        model.eval()
        with torch.no_grad():
            surf_b, exo_b, yb, mb = make_batch(data, data.val_starts, hp.get("seq_len", SEQ_LEN))
            val_loss = model.training_loss(surf_b, exo_b, yb, mb).item()

        if val_loss < best_val:
            best_val = val_loss
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1

        history.append((epoch, train_loss, val_loss))
        if verbose and (epoch % 10 == 0 or epoch == epochs - 1):
            print(f"epoch {epoch:03d}  train_noise_mse={train_loss:.5f}  val_noise_mse={val_loss:.5f}  bad_epochs={bad_epochs}")

        if bad_epochs >= patience:
            if verbose:
                print(f"early stop at epoch {epoch:03d} (val_noise_mse 連續 {patience} 輪沒進步)")
            break

    model.load_state_dict(best_state)
    model.eval()

    if ckpt_path is not None:
        ckpt_path = Path(ckpt_path)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, ckpt_path)

    return model, SimpleNamespace(best_val_mse=best_val, history=history, epochs_ran=len(history))


def evaluate(model, data, starts, batch_size=4, seq_len=SEQ_LEN, device=DEVICE):
    """回傳 mse/mae/r2 (只看有真實報價的格子, 跟 result/evaluate_performance.py 算法一致) 以及原始 tensor。"""
    model.eval()
    preds, ys, ms = [], [], []
    with torch.no_grad():
        for b in range(0, len(starts), batch_size):
            surf_b, exo_b, yb, mb = make_batch(data, starts[b:b + batch_size], seq_len, device)
            preds.append(model(surf_b, exo_b))
            ys.append(yb)
            ms.append(mb)
    pred = torch.cat(preds, dim=0)
    yb_all = torch.cat(ys, dim=0)
    mb_all = torch.cat(ms, dim=0).bool()

    p = pred[mb_all].cpu().numpy()
    y = yb_all[mb_all].cpu().numpy()
    return SimpleNamespace(
        mse=mean_squared_error(y, p), mae=mean_absolute_error(y, p), r2=r2_score(y, p),
        pred=pred, yb=yb_all, mb=mb_all,
    )


def save_predictions_csv(pred, yb, mb, tau_grid, x_grid, filename):
    pred = pred.cpu().numpy()
    yb = yb.cpu().numpy()
    mb = mb.cpu().numpy().astype(bool)
    with open(filename, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["tau", "x", "predicted", "actual"])
        for t in range(pred.shape[0]):
            for h in range(pred.shape[1]):
                for w in range(pred.shape[2]):
                    if mb[t, h, w]:
                        writer.writerow([tau_grid[h], x_grid[w], pred[t, h, w], yb[t, h, w]])


def explain_cross_attention(model, data, start, seq_len=SEQ_LEN, layer=-1, device=DEVICE):
    """對單一樣本 (起點 start) 跑一次 forward, 回傳「每個 (tau,x) 格子, 對過去每一小時的每一個 exo
    特徵給了多少 attention weight」, 已經對 head 和 query-time (只取最後一小時, 也就是預測用的那個 token)
    取平均, 方便直接看。回傳 pandas DataFrame, 每列是 (tau, x, exo_hour_offset, exo_feature, weight)。

    layer=-1 用最後一層 (最靠近輸出, 通常最值得看); 想看每一層自己傳 layer=0..n_layers-1。
    """
    surf_b, exo_b, _, _ = make_batch(data, [start], seq_len, device)
    model.eval()
    with torch.no_grad():
        _, attn = model(surf_b, exo_b, return_attn=True)

    H, W, K, T = data.H, data.W, data.K, seq_len
    # cross attn 形狀: (B*T_query, n_heads, N, T*K); B=1, 只取最後一個 query time (預測實際用的那個 token)
    w = attn["cross"][layer]  # (T_query, n_heads, N, T*K)
    w_last_query = w[-1].mean(dim=0)  # 對 head 取平均 -> (N, T*K)
    w_grid = w_last_query.reshape(H, W, T, K).cpu().numpy()

    rows = []
    for h in range(H):
        for wi in range(W):
            for t in range(T):
                for k in range(K):
                    rows.append((data.tau_grid[h], data.x_grid[wi], t - (T - 1), data.exo_columns[k], w_grid[h, wi, t, k]))
    return pd.DataFrame(rows, columns=["tau", "x", "exo_hour_offset", "exo_feature", "attn_weight"])
