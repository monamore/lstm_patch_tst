"""
10_friSec_train.py
===================
基于两层 Stack 的 PatchTST→LSTM 结合模型。
第一层：
    - 随机抽样 3 份不同特征子集；
    - 对每份子集做 5 折时间序列交叉验证(保持顺序)，训练 PatchTST 与 BiLSTM；
    - 收集验证集预测(Level-1 features) 以及每折在测试集的平均预测。
第二层：
    - 使用验证集 Level-1 features 训练 LogisticRegression 融合器；
    - 在测试集用融合器得到最终预测并评估。
输出：
    ├── outputs/friSec_stack.pkl  (融合模型)
    └── outputs/roc_friSec.png
脚本参数尽量与其他 10_xxx 保持一致。
"""
import os, time, random, warnings, argparse, joblib
from pathlib import Path
from typing import List, Tuple
import numpy as np
import pandas as pd
import torch, torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, accuracy_score, f1_score,
                             recall_score, roc_curve, classification_report)
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SEED = 114514
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

# ---------- 模型定义：直接复用 10_model_compare 中的 PatchTST & BiLSTM ----------
class PatchTST(nn.Module):
    def __init__(self, in_dim: int, patch_len: int = 4, d_model: int = 64,
                 n_heads: int = 4, dropout: float = 0.2):
        super().__init__()
        self.patch_len = patch_len
        self.proj = nn.Linear(in_dim * patch_len, d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model, n_heads, dim_feedforward=d_model*4,
                                                   dropout=dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)

    def forward(self, x: torch.Tensor):  # x [B, T, F]
        B, T, F = x.shape
        n_patch = T // self.patch_len
        x = x[:, :n_patch * self.patch_len, :]
        x = x.reshape(B, n_patch, F * self.patch_len)  # 拼成 patch
        x = self.proj(x)                               # [B, N, d_model]
        h = self.encoder(x)
        return h  # 不做池化，保留序列特征

class BiLSTM(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 32, layers: int = 2, dropout: float = 0.3):
        super().__init__()
        self.lstm = nn.LSTM(in_dim, hidden, layers, batch_first=True,
                            dropout=dropout, bidirectional=True)
        self.fc = nn.Linear(hidden*2, 1)

    def forward(self, seq):  # seq [B, L, d]
        out, _ = self.lstm(seq)
        # 取最后一步
        feat = out[:, -1, :]
        return self.fc(feat).squeeze(-1)

# ---------- 数据处理 ----------

def sliding_window(arr, seq_len):
    X, y = [], []
    for i in range(len(arr) - seq_len):
        X.append(arr[i:i+seq_len, :-1])
        y.append(arr[i+seq_len, -1])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)

def load_csv(fp: str, seq_len: int) -> Tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(fp)
    # 自动识别标签列
    label_col = 'machine_failure' if 'machine_failure' in df.columns else (
        'label' if 'label' in df.columns else df.columns[-1])
    df = df.sort_values(df.columns[0])
    data = df.values.astype(np.float32)
    X, y = sliding_window(data, seq_len)
    return X, y

# 生成随机特征子集

def random_feature_subsets(total_feat: int, k: int = 3, keep_ratio: float = 0.7) -> List[np.ndarray]:
    idxs = list(range(total_feat))
    subsets = []
    for _ in range(k):
        random.shuffle(idxs)
        sel = idxs[: int(total_feat * keep_ratio)]
        subsets.append(np.sort(sel))
    return subsets

# 时间序列 5 折 split

def time_series_kfold(n_samples: int, n_splits: int = 5):
    fold_size = n_samples // n_splits
    for i in range(n_splits):
        val_start = i * fold_size
        val_end = n_samples if i == n_splits-1 else (i+1)*fold_size
        train_idx = list(range(0, val_start)) + list(range(val_end, n_samples))
        val_idx = list(range(val_start, val_end))
        yield np.array(train_idx), np.array(val_idx)

# ---------- 训练/评估帮助函数 ----------

def build_loaders(X, y, idx, batch, scaler: StandardScaler=None, shuffle=False):
    X_sel, y_sel = X[idx], y[idx]
    B, T, F = X_sel.shape
    # 如果提供的 scaler 特征数与当前不一致，重新拟合
    if scaler is not None and getattr(scaler, 'n_features_in_', F) == F:
        X_sel = scaler.transform(X_sel.reshape(-1, F)).reshape(B, T, F)
    else:
        tmp_scaler = StandardScaler().fit(X_sel.reshape(-1, F))
        X_sel = tmp_scaler.transform(X_sel.reshape(-1, F)).reshape(B, T, F)
    ds = TensorDataset(torch.tensor(X_sel), torch.tensor(y_sel))
    return DataLoader(ds, batch_size=batch, shuffle=shuffle)

def train_one(model: nn.Module, loader: DataLoader, opt, criterion, epochs=10):
    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            out = model(xb)
            if out.ndim > 1:
                out = out.mean(dim=tuple(range(1, out.ndim)))  # 全局平均到 [B]
            loss = criterion(out, yb)
            loss.backward(); opt.step()

@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader):
    model.eval(); preds=[]
    for batch in loader:
        xb = batch[0].to(DEVICE)
        out = torch.sigmoid(model(xb))
        if out.ndim > 1:
            out = out.mean(dim=tuple(range(1, out.ndim)))
        preds.append(out.cpu().numpy())
    return np.concatenate(preds)

# ---------- 主流程 ----------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train_csv', type=str, default='outputs/trainComb.csv')
    parser.add_argument('--test_csv', type=str, default='outputs/testComb.csv')
    parser.add_argument('--seq_len', type=int, default=48)
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--lr', type=float, default=1e-5)
    parser.add_argument('--keep_ratio', type=float, default=0.7, help='随机特征保留比例')
    args = parser.parse_args()

    X_train, y_train = load_csv(args.train_csv, args.seq_len)
    X_test, y_test   = load_csv(args.test_csv, args.seq_len)
    n_samples, seq_len, n_feat = X_train.shape
    subsets = random_feature_subsets(n_feat, k=3, keep_ratio=args.keep_ratio)

    # scaler 拟合所有训练数据
    scaler = StandardScaler()
    scaler.fit(X_train.reshape(-1, n_feat))

    level1_val = []  # (n_samples, 6) 3 子集 * 2 模型
    level1_test = [] # (n_test, 6)

    criterion = nn.BCEWithLogitsLoss()

    for s_idx, feat_idx in enumerate(subsets):
        print(f"\n=== 子集 {s_idx+1}/{len(subsets)} 维度 {len(feat_idx)} ===")
        X_sub = X_train[:,:,feat_idx]
        X_tst_sub = X_test[:,:,feat_idx]

        # 为 test 构建一次 loader（加速）
        test_loader_patch = DataLoader(TensorDataset(torch.tensor(X_tst_sub)), batch_size=args.batch)

        # 保存本子集两模型的 test 预测加权平均
        test_preds_patch = np.zeros(len(y_test))
        test_preds_lstm  = np.zeros(len(y_test))
        val_preds_patch  = np.zeros(len(y_train))
        val_preds_lstm   = np.zeros(len(y_train))

        for fold, (tr_idx, va_idx) in enumerate(time_series_kfold(n_samples, 5)):
            print(f" Fold {fold+1}/5")
            # 针对当前折重新拟合 scaler，仅使用训练索引数据以避免特征数不匹配问题
            fold_scaler = StandardScaler().fit(X_sub[tr_idx].reshape(-1, len(feat_idx)))
            # loaders
            train_loader = build_loaders(X_sub, y_train, tr_idx, args.batch, fold_scaler, shuffle=True)
            val_loader   = build_loaders(X_sub, y_train, va_idx, args.batch, fold_scaler)
            # 针对测试集也应用同一 scaler
            X_tst_scaled = fold_scaler.transform(X_tst_sub.reshape(-1, len(feat_idx))).reshape(X_tst_sub.shape)
            test_loader_patch = DataLoader(TensorDataset(torch.tensor(X_tst_scaled)), batch_size=args.batch)
            # PatchTST
            p_model = PatchTST(len(feat_idx)).to(DEVICE)
            p_opt   = torch.optim.Adam(p_model.parameters(), lr=args.lr)
            train_one(p_model, train_loader, p_opt, criterion, args.epochs)
            val_preds_patch[va_idx] = predict(p_model, val_loader)
            test_preds_patch += predict(p_model, test_loader_patch)
            # BiLSTM
            l_model = BiLSTM(d_model:=64 if hasattr(p_model,'proj') else len(feat_idx)).to(DEVICE)
            # 使用 PatchTST 提取序列做为输入
            def extract_loader(loader):
                feats=[]; labels=[]
                for xb, yb in loader:
                    xb = xb.to(DEVICE)
                    with torch.no_grad():
                        seq_feat = p_model(xb).cpu()
                    feats.append(seq_feat); labels.append(yb)
                Xnew = torch.cat(feats); ynew = torch.cat(labels)
                return DataLoader(TensorDataset(Xnew, ynew), batch_size=args.batch, shuffle=loader is train_loader)
            lstm_train = extract_loader(train_loader)
            lstm_val   = extract_loader(val_loader)
            lstm_opt   = torch.optim.Adam(l_model.parameters(), lr=args.lr)
            train_one(l_model, lstm_train, lstm_opt, criterion, args.epochs)
            val_preds_lstm[va_idx] = predict(l_model, lstm_val)
            # test loader for lstm
            feat_test = []
            for xb in test_loader_patch:
                xb = xb[0].to(DEVICE)
                with torch.no_grad():
                    feat_test.append(p_model(xb).cpu())
            lstm_test_loader = DataLoader(TensorDataset(torch.cat(feat_test)), batch_size=args.batch)
            test_preds_lstm += predict(l_model, lstm_test_loader)

        test_preds_patch /= 5; test_preds_lstm /=5
        level1_val.append(val_preds_patch); level1_val.append(val_preds_lstm)
        level1_test.append(test_preds_patch); level1_test.append(test_preds_lstm)

    level1_val  = np.vstack(level1_val).T  # shape (n_train, 6)
    level1_test = np.vstack(level1_test).T # shape (n_test, 6)

    # ---------- 第二层融合 ----------
    meta = LogisticRegression(max_iter=1000)
    meta.fit(level1_val, y_train)
    test_prob = meta.predict_proba(level1_test)[:,1]

    auc = roc_auc_score(y_test, test_prob)
    acc = accuracy_score(y_test, (test_prob>0.5).astype(int))
    f1  = f1_score(y_test, (test_prob>0.5).astype(int))
    rec = recall_score(y_test, (test_prob>0.5).astype(int))
    print(f"\nStack 模型  Test AUC={auc:.3f}  ACC={acc:.3f}  F1={f1:.3f}  REC={rec:.3f}")
    print(classification_report(y_test, (test_prob>0.5).astype(int)))

    # ROC 绘图
    fpr, tpr, _ = roc_curve(y_test, test_prob)
    plt.figure(); plt.plot(fpr, tpr, color='orange', label=f"AUC={auc:.3f}")
    plt.plot([0,1],[0,1],'--', color='purple'); plt.legend(); plt.title('FRI-SEC ROC')
    os.makedirs('outputs', exist_ok=True)
    plt.savefig('outputs/roc_friSec.png', dpi=300)
    plt.close()

    # 保存融合器
    joblib.dump(meta, 'outputs/friSec_stack.pkl')
    print('融合模型已保存 outputs/friSec_stack.pkl')

if __name__ == '__main__':
    main()