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
import os, time, random, warnings, argparse, joblib, sys, logging
from pathlib import Path
from typing import List, Tuple
from datetime import datetime
import numpy as np
import pandas as pd
import torch, torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, accuracy_score, f1_score,
                             recall_score, roc_curve, classification_report)
import matplotlib.pyplot as plt
# 中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

warnings.filterwarnings("ignore")
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if DEVICE.type == 'cuda': torch.backends.cudnn.benchmark = True
SEED = 114514
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

# ---------- 日志记录和时间戳函数 ----------
def setup_logging(log_file='firSec_train_log.txt'):
    """设置日志记录"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler(sys.stdout)
        ]
    )
    return logging.getLogger(__name__)

def log_command_and_args(logger, args):
    """记录执行命令和参数"""
    command = ' '.join(sys.argv)
    logger.info(f"执行命令: {command}")
    logger.info(f"参数配置: {vars(args)}")

def get_timestamp():
    """生成时间戳字符串"""
    return datetime.now().strftime("%Y%m%d_%H%M%S")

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

def sliding_window(X_full: np.ndarray, y_full: np.ndarray, seq_len: int):
    """基于特征与标签构造滑窗：显式排除时间列，标签取窗口末端。"""
    X, y = [], []
    for i in range(len(y_full) - seq_len):
        X.append(X_full[i:i+seq_len])
        y.append(y_full[i+seq_len])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)

def _is_time_col(name: str) -> bool:
    s = str(name).strip().lower().replace('_', ' ').replace('-', ' ')
    return s in ('time stamp', 'timestamp', 'time step', 'timestep')

def load_csv(fp: str, seq_len: int) -> Tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(fp)
    # 自动识别标签列（兼容 'Machine failure' / 'machine_failure' / 'label'）
    if 'Machine failure' in df.columns:
        label_col = 'Machine failure'
    elif 'machine_failure' in df.columns:
        label_col = 'machine_failure'
    elif 'label' in df.columns:
        label_col = 'label'
    else:
        label_col = df.columns[-1]
    # 按时间列排序（若存在）
    time_cols = [c for c in df.columns if _is_time_col(c)]
    if time_cols:
        df = df.sort_values(by=time_cols[0])
    # 显式排除时间列
    feature_cols = [c for c in df.columns if c != label_col and not _is_time_col(c)]
    X_full = df[feature_cols].values.astype(np.float32)
    y_full = df[label_col].values.astype(np.float32)
    X, y = sliding_window(X_full, y_full, seq_len)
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

def build_loaders(X, y, idx, batch, scaler: StandardScaler=None, shuffle=False, num_workers=0, pin_memory=False, persistent_workers=False):
    X_sel, y_sel = X[idx], y[idx]
    B, T, F = X_sel.shape
    # 如果提供的 scaler 特征数与当前不一致，重新拟合
    if scaler is not None and getattr(scaler, 'n_features_in_', F) == F:
        X_sel = scaler.transform(X_sel.reshape(-1, F)).reshape(B, T, F)
    else:
        tmp_scaler = StandardScaler().fit(X_sel.reshape(-1, F))
        X_sel = tmp_scaler.transform(X_sel.reshape(-1, F)).reshape(B, T, F)
    ds = TensorDataset(torch.tensor(X_sel), torch.tensor(y_sel))
    return DataLoader(
        ds,
        batch_size=batch,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers if num_workers > 0 else False,
    )

def train_one(model: nn.Module, loader: DataLoader, opt, criterion, epochs=10, amp=False):
    model.train()
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    for _ in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE, non_blocking=True), yb.to(DEVICE, non_blocking=True)
            opt.zero_grad()
            with torch.cuda.amp.autocast(enabled=amp):
                out = model(xb)
                if out.ndim > 1:
                    out = out.mean(dim=tuple(range(1, out.ndim)))  # 全局平均到 [B]
                loss = criterion(out, yb)
            if amp:
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            else:
                loss.backward(); opt.step()

@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, amp=False):
    model.eval(); preds=[]
    for batch in loader:
        xb = batch[0].to(DEVICE, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=amp):
            out = torch.sigmoid(model(xb))
            if out.ndim > 1:
                out = out.mean(dim=tuple(range(1, out.ndim)))
        preds.append(out.cpu().numpy())
    return np.concatenate(preds)

# ---------- 主流程 ----------

def main():
    # 若存在最佳参数文件，作为默认值读取
    best_defaults = {
        'seq_len': 48,
        'batch': 32,
        'lr': 1e-5,
        'keep_ratio': 0.7
    }
    try:
        with open('outputs2/friSec_best_params.json', 'r', encoding='utf-8') as f:
            bp = json.load(f)
            best_defaults['seq_len'] = int(bp.get('seq_len', best_defaults['seq_len']))
            best_defaults['batch'] = int(bp.get('batch_size', best_defaults['batch']))
            best_defaults['lr'] = float(bp.get('learning_rate', best_defaults['lr']))
            best_defaults['keep_ratio'] = float(bp.get('keep_ratio', best_defaults['keep_ratio']))
    except Exception:
        pass

    parser = argparse.ArgumentParser()
    parser.add_argument('--train_csv', type=str, default='outputs_baseline/train_lstm.csv')
    parser.add_argument('--test_csv', type=str, default='outputs_baseline/test_lstm.csv')
    parser.add_argument('--seq_len', type=int, default=best_defaults['seq_len'])
    parser.add_argument('--batch', type=int, default=best_defaults['batch'])
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--lr', type=float, default=best_defaults['lr'])
    parser.add_argument('--keep_ratio', type=float, default=best_defaults['keep_ratio'], help='随机特征保留比例')
    parser.add_argument('--amp', action='store_true', help='启用混合精度（需CUDA）')
    # 新增：LSTM 与 PatchTST 超参数
    parser.add_argument('--lstm_hidden_size', type=int, default=32, help='LSTM隐藏层维度')
    parser.add_argument('--lstm_num_layers', type=int, default=2, help='LSTM层数')
    parser.add_argument('--lstm_dropout', type=float, default=0.3, help='LSTM Dropout')
    parser.add_argument('--patch_size', type=int, default=4, help='PatchTST补丁长度')
    parser.add_argument('--patch_d_model', type=int, default=64, help='PatchTST模型维度(d_model)')
    parser.add_argument('--num_workers', type=int, default=2, help='DataLoader 子进程数')
    parser.add_argument('--pin_memory', action='store_true', help='DataLoader pin_memory')
    parser.add_argument('--persistent_workers', action='store_true', help='DataLoader persistent_workers')
    args = parser.parse_args()

    # 初始化日志记录
    logger = setup_logging('firSec_train_log.txt')
    log_command_and_args(logger, args)
    
    logger.info("开始FirSec模型训练...")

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
        subset_msg = f"=== 子集 {s_idx+1}/{len(subsets)} 维度 {len(feat_idx)} ==="
        print(f"\n{subset_msg}")
        logger.info(subset_msg)
        X_sub = X_train[:,:,feat_idx]
        X_tst_sub = X_test[:,:,feat_idx]

        # 为 test 构建一次 loader（加速）
        test_loader_patch = DataLoader(
            TensorDataset(torch.tensor(X_tst_sub)),
            batch_size=args.batch,
            num_workers=args.num_workers,
            pin_memory=args.pin_memory,
            persistent_workers=args.persistent_workers if args.num_workers > 0 else False,
        )

        # 保存本子集两模型的 test 预测加权平均
        test_preds_patch = np.zeros(len(y_test))
        test_preds_lstm  = np.zeros(len(y_test))
        val_preds_patch  = np.zeros(len(y_train))
        val_preds_lstm   = np.zeros(len(y_train))

        for fold, (tr_idx, va_idx) in enumerate(time_series_kfold(n_samples, 5)):
            fold_msg = f" Fold {fold+1}/5"
            print(fold_msg)
            logger.info(fold_msg)
            # 针对当前折重新拟合 scaler，仅使用训练索引数据以避免特征数不匹配问题
            fold_scaler = StandardScaler().fit(X_sub[tr_idx].reshape(-1, len(feat_idx)))
            # loaders
            train_loader = build_loaders(
                X_sub, y_train, tr_idx, args.batch, fold_scaler, shuffle=True,
                num_workers=args.num_workers, pin_memory=args.pin_memory, persistent_workers=args.persistent_workers
            )
            val_loader   = build_loaders(
                X_sub, y_train, va_idx, args.batch, fold_scaler,
                num_workers=args.num_workers, pin_memory=args.pin_memory, persistent_workers=args.persistent_workers
            )
            # 针对测试集也应用同一 scaler
            X_tst_scaled = fold_scaler.transform(X_tst_sub.reshape(-1, len(feat_idx))).reshape(X_tst_sub.shape)
            test_loader_patch = DataLoader(
                TensorDataset(torch.tensor(X_tst_scaled)),
                batch_size=args.batch,
                num_workers=args.num_workers,
                pin_memory=args.pin_memory,
                persistent_workers=args.persistent_workers if args.num_workers > 0 else False,
            )
            # PatchTST
            p_model = PatchTST(len(feat_idx), patch_len=args.patch_size, d_model=args.patch_d_model).to(DEVICE)
            p_opt   = torch.optim.Adam(p_model.parameters(), lr=args.lr)
            train_one(p_model, train_loader, p_opt, criterion, args.epochs, amp=args.amp)
            val_preds_patch[va_idx] = predict(p_model, val_loader, amp=args.amp)
            test_preds_patch += predict(p_model, test_loader_patch, amp=args.amp)
            # BiLSTM
            in_dim = args.patch_d_model if hasattr(p_model, 'proj') else len(feat_idx)
            l_model = BiLSTM(in_dim=in_dim, hidden=args.lstm_hidden_size, layers=args.lstm_num_layers, dropout=args.lstm_dropout).to(DEVICE)
            # 使用 PatchTST 提取序列做为输入
            def extract_loader(loader):
                feats=[]; labels=[]
                for xb, yb in loader:
                    xb = xb.to(DEVICE, non_blocking=True)
                    with torch.no_grad():
                        with torch.cuda.amp.autocast(enabled=args.amp):
                            seq_feat = p_model(xb)
                    feats.append(seq_feat.detach().float().cpu()); labels.append(yb)
                Xnew = torch.cat(feats); ynew = torch.cat(labels)
                return DataLoader(
                    TensorDataset(Xnew, ynew),
                    batch_size=args.batch,
                    shuffle=loader is train_loader,
                    num_workers=args.num_workers,
                    pin_memory=args.pin_memory,
                    persistent_workers=args.persistent_workers if args.num_workers > 0 else False,
                )
            lstm_train = extract_loader(train_loader)
            lstm_val   = extract_loader(val_loader)
            lstm_opt   = torch.optim.Adam(l_model.parameters(), lr=args.lr)
            train_one(l_model, lstm_train, lstm_opt, criterion, args.epochs, amp=args.amp)
            val_preds_lstm[va_idx] = predict(l_model, lstm_val, amp=args.amp)
            # test loader for lstm
            feat_test = []
            for xb in test_loader_patch:
                xb = xb[0].to(DEVICE, non_blocking=True)
                with torch.no_grad():
                    with torch.cuda.amp.autocast(enabled=args.amp):
                        feat_test.append(p_model(xb).detach().float().cpu())
            lstm_test_loader = DataLoader(
                TensorDataset(torch.cat(feat_test)),
                batch_size=args.batch,
                num_workers=args.num_workers,
                pin_memory=args.pin_memory,
                persistent_workers=args.persistent_workers if args.num_workers > 0 else False,
            )
            test_preds_lstm += predict(l_model, lstm_test_loader, amp=args.amp)

        test_preds_patch /= 5; test_preds_lstm /=5
        level1_val.append(val_preds_patch); level1_val.append(val_preds_lstm)
        level1_test.append(test_preds_patch); level1_test.append(test_preds_lstm)

    level1_val  = np.vstack(level1_val).T  # shape (n_train, 6)
    level1_test = np.vstack(level1_test).T # shape (n_test, 6)

    # ---------- 第二层融合 ----------
    meta = LogisticRegression(max_iter=1000)
    meta.fit(level1_val, y_train)
    test_prob = meta.predict_proba(level1_test)[:,1]

    # 统一二值标签与评估，避免 sklearn 对多类/连续目标的误判
    y_true = (y_test > 0.5).astype(int)
    y_pred = (test_prob > 0.5).astype(int)
    auc = roc_auc_score(y_true, test_prob)
    acc = accuracy_score(y_true, y_pred)
    f1  = f1_score(y_true, y_pred, average='binary', pos_label=1, zero_division=0)
    rec = recall_score(y_true, y_pred, average='binary', pos_label=1, zero_division=0)
    
    result_msg = f"Stack 模型  Test AUC={auc:.3f}  ACC={acc:.3f}  F1={f1:.3f}  REC={rec:.3f}"
    print(f"\n{result_msg}")
    logger.info(result_msg)
    
    # 记录详细分类报告
    class_report = classification_report(y_true, y_pred, labels=[0,1], zero_division=0)
    print(class_report)
    logger.info(f"分类报告:\n{class_report}")

    # ROC 绘图（中文标题与轴标签）
    timestamp = get_timestamp()
    fpr, tpr, _ = roc_curve(y_test, test_prob)
    plt.figure(figsize=(7, 5))
    plt.plot(fpr, tpr, color='orange', label=f"ROC曲线 (AUC = {auc:.3f})")
    plt.plot([0,1],[0,1],'--', color='purple')
    plt.title('FriSec 模型 ROC曲线')
    plt.xlabel('假阳性率 (FPR)')
    plt.ylabel('真正率 (TPR)')
    plt.legend(loc='lower right')
    os.makedirs('outputs2', exist_ok=True)
    roc_file = f'outputs2/roc_friSec_{timestamp}.png'
    plt.savefig(roc_file, dpi=300)
    plt.close()
    logger.info(f"ROC曲线已保存: {roc_file}")

    # 保存融合器
    model_file = 'outputs2/friSec_stack.pkl'
    joblib.dump(meta, model_file)
    save_msg = f'融合模型已保存 {model_file}'
    print(save_msg)
    logger.info(save_msg)
    logger.info("FirSec模型训练完成!")

if __name__ == '__main__':
    main()

