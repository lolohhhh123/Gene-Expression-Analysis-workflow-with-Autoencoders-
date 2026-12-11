# -*- coding: utf-8 -*-
"""
daelin_core.py — 重跑用的最小、可控实现（供 02/03/04 复用）。

与旧代码的区别（都是为了回应审稿人）：
  1. 预处理统一：自动判断尺度 -> log2 -> 按基因 z-score；不再有"有的线性、有的 log2"。
  2. 基因筛选确定化：超过 max_genes 时按**方差**取 top-N（旧代码是 np.random.choice 且无种子）。
  3. 所有随机性显式受 seed 控制（torch / numpy / 数据划分）。
  4. 模型组件可开关（use_film / use_cls / use_l1 / decoder=linear|mlp），便于 2×2 消融。
  5. 每次运行把参数写进 args.json，便于复现。
"""
import json
import math
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.ensemble import RandomForestClassifier
from torch.utils.data import DataLoader, TensorDataset

CORE_VERSION = '2026-12-04b'


def require(version=CORE_VERSION):
    """调用方自检：防止脚本与 core 版本不一致时出现莫名其妙的 AttributeError。"""
    if CORE_VERSION != version:
        raise SystemExit(
            'daelin_core.py 版本不匹配：需要 %s，当前 %s。\n'
            '请把本地 server/DAE_Lin_revision/ 整个目录重新同步到服务器。'
            % (version, CORE_VERSION))


CTRL_KW = ['control', 'ctrl', 'wt', 'wild', 'normal', 'healthy', 'young',
           'non-demented', 'nondemented', 'nci']
CASE_KW = ['ad', 'alzheimer', 'tg', '3xtg', 'app', 'ps1', 'mutant', 'disease', 'old', 'patient']
LABEL_COLS = ['label', 'labels', 'group', 'y', 'class', 'condition', 'diagnosis', 'status']


# --------------------------------------------------------------------- io
def _label_from_name(name):
    s = str(name).lower()
    if any(k in s for k in CTRL_KW):
        return 0
    if any(k in s for k in CASE_KW):
        return 1
    return None


def load_matrix(path):
    """返回 (X: samples x genes float32, y: int, genes: list[str], info: dict)"""
    if path.lower().endswith(('.xlsx', '.xls')):
        df = pd.read_excel(path, index_col=0)
    else:
        df = pd.read_csv(path, index_col=0)
    df = df.replace(r'^\s*$', np.nan, regex=True)

    info = {'file': os.path.basename(path)}

    # 显式 label 列
    y = None
    for c in list(df.columns):
        if str(c).strip().lower() in LABEL_COLS:
            v = pd.to_numeric(df[c], errors='coerce')
            if v.notna().mean() > 0.9 and set(np.unique(v.dropna())) <= {0, 1}:
                y = v.fillna(0).astype(int).to_numpy()
                df = df.drop(columns=[c])
                info['label_source'] = 'column:' + str(c)
                break
    # 索引是 0/1
    if y is None:
        idx = pd.to_numeric(pd.Series(df.index.astype(str)), errors='coerce')
        if idx.notna().mean() > 0.95 and set(np.unique(idx.dropna())) <= {0, 1}:
            y = idx.astype(int).to_numpy()
            info['label_source'] = 'index'
    # 方向：行是基因则转置
    if df.shape[0] > df.shape[1] * 2:
        df = df.T
        info['transposed'] = True
    # 样本名解析
    if y is None:
        names = [str(s) for s in df.index]
        labels = [_label_from_name(s) for s in names]
        n_unknown = sum(1 for v in labels if v is None)
        y = np.array([v if v is not None else 0 for v in labels])
        info['label_source'] = 'name'
        info['n_unparsed_names'] = n_unknown

    df = df.loc[:, ~df.columns.duplicated()]
    genes = [str(c).upper() for c in df.columns]
    X = df.apply(pd.to_numeric, errors='coerce').fillna(0).to_numpy(dtype=np.float32)
    info.update(n_samples=int(X.shape[0]), n_genes=int(X.shape[1]),
                n_case=int((y == 1).sum()), n_control=int((y == 0).sum()))
    return X, y.astype(int), genes, info


def preprocess(X, max_genes=20000, log_auto=True, verbose=False):
    """log2（自动判断）+ 方差筛选（确定化）+ 按基因 z-score。"""
    X = np.asarray(X, dtype=np.float32)
    log_applied = False
    if log_auto and X.max() > 100:          # 线性强度 -> log2
        mn = X.min()
        if mn < 0:
            X = X - mn
        X = np.log2(X + 1.0)
        log_applied = True
    if max_genes and X.shape[1] > max_genes:
        var = X.var(axis=0)
        idx = np.argsort(-var)[:max_genes]   # 方差 top-N，确定化
        X = X[:, idx]
        keep = idx
    else:
        keep = np.arange(X.shape[1])
    mu = X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, keepdims=True)
    sd[sd == 0] = 1.0
    Xz = (X - mu) / sd
    return Xz.astype(np.float32), keep, log_applied


# --------------------------------------------------------------------- model
class FiLMGen(nn.Module):
    """根据 one-hot 条件生成每层 hidden 的 (gamma, beta)。"""

    def __init__(self, cond_dim, hidden_dims, film_hidden=32):
        super().__init__()
        self.hidden_dims = list(hidden_dims)
        self.net = nn.Sequential(
            nn.Linear(cond_dim, film_hidden), nn.ReLU(),
            nn.Linear(film_hidden, 2 * sum(self.hidden_dims)))
        last = 0
        for h in self.hidden_dims:
            self.net[-1].weight.data[last:last + h] *= 0.0
            last += h

    def forward(self, cond):
        out = self.net(cond)
        params, start = [], 0
        for h in self.hidden_dims:
            gamma = 1.0 + out[:, start:start + h]
            beta = out[:, start + h:start + 2 * h]
            params.append((gamma, beta))
            start += 2 * h
        return params


class DAE(nn.Module):
    def __init__(self, input_dim, latent_dim=32, hidden_dims=(128, 64),
                 use_film=True, cond_dim=2, dropout=0.2, decoder='linear',
                 decoder_hidden=(64, 128)):
        super().__init__()
        self.use_film = use_film
        self.encoder = nn.ModuleList()
        prev = input_dim
        for h in hidden_dims:
            self.encoder.append(nn.Sequential(
                nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)))
            prev = h
        self.to_latent = nn.Linear(prev, latent_dim)
        self.film = FiLMGen(cond_dim, hidden_dims) if use_film else None
        self.decoder_kind = decoder
        if decoder == 'linear':
            self.decoder = nn.Linear(latent_dim, input_dim, bias=False)
        else:
            layers, prev = [], latent_dim
            for h in decoder_hidden:
                layers += [nn.Linear(prev, h), nn.ReLU()]
                prev = h
            layers.append(nn.Linear(prev, input_dim))
            self.decoder = nn.Sequential(*layers)
        self.classifier = nn.Linear(latent_dim, 1)

    def encode(self, x, cond):
        h = x
        params = self.film(cond) if self.use_film else None
        for i, block in enumerate(self.encoder):
            h = block(h)
            if params is not None:
                gamma, beta = params[i]
                h = gamma * h + beta
        return self.to_latent(h)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x, cond):
        z = self.encode(x, cond)
        return self.decode(z), self.classifier(z).squeeze(-1), z


def decoder_weight(model):
    """线性解码器的 W（genes x latent）；非线性解码器返回 None。"""
    if model.decoder_kind == 'linear':
        return model.decoder.weight
    return None


# --------------------------------------------------------------------- train
def suggest_latent(n_samples, cap=32, per=5, floor=2):
    """按样本量给潜维：n=28 -> 5；n=100 -> 20；n>=160 -> cap。

    旧代码用 min(32, S-1)，对 n=28 会给出 27 维——足以把 2 个组的标签直接编码进 latent。
    """
    return int(max(floor, min(cap, n_samples // per)))


def train(model, X, y, device, epochs=None, lr=1e-3, alpha=1.0, beta=1e-4,
          patience=15, batch_size=None, seed=42, verbose=False,
          budget_steps=3000, max_epochs=2000, min_epochs=20, split=None):
    """按**梯度步数**给预算，而不是固定 epoch 数。

    小样本数据集（n=28）在原设置下每个 epoch 只有 1 个 batch，200 epoch 仅 200 步；
    这里改成 batch 自适应 + 预算按步数计，保证每个数据集至少走 budget_steps 步。
    """
    n = len(X)
    if split is not None:
        tr, va = np.asarray(split[0], dtype=int), np.asarray(split[1], dtype=int)
    else:
        n_val = max(1, int(0.2 * n))
        rng = np.random.RandomState(seed)
        idx = rng.permutation(n)
        tr, va = idx[n_val:], idx[:n_val]

    n_train = len(tr)
    if batch_size is None:
        batch_size = int(min(32, max(4, n_train // 2)))
    steps_per_epoch = max(1, int(np.ceil(n_train / batch_size)))
    # 早停也按步数：小数据集每个 epoch 只有 1–2 步，15 epoch 的耐心太短
    patience = int(max(patience, np.ceil(500.0 / steps_per_epoch)))
    cap_by_budget = int(min(max_epochs, max(min_epochs, np.ceil(budget_steps / steps_per_epoch))))
    epochs = cap_by_budget if epochs is None else int(min(int(epochs), cap_by_budget))

    def loader(ix, shuffle, drop_last=False):
        ds = TensorDataset(torch.from_numpy(X[ix]),
                           torch.from_numpy(np.asarray(y[ix], dtype=np.float32)))
        return DataLoader(ds, batch_size=min(batch_size, len(ix)), shuffle=shuffle,
                          drop_last=drop_last)

    # BatchNorm1d 在训练模式下要求每个 batch >1 个样本。
    # 小数据集常出现 n_train = k*bs + 1 的情况（如 25 = 12+12+1），丢掉最后那个单样本 batch。
    tr_drop = bool(n_train > batch_size and (n_train % batch_size) == 1)
    tl, vl = loader(tr, True, drop_last=tr_drop), loader(va, False)
    opt = optim.Adam(model.parameters(), lr=lr)
    mse = nn.MSELoss()
    bce = nn.BCEWithLogitsLoss()
    best, best_state, wait = float('inf'), None, 0
    total_steps = 0

    for ep in range(epochs):
        model.train()
        for bx, by in tl:
            bx, by = bx.to(device), by.to(device)
            cond = torch.nn.functional.one_hot(by.long(), 2).float()
            opt.zero_grad()
            recon, logits, _ = model(bx, cond)
            loss = mse(recon, bx) + alpha * bce(logits, by)
            W = decoder_weight(model)
            if W is not None and beta > 0:
                loss = loss + beta * torch.abs(W).sum()
            loss.backward()
            opt.step()
            total_steps += 1

        model.eval()
        v = 0.0
        with torch.no_grad():
            for bx, by in vl:
                bx, by = bx.to(device), by.to(device)
                cond = torch.nn.functional.one_hot(by.long(), 2).float()
                recon, logits, _ = model(bx, cond)
                loss = mse(recon, bx) + alpha * bce(logits, by)
                W = decoder_weight(model)
                if W is not None and beta > 0:
                    loss = loss + beta * torch.abs(W).sum()
                v += loss.item()
        v /= max(1, len(vl))
        if verbose and (ep + 1) % 50 == 0:
            print('    epoch %4d  steps=%5d  val=%.5f' % (ep + 1, total_steps, v))
        if v < best - 1e-6:
            best, best_state, wait = v, {k: t.detach().clone() for k, t in model.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best, dict(epochs_run=ep + 1, steps=total_steps,
                             batch_size=batch_size, steps_per_epoch=steps_per_epoch,
                             drop_last=tr_drop)


def recon_mse(model, X, y, device):
    """in-sample 重建 MSE（z 分数单位，1.0 = 与预测均值同水平）。"""
    model.eval()
    with torch.no_grad():
        cond = torch.nn.functional.one_hot(torch.from_numpy(y).long(), 2).float().to(device)
        xb = torch.from_numpy(X).to(device)
        recon, _, _ = model(xb, cond)
        return float(torch.mean((recon - xb) ** 2).item())


def importance(model, X, y, device, rf_trees=100, seed=42):
    """|W| 按 RF 潜在重要性加权求和；非线性解码器用第一层权重的代理。"""
    model.eval()
    with torch.no_grad():
        cond = torch.nn.functional.one_hot(torch.from_numpy(y).long(), 2).float().to(device)
        Z = model.encode(torch.from_numpy(X).to(device), cond).cpu().numpy()
    rf = RandomForestClassifier(n_estimators=rf_trees, random_state=seed, n_jobs=-1)
    rf.fit(Z, y)
    imp = rf.feature_importances_
    W = decoder_weight(model)
    if W is None:
        # 非线性解码器没有基因×潜维的权重矩阵。用"编码器第一层输入权重的范数"
        # 作为基因相关度代理：||W1[:, g]||_2，维度 = 输入基因数。
        W1 = model.encoder[0][0].weight.detach().cpu().numpy()   # (hidden, input)
        out = np.sqrt((W1 ** 2).sum(axis=0))
    else:
        W = W.detach().cpu().numpy()
        out = (np.abs(W) * imp[None, :]).sum(axis=1)
    n_in = int(model.encoder[0][0].in_features)
    if out.shape[0] != n_in:
        raise RuntimeError('importance 维度 %d 与输入基因数 %d 不一致'
                           % (out.shape[0], n_in))
    return out


def compute_cls(model, X, y, device):
    model.eval()
    with torch.no_grad():
        cond = torch.nn.functional.one_hot(torch.from_numpy(y).long(), 2).float().to(device)
        Z = model.encode(torch.from_numpy(X).to(device), cond).cpu().numpy()
    dz = Z[y == 1].mean(0) - Z[y == 0].mean(0)
    W = decoder_weight(model)
    if W is None:
        return None
    return W.detach().cpu().numpy() @ dz


# --------------------------------------------------------------------- ranking
def aggregate(per_dataset_importance, min_datasets=1):
    """ln(importance) -> 每数据集 z -> 跨数据集平均（记录覆盖度）。"""
    zs = {}
    for ds, d in per_dataset_importance.items():
        genes = list(d.keys())
        v = np.array([d[g] for g in genes], dtype=float)
        pos = v[v > 0]
        off = pos.min() * 0.01 if len(pos) else 1e-6
        lg = np.log(v + off)
        sd = lg.std() if lg.std() > 0 else 1.0
        zs[ds] = dict(zip(genes, (lg - lg.mean()) / sd))
    allg = set()
    for d in zs.values():
        allg |= set(d)
    out = []
    for g in allg:
        v = [d[g] for d in zs.values() if g in d]
        if len(v) < min_datasets:
            continue
        out.append((g, float(np.mean(v)), len(v)))
    out.sort(key=lambda x: -x[1])
    return out


def mean_pairwise_jaccard(per_dataset_rankings, k):
    """论文口径：同一方法下，不同数据集的 top-K 两两 Jaccard 的均值。

    per_dataset_rankings: {dataset: [gene1, gene2, ...]}（已按重要性降序）
    """
    import itertools
    lists = [set(r[:k]) for r in per_dataset_rankings.values() if len(r) >= k]
    if len(lists) < 2:
        return float('nan')
    vals = []
    for a, b in itertools.combinations(lists, 2):
        u = len(a | b)
        vals.append(len(a & b) / u if u else 0.0)
    return float(np.mean(vals))


def jaccard_topk(rank_a, rank_b, k):
    a, b = set(rank_a[:k]), set(rank_b[:k])
    return len(a & b) / max(1, len(a | b))


def spearman(a, b):
    from scipy.stats import spearmanr
    r, _ = spearmanr(a, b)
    return float(r)


def save_json(path, obj):
    with open(path, 'w', encoding='utf-8') as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2, default=str)
