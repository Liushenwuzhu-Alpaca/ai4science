import pandas as pd
import numpy as np
from numpy.typing import NDArray as ND
import torch
from torch.utils import data
from torch import nn


def fit(x: pd.DataFrame, y: ND, device, mode: str):
    """
    Coefficient fitting.

    mode='analyze': single-feature analytical solving
    mode='neural': single-feature neural network
    mode='multi_analyze': multi-feature analytical solving (top-k SIS features combined)
    """
    if mode == "multi_analyze":
        return _fit_multi_analyze(x, y, device)

    X = torch.tensor(x.to_numpy(), device=device)
    y = torch.tensor(y, device=device)

    if len(X.shape) == 1:
        X = X.reshape(-1, 1)
    if len(y.shape) == 1:
        y = y.reshape(-1, 1)

    r2_out = [None] * (X.shape[1])
    p_out = [None] * (X.shape[1])
    loss_out = [None] * (X.shape[1])

    for i in range(X.shape[1]):
        if mode == "analyze":
            r2, p, loss = analytical_solving(X[:, i], y[:])
        else:
            r2, p, loss = net_solving(
                X[:, i], y[:], num_epochs=3000, batch_size=400, lr=0.1
            )

        r2_out[i] = r2
        p_out[i] = p
        loss_out[i] = loss

    return r2_out, p_out, loss_out


def _fit_multi_analyze(x: pd.DataFrame, y: ND, device):
    """
    Multi-feature analytical solving: combine top-k SIS features
    and fit y = c1*f1 + c2*f2 + ... + c_k*f_k + b

    Try different k values and return both single-feature and multi-feature results.
    """
    X_np = x.to_numpy()
    y_np = y.flatten()

    n_features = X_np.shape[1]

    # Single-feature results (for compatibility with sort_result)
    X_single = torch.tensor(X_np, device=device)
    y_single = torch.tensor(y_np, device=device).reshape(-1, 1)

    r2_out = []
    p_out = []
    loss_out = []

    for i in range(n_features):
        r2, p, loss = analytical_solving(X_single[:, i], y_single[:])
        r2_out.append(r2)
        p_out.append(p)
        loss_out.append(loss)

    # Multi-feature results for different k values
    multi_results = {}
    for k in range(2, min(n_features, 11)):
        X_k = X_np[:, :k]
        ones = np.ones((X_k.shape[0], 1))
        X_aug = np.hstack((X_k, ones))

        X_T_X = X_aug.T @ X_aug
        lambda_reg = 1e-6
        X_T_X_reg = X_T_X + lambda_reg * np.eye(X_T_X.shape[0])
        X_T_y = X_aug.T @ y_np

        try:
            p = np.linalg.solve(X_T_X_reg, X_T_y)
        except np.linalg.LinAlgError:
            continue

        y_pred = X_aug @ p
        ss_total = np.sum((y_np - y_np.mean()) ** 2)
        ss_residual = np.sum((y_np - y_pred) ** 2)
        r2 = float(1 - ss_residual / ss_total)
        mse_loss = float(np.mean((y_np - y_pred) ** 2) / 2)

        multi_results[k] = {
            "r2": r2,
            "coefs": p.tolist(),
            "loss": mse_loss,
        }

    if multi_results:
        best_k = max(multi_results, key=lambda k: multi_results[k]["r2"])
        print(
            f"\n  [Multi-feature] Best k={best_k}, R2={multi_results[best_k]['r2']:.4f}"
        )
        for k, v in sorted(multi_results.items()):
            print(f"    k={k}: R2={v['r2']:.4f}")

        # Append multi-feature results as extra entries
        for k, v in sorted(multi_results.items()):
            r2_out.append(v["r2"])
            p_out.append(v["coefs"])
            loss_out.append(v["loss"])

    return r2_out, p_out, loss_out


def get_loss(y_true, y_pred):
    return float(torch.mean((y_true - y_pred) ** 2) / 2)


def get_r2(y_true, y_pred):
    y_true_mean = torch.mean(y_true)
    ss_total = torch.sum((y_true - y_true_mean) ** 2)
    ss_residual = torch.sum((y_true - y_pred) ** 2)
    return float(1 - (ss_residual / ss_total))


def analytical_solving(X: torch.tensor, y: torch.tensor, lambda_reg=1e-6):
    if len(X.shape) == 1:
        X = X.reshape(-1, 1)
    if len(y.shape) == 1:
        y = y.reshape(-1, 1)

    ones = torch.ones((X.shape[0], 1), device=X.device, dtype=X.dtype)
    X = torch.hstack((X, ones))

    X_T_X = X.T @ X
    X_T_X_reg = X_T_X + lambda_reg * torch.eye(
        X_T_X.shape[0], dtype=X.dtype, device=X.device
    )
    X_T_y = X.T @ y
    XTX_inv = torch.linalg.inv(X_T_X_reg)
    p = XTX_inv @ X_T_y

    r2 = get_r2(y, X @ p)
    loss = get_loss(y, X @ p)

    p = p.flatten().tolist()
    return r2, p, loss


def net_solving(
    X: torch.tensor, y: torch.tensor, num_epochs=40, batch_size=100, lr=0.1
):
    def load_array(data_arrays, batch_size, is_train=False):
        dataset = data.TensorDataset(*data_arrays)
        return data.DataLoader(dataset, batch_size, shuffle=is_train)

    if len(X.shape) == 1:
        X = X.reshape(-1, 1)
    if len(y.shape) == 1:
        y = y.reshape(-1, 1)

    features = X.float()
    labels = y.float()
    data_iter = load_array((features, labels), batch_size)
    net = nn.Sequential(nn.Linear(1, 1)).to(X.device)
    net[0].weight.data.normal_(0, 0.01)
    net[0].bias.data.fill_(0)

    loss = nn.MSELoss()
    trainer = torch.optim.SGD(net.parameters(), lr=lr)

    for epoch in range(num_epochs):
        for X_iter, y_iter in data_iter:
            l = loss(net(X_iter), y_iter)
            trainer.zero_grad()
            l.backward()
            trainer.step()

    p = np.array([])
    for w in net[0].weight.data.cpu().numpy():
        p = np.append(p, w)
    p = np.append(p, net[0].bias.data.cpu().numpy()[0])
    p = p.reshape(-1, 1)

    X_cpu = X.cpu().numpy()
    y_cpu = y.cpu().numpy()
    X_cpu = np.hstack((X_cpu, np.ones((X_cpu.shape[0], 1))))
    r2 = get_r2(torch.tensor(y_cpu), torch.tensor(X_cpu @ p))

    p = [item for sublist in p for item in sublist]
    return r2, p, float(loss(net(features), labels).detach())
