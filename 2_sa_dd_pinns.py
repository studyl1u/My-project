import torch
import torch.nn as nn
import numpy as np
import math
import time
from scipy.stats import qmc
from pyDOE import lhs
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable

device = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.manual_seed(1234)
np.random.seed(1234)


# ==========================================
# 1. 局部子网络 (SubNet)
# ==========================================
class SubNet(nn.Module):
    def __init__(self, layers):
        super(SubNet, self).__init__()
        self.net = nn.Sequential()
        for i in range(len(layers) - 2):
            self.net.add_module(f"linear_{i}", nn.Linear(layers[i], layers[i + 1]))
            self.net.add_module(f"act_{i}", nn.Tanh())
            nn.init.xavier_normal_(self.net[-2].weight)
            nn.init.zeros_(self.net[-2].bias)

        self.net.add_module("out", nn.Linear(layers[-2], layers[-1]))
        nn.init.xavier_normal_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return self.net(x)


# ==========================================
# 2. 区域分解 PINN (2D FBPINN - 独立坐标轴划分)
# ==========================================
class FBPINN(nn.Module):
    def __init__(self, layers, x_bounds, y_bounds, overlap_width, tol=1e-3):
        super(FBPINN, self).__init__()
        self.overlap_width = overlap_width
        self.tol = tol
        self.global_lb, self.global_ub = -1.0, 1.0

        # 笛卡尔积生成二维子域
        self.subdomains = [(xb, yb) for xb in x_bounds for yb in y_bounds]
        self.n_subdomains = len(self.subdomains)
        self.subnets = nn.ModuleList([SubNet(layers) for _ in range(self.n_subdomains)])

    def get_window_1d(self, v, left, right):
        """
        一维窗函数，自动处理全域边界（当边界为 [-1, 1] 时不施加衰减）
        """
        t = math.log((1 - self.tol) / self.tol)
        w = self.overlap_width

        mu_min, sd_min = left + w / 2, w / (2 * t)
        mu_max, sd_max = right - w / 2, w / (2 * t)

        if abs(left - self.global_lb) < 1e-6:
            w_left = torch.ones_like(v)
        else:
            w_left = torch.sigmoid((v - mu_min) / sd_min)

        if abs(right - self.global_ub) < 1e-6:
            w_right = torch.ones_like(v)
        else:
            w_right = torch.sigmoid((mu_max - v) / sd_max)

        return w_left * w_right

    def forward(self, x, y):
        global_out = torch.zeros_like(x)

        for i, ((x_l, x_r), (y_l, y_r)) in enumerate(self.subdomains):
            # 1. 局部输入归一化
            x_c, x_hw = (x_r + x_l) / 2.0, (x_r - x_l) / 2.0
            y_c, y_hw = (y_r + y_l) / 2.0, (y_r - y_l) / 2.0

            norm_x = (x - x_c) / x_hw
            norm_y = (y - y_c) / y_hw

            # 2. 计算 2D 窗函数 (X方向 * Y方向)
            win_x = self.get_window_1d(x, x_l, x_r)
            win_y = self.get_window_1d(y, y_l, y_r)
            window = win_x * win_y

            # 3. 网络输出
            net_input = torch.cat([norm_x, norm_y], dim=1)
            local_out = self.subnets[i](net_input)

            # 4. 累加
            global_out = global_out + local_out * window

        # 5. 应用 2D 硬约束 (满足四个边界均为 0 的 Dirichlet 边界条件)
        u_ansatz = (1 - x ** 2) * (1 - y ** 2) * global_out
        return u_ansatz


# ==========================================
# 3. 二维 Poisson 物理残差模型
# ==========================================
def f_model(model, x, y):
    x.requires_grad_(True)
    y.requires_grad_(True)

    u = model(x, y)

    # 自动微分求一阶导数
    u_x = torch.autograd.grad(u, x, grad_outputs=torch.ones_like(u), create_graph=True)[0]
    u_y = torch.autograd.grad(u, y, grad_outputs=torch.ones_like(u), create_graph=True)[0]

    # 求二阶导数
    u_xx = torch.autograd.grad(u_x, x, grad_outputs=torch.ones_like(u_x), create_graph=True)[0]
    u_yy = torch.autograd.grad(u_y, y, grad_outputs=torch.ones_like(u_y), create_graph=True)[0]

    # 源项 q(x, y) = -2 * pi^2 * sin(pi*x) * sin(pi*y)
    pi = math.pi
    q = -2.0 * pi ** 2 * torch.sin(pi * x) * torch.sin(pi * y)

    # 2D Poisson PDE: U_xx + U_yy = q(x,y) -> U_xx + U_yy - q(x,y) = 0
    f = u_xx + u_yy - q

    # 缩放因子：缓解初始常数项带来的巨大均方误差 (2 * pi^2 约等于 19.7)
    scale_factor = 20.0
    return f / scale_factor


# ==========================================
# 4. 可视化函数
# ==========================================
def plot_results(model, x_raw, y_raw, Exact_u):
    model.eval()
    X, Y = np.meshgrid(x_raw.flatten(), y_raw.flatten())

    x_flat = torch.tensor(X.flatten()[:, None], dtype=torch.float32, device=device)
    y_flat = torch.tensor(Y.flatten()[:, None], dtype=torch.float32, device=device)

    with torch.no_grad():
        u_pred_flat = model(x_flat, y_flat)
        u_pred = u_pred_flat.cpu().numpy().reshape(X.shape)

    error_abs = np.abs(Exact_u - u_pred)
    l2_error = np.linalg.norm(Exact_u - u_pred, 2) / np.linalg.norm(Exact_u, 2)
    l1_error_abs = np.mean(np.abs(Exact_u - u_pred))
    l1_error_rel = np.sum(np.abs(Exact_u - u_pred)) / np.sum(np.abs(Exact_u))

    print(f"\n" + "=" * 30)
    print(f"Error Metrics Analysis:")
    print(f"L2 Relative Error: {l2_error:.4e}")
    print(f"L1 Absolute Error (MAE): {l1_error_abs:.4e}")
    print(f"L1 Relative Error (MAE): {l1_error_rel:.4e}")
    print("=" * 30 + "\n")

    fig = plt.figure(figsize=(18, 5))

    ax1 = fig.add_subplot(131)
    h1 = ax1.imshow(Exact_u, interpolation='nearest', cmap='rainbow',
                    extent=[-1, 1, -1, 1], origin='lower', aspect='auto')
    divider1 = make_axes_locatable(ax1)
    fig.colorbar(h1, cax=divider1.append_axes("right", size="5%", pad=0.05))
    ax1.set_title("Exact $u(x, y)$")
    ax1.set_xlabel("$x$")
    ax1.set_ylabel("$y$")

    ax2 = fig.add_subplot(132)
    h2 = ax2.imshow(u_pred, interpolation='nearest', cmap='rainbow',
                    extent=[-1, 1, -1, 1], origin='lower', aspect='auto')
    divider2 = make_axes_locatable(ax2)
    fig.colorbar(h2, cax=divider2.append_axes("right", size="5%", pad=0.05))
    ax2.set_title("SA-DD-PINNs Prediction")
    ax2.set_xlabel("$x$")
    ax2.set_ylabel("$y$")

    ax3 = fig.add_subplot(133)
    h3 = ax3.imshow(error_abs, interpolation='nearest', cmap='viridis',
                    extent=[-1, 1, -1, 1], origin='lower', aspect='auto')
    divider3 = make_axes_locatable(ax3)
    fig.colorbar(h3, cax=divider3.append_axes("right", size="5%", pad=0.05))
    ax3.set_title("Absolute Error")
    ax3.set_xlabel("$x$")
    ax3.set_ylabel("$y$")

    plt.tight_layout()
    plt.show()


def plot_loss_history(loss_history):
    plt.figure(figsize=(8, 5))
    plt.semilogy(loss_history, label='Total Loss', color='blue')
    plt.title('SA-DD-PINNs Training Loss History')
    plt.xlabel('Epoch')
    plt.ylabel('Loss (Log Scale)')
    plt.grid(True, which="both", ls="-", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.show()


# ==========================================
# 5. 训练方法
# ==========================================
def lbfgs_training(model, max_iter_lbfgs, x_f, y_f,col_weights):
    print("Starting L-BFGS training...")
    col_weights.requires_grad = False
    start_time = time.time()
    optimizer_lbfgs = torch.optim.LBFGS(
        model.parameters(), lr=0.8, max_iter=max_iter_lbfgs, tolerance_grad=1e-14,
        tolerance_change=1e-14,
        history_size=50, line_search_fn="strong_wolfe"
    )
    lbfgs_iter = 0

    def closure():
        nonlocal lbfgs_iter, start_time
        optimizer_lbfgs.zero_grad()
        f_pred = f_model(model, x_f, y_f)
        loss = torch.mean(col_weights * f_pred ** 2)
        loss.backward()

        loss_history.append(loss.item())
        lbfgs_iter += 1
        if lbfgs_iter % 500 == 0:
            print(f"L-BFGS Iter: {lbfgs_iter}, Time: {time.time() - start_time:6.2f}s, Loss: {loss.item():.5e}")
            start_time = time.time()
        return loss

    optimizer_lbfgs.step(closure)


def adam_training(model, col_weights, x_f, y_f, adam_epoch, lr):
    optimizer_adam = torch.optim.Adam(model.parameters(), lr=lr)
    optimizer_cw = torch.optim.Adam([col_weights], lr=0.005)

    print("Starting Adam training...")
    start_time = time.time()
    model.train()

    for epoch in range(adam_epoch):
        optimizer_adam.zero_grad()
        optimizer_cw.zero_grad()

        f_pred = f_model(model, x_f, y_f)
        loss = torch.mean(col_weights * f_pred ** 2)
        loss.backward()

        # 梯度裁剪防止权重爆炸
        torch.nn.utils.clip_grad_norm_([col_weights], max_norm=1.0)
        col_weights.grad *= -1  # 对抗训练：最大化权重的 loss
        optimizer_adam.step()
        optimizer_cw.step()

        # 强制限制权重范围
        with torch.no_grad():
            col_weights.clamp_(0.1, 10.0)

        loss_history.append(loss.item())

        if (epoch + 1) % 1000 == 0:
            print(f"It: {epoch + 1}, Time: {time.time() - start_time:6.2f}s, Loss: {loss.item():.4e}")
            start_time = time.time()
    return col_weights


def RARD_training(model, epoch, N_candidates, N_add, col_weights, x_f, y_f):
    print(f"\n--- Starting RAR-D Training (k={k}, c={c}) ---")
    for ir in range(epoch):
        # 1. 域内随机生成候选点
        X_rand_np = lb + (ub - lb) * lhs(2, N_candidates)
        x_cand = torch.tensor(X_rand_np[:, 0:1], dtype=torch.float32).to(device)
        y_cand = torch.tensor(X_rand_np[:, 1:2], dtype=torch.float32).to(device)

        # 2. 计算残差值
        Y_torch = f_model(model, x_cand, y_cand)
        Y = Y_torch.cpu().detach().numpy()

        # 3. 计算采样概率
        mean_pow_Y = np.mean(np.power(Y, k))
        err_eq = np.power(Y, k) / mean_pow_Y + c
        p_normalized = (err_eq / np.sum(err_eq)).flatten()

        # 4. 根据概率采样
        idx_selected = np.random.choice(N_candidates, size=N_add, replace=False, p=p_normalized)
        x_selected = x_cand[idx_selected].detach()
        y_selected = y_cand[idx_selected].detach()

        # 5. 更新配置点集
        x_f = torch.cat([x_f, x_selected], dim=0)
        y_f = torch.cat([y_f, y_selected], dim=0)

        # 6. 更新并重新注册自适应权重
        with torch.no_grad():
            current_mean_weight = torch.mean(col_weights.data).item()
            new_weights_val = torch.ones((N_add, 1), device=device) * current_mean_weight
            updated_col_weights = torch.cat([col_weights.data, new_weights_val], dim=0)

        col_weights = nn.Parameter(updated_col_weights)

        # 重新传入自适应权重参数给 Adam 进行小周期微调
        col_weights = adam_training(model, col_weights, x_f, y_f, 1000, 0.001)

        print(f"RAR-D Iter {ir + 1}/{rard_epoch} | Total Points: {x_f.shape[0]}")

    print("RAR-D Training Completed.")
    return x_f, y_f, col_weights


# ==========================================
# 6. 主程序
# ==========================================
if __name__ == "__main__":
    # --- 1. 超参数 ---
    layer_sizes = [2, 32, 32, 32, 1]
    adam_epoch = 5000  # 由于问题简单，可适当减少 Adam 轮数
    max_iter_lbfgs = 10000

    N_f = 4000
    overlap = 0.4

    rard_epoch = 10
    N_add = 50
    N_rard_candidates = 5000

    # 仅在 x 方向分为两段，接口在 x = 0
    x_bounds = [
        (-1.0, -0.34 + overlap / 2),
        ( -0.34 - overlap / 2, 0.34 + overlap / 2),
        (0.34 - overlap / 2, 1.0)
    ]
    # y 方向不划分
    y_bounds = [
        (-1.0, 1.0),
    ]

    k, c = 2, 0
    loss_history = []

    # --- 2. 初始化 FBPINN ---
    model = FBPINN(layer_sizes, x_bounds, y_bounds, overlap).to(device)
    col_weights = nn.Parameter(torch.ones((N_f, 1), device=device))

    # --- 3. 生成初始配置点 ---
    lb = np.array([-1.0, -1.0])
    ub = np.array([1.0, 1.0])
    sampler = qmc.Halton(d=2, scramble=True)
    X_f_np = qmc.scale(sampler.random(n=N_f), lb, ub)

    x_f = torch.tensor(X_f_np[:, 0:1], dtype=torch.float32, device=device)
    y_f = torch.tensor(X_f_np[:, 1:2], dtype=torch.float32, device=device)

    # --- 4. 训练流程 ---
    print("\n--- Phase 1: Initial Adam Training ---")
    col_weights = adam_training(model, col_weights, x_f, y_f, adam_epoch, lr=0.001)

    print("\n--- Phase 2: RAR-D Adaptive Training ---")
    x_f, y_f, col_weights = RARD_training(model, rard_epoch, N_rard_candidates, N_add, col_weights, x_f, y_f)

    print("\n--- Phase 3: L-BFGS Fine-tuning ---")
    lbfgs_training(model, max_iter_lbfgs, x_f, y_f, col_weights)

    # --- 5. 评估与可视化 ---
    # 生成用于绘图和评估的网格点
    x_raw = np.linspace(-1, 1, 256)[:, None]
    y_raw = np.linspace(-1, 1, 256)[:, None]
    X_mesh, Y_mesh = np.meshgrid(x_raw.flatten(), y_raw.flatten())

    # 理论精确解 U(x, y) = sin(pi*x) * sin(pi*y)
    Exact_u = np.sin(np.pi * X_mesh) * np.sin(np.pi * Y_mesh)

    plot_loss_history(loss_history)
    plot_results(model, x_raw, y_raw, Exact_u)