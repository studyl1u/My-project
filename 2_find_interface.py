import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from pyDOE import lhs
import time
from scipy.stats import qmc

device = 'cuda' if torch.cuda.is_available() else 'cpu'
if device == 'cuda':
    torch.cuda.init()

torch.manual_seed(1234)
np.random.seed(1234)


class PINN(nn.Module):
    def __init__(self, layers):
        super(PINN, self).__init__()
        self.layers = nn.ModuleList([nn.Linear(layers[i], layers[i + 1]) for i in range(len(layers) - 1)])
        for layer in self.layers:
            nn.init.xavier_normal_(layer.weight)
            nn.init.zeros_(layer.bias)
        self.activation = nn.Tanh()

    def forward(self, x):
        x_coord = x[:, 0:1]
        y_coord = x[:, 1:2]

        out = x
        for i, layer in enumerate(self.layers):
            out = layer(out)
            if i < len(self.layers) - 1:
                out = self.activation(out)

        raw = out
        u = (1 - x_coord ** 2) * (1 - y_coord ** 2) * raw
        return u


def f_model(u_net, x, y):
    x.requires_grad_(True)
    y.requires_grad_(True)
    u = u_net(torch.cat([x, y], dim=1))
    u_g = torch.autograd.grad(u, [x, y], grad_outputs=torch.ones_like(u), create_graph=True)
    u_xx = torch.autograd.grad(u_g[0], x, grad_outputs=torch.ones_like(u_g[0]), create_graph=True)[0]
    u_yy = torch.autograd.grad(u_g[1], y, grad_outputs=torch.ones_like(u_g[1]), create_graph=True)[0]
    f_source = -2 * (np.pi ** 2) * torch.sin(np.pi * x) * torch.sin(np.pi * y)
    return u_xx + u_yy - f_source


def compute_loss(lbfgs=False):
    res = f_model(u_model, x_f, y_f)
    # mse_f = torch.mean(col_weights * torch.square(res))
    mse_f = torch.mean(torch.square(col_weights * res))
    if lbfgs:
        loss = mse_f
    else:
        loss = mse_f
    return loss, mse_f


def get_residual_abs(u_net, x_cand, y_cand):
    u_net.eval()
    x_cand.requires_grad_(True)
    y_cand.requires_grad_(True)
    f = f_model(u_net, x_cand, y_cand)
    return torch.abs(f).detach()


def adam_training(u_model, adam_epoch, lr):
    optimizer_adam = torch.optim.Adam(u_model.parameters(), lr=lr)
    print("Starting Adam training...")
    total_start_time = time.time()
    start_time = time.time()
    u_model.train()

    for epoch in range(adam_epoch):
        optimizer_adam.zero_grad()
        optimizer_col_weights.zero_grad()

        loss, mse_f = compute_loss()
        loss.backward()

        col_weights.grad *= -1
        optimizer_adam.step()
        optimizer_col_weights.step()

        loss_history.append(loss.item())

        if (epoch + 1) % 1000 == 0:
            elapsed = time.time() - start_time
            print(f"It: {epoch + 1}, Time: {elapsed:6.2f}s, Loss: {loss.item():.4e}, MSE_f: {mse_f.item():.4e}")
            start_time = time.time()

    total_elapsed = time.time() - total_start_time
    print(f"Training completed in {total_elapsed:6.2f}s")

def find_interface_points(x_collocation, weights, n_subdomains):

    # 1. 确保坐标是排序的，方便进行数值积分/累加
    sort_idx = np.argsort(x_collocation)
    x_sorted = x_collocation[sort_idx]
    w_sorted = weights[sort_idx]

    # 2. 计算累积权重函数 (类似于 CDF)
    # 我们使用累加来模拟积分 W(x) = ∫ weights dx
    cum_weights = np.cumsum(w_sorted)
    total_weight = cum_weights[-1]

    # 3. 确定每个子域应当分担的目标权重水平
    # 如果划分为 N 个域，则需要 N-1 个内部界面
    target_levels = np.linspace(0, total_weight, n_subdomains + 1)[1:-1]

    # 4. 通过线性插值寻找目标权重对应的 x 坐标
    # np.interp(x, xp, fp) 这里的 xp 是累积权重，fp 是坐标 x
    interface_points = np.interp(target_levels, cum_weights, x_sorted)

    return interface_points.tolist()

# --- Data Prep ---
N_f = 3000
adam_epoch = 6000

lb, ub = np.array([-1.0, -1.0]), np.array([1.0, 1.0])
# X_f_np = lb + (ub - lb) * lhs(2, N_f)
# x_f = torch.tensor(X_f_np[:, 0:1], dtype=torch.float32).to(device)
# y_f = torch.tensor(X_f_np[:, 1:2], dtype=torch.float32).to(device)
sampler = qmc.Halton(d=2, scramble=True, seed=1234)
sample1 = sampler.random(n=N_f)
X_f1_np = qmc.scale(sample1, lb, ub)
x_f = torch.tensor(X_f1_np[:, 0:1], dtype=torch.float32).to(device)
y_f = torch.tensor(X_f1_np[:, 1:2], dtype=torch.float32).to(device)
u_model = PINN([2, 32, 32, 32, 32, 1]).to(device)
col_weights = nn.Parameter(torch.ones((N_f, 1), device=device))

optimizer_col_weights = torch.optim.Adam([col_weights], lr=0.001)

# --- Loss Tracking Lists ---
loss_history = []
adam_training(u_model, adam_epoch, lr=0.001)


with torch.no_grad():
    # 移动到 CPU 并转为 numpy 一维数组
    real_weights = col_weights.detach().cpu().numpy().flatten()
    real_x_coords = x_f.detach().cpu().numpy().flatten()

# 2. 设置想要划分的子域数量
N_subdomains = 3

# 3. 使用真实的训练结果寻找界面
interfaces = find_interface_points(real_x_coords, real_weights, N_subdomains)

print(f"\n[结果] 基于训练权重的界面坐标: {interfaces}")

# 4. 验证负载均衡情况
bounds = [-1.0] + interfaces + [1.0]#    sampler = qmc.Halton(d=2, scramble=True, seed=1234)
for i in range(len(bounds)-1):#    sample1 = sampler.random(n=N_candidates)
    # 筛选出落在该子域内的点#    X_rand_np = qmc.scale(sample1, lb, ub)
    mask = (real_x_coords >= bounds[i]) & (real_x_coords <= bounds[i+1])#    x_cand = torch.tensor(X_rand_np[:, 0:1], dtype=torch.float32).to(device)
    sub_weight_sum = np.sum(real_weights[mask])#    t_cand = torch.tensor(X_rand_np[:, 1:2], dtype=torch.float32).to(device)
    print(f"子域 {i+1} [{bounds[i]:.4f}, {bounds[i+1]:.4f}] 的总权重: {sub_weight_sum:.4f}")#

import matplotlib.pyplot as plt

# 获取 y 坐标的真实值（用于二维绘图）
with torch.no_grad():
    real_y_coords = y_f.detach().cpu().numpy().flatten()


# --- 针对 2D 泊松方程的绘图代码 ---
def plot_2d_weight_distribution(x_coords, y_coords, weights, interfaces, bounds):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 10))

    # 1. 2D 权重散点图 (x-y 平面)，颜色映射代表权重大小
    sc = ax1.scatter(x_coords, y_coords, c=weights, cmap='viridis',
                     s=15, alpha=0.8, edgecolors='none')

    # 添加颜色条
    cbar = plt.colorbar(sc, ax=ax1)
    cbar.set_label('Collocation Weight Value', fontsize=12)

    # 在 2D 空间中标出分割界面 (垂直于 x 轴的线)
    for i, interface in enumerate(interfaces):
        ax1.axvline(x=interface, color='red', linestyle='--', linewidth=2,
                    label='Interface' if i == 0 else "")

    # 标出全局边界
    ax1.axvline(x=bounds[0], color='black', linestyle='-', linewidth=2, label='Domain Boundary')
    ax1.axvline(x=bounds[-1], color='black', linestyle='-', linewidth=2)

    ax1.set_title('2D Distribution of Collocation Weights (x-y plane)', fontsize=14)
    ax1.set_xlabel('x coordinate', fontsize=12)
    ax1.set_ylabel('y coordinate', fontsize=12)
    ax1.set_xlim([bounds[0] - 0.1, bounds[-1] + 0.1])
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.3)

    # 2. 沿 x 轴的累积权重分布图 (说明界面是如何计算的)
    sort_idx = np.argsort(x_coords)
    x_sorted = x_coords[sort_idx]
    w_sorted = weights[sort_idx]
    cum_weights = np.cumsum(w_sorted)

    ax2.plot(x_sorted, cum_weights, color='forestgreen', linewidth=2.5, label='Cumulative Weight (along x)')

    # 标出界面对应的垂直线
    for i, interface in enumerate(interfaces):
        ax2.axvline(x=interface, color='red', linestyle='--', linewidth=2)

    # 标出负载均衡对应的目标水平线
    total_weight = cum_weights[-1]
    n_subdomains = len(bounds) - 1
    target_levels = np.linspace(0, total_weight, n_subdomains + 1)

    for i, level in enumerate(target_levels[1:-1]):
        ax2.axhline(y=level, color='gray', linestyle=':', linewidth=2,
                    label='Target Equal Weight Levels' if i == 0 else "")

    ax2.set_title('Cumulative Weight Distribution & Subdomain Splitting (Projected on x-axis)', fontsize=14)
    ax2.set_xlabel('x coordinate', fontsize=12)
    ax2.set_ylabel('Cumulative Weight', fontsize=12)
    ax2.set_xlim([bounds[0] - 0.1, bounds[-1] + 0.1])
    ax2.legend(loc='lower right')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


# 调用绘图函数
print("正在生成二维权重分布与界面划分图...")
plot_2d_weight_distribution(real_x_coords, real_y_coords, real_weights, interfaces, bounds)