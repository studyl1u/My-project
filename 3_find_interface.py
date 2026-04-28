import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import time
from scipy.stats import qmc

device = 'cuda' if torch.cuda.is_available() else 'cpu'
if device == 'cuda':
    torch.cuda.init()

# 保证可重复性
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
        # 硬约束满足边界条件 u(-1,y)=u(1,y)=u(x,-1)=u(x,1)=0
        u = (1 - x_coord ** 2) * (1 - y_coord ** 2) * raw
        return u


def f_model(u_net, x, y):
    """计算 2D Helmholtz 方程的残差: U_xx + U_yy + k^2*U - q(x,y) = 0"""
    x.requires_grad_(True)
    y.requires_grad_(True)

    u = u_net(torch.cat([x, y], dim=1))

    # 求解一阶导
    u_g = torch.autograd.grad(u, [x, y], grad_outputs=torch.ones_like(u), create_graph=True)
    u_x, u_y = u_g[0], u_g[1]

    # 求解二阶导
    u_xx = torch.autograd.grad(u_x, x, grad_outputs=torch.ones_like(u_x), create_graph=True)[0]
    u_yy = torch.autograd.grad(u_y, y, grad_outputs=torch.ones_like(u_y), create_graph=True)[0]

    # k = 1
    # q(x,y) = (1 - 17*pi^2) * sin(pi*x) * sin(4*pi*y)
    q = (1 - 17 * (np.pi ** 2)) * torch.sin(np.pi * x) * torch.sin(4 * np.pi * y)

    f = u_xx + u_yy + u - q
    return f


def compute_loss():
    res = f_model(u_model, x_f, y_f)
    # 结合自适应权重的加权 MSE
    mse_f = torch.mean(torch.square(col_weights * res))
    loss = mse_f
    return loss, mse_f


def adam_training(u_model, adam_epoch, lr):
    optimizer_adam = torch.optim.Adam(u_model.parameters(), lr=lr)
    print("Starting Adam training for Helmholtz Equation...")
    start_time = time.time()
    u_model.train()

    for epoch in range(adam_epoch):
        optimizer_adam.zero_grad()
        optimizer_col_weights.zero_grad()

        loss, mse_f = compute_loss()
        loss.backward()

        # 对抗梯度：权重向着残差增大的方向优化
        col_weights.grad *= -1
        optimizer_adam.step()
        optimizer_col_weights.step()

        if (epoch + 1) % 1000 == 0:
            elapsed = time.time() - start_time
            print(f"It: {epoch + 1}, Time: {elapsed:6.2f}s, Loss: {loss.item():.4e}, MSE_f: {mse_f.item():.4e}")
            start_time = time.time()


# ----------------- 改进的层次划分算法 -----------------
def find_1d_interfaces(coords, weights, num_interfaces):
    """一维找界面的核心逻辑封装"""
    if num_interfaces == 0:
        return []
    sort_idx = np.argsort(coords)
    c_sorted, w_sorted = coords[sort_idx], weights[sort_idx]
    cum_weights = np.cumsum(w_sorted)

    targets = np.linspace(0, cum_weights[-1], num_interfaces + 2)[1:-1]
    interfaces = np.interp(targets, cum_weights, c_sorted)
    return interfaces.tolist()


def find_hierarchical_2d_interfaces(x, y, weights, nx_interfaces, ny_interfaces):
    """先切分 X，再在各个 X 子域内部独立切分 Y"""
    # 1. 寻找全局 X 界面
    x_interfaces = find_1d_interfaces(x, weights, nx_interfaces)
    x_bounds = [-1.0] + x_interfaces + [1.0]

    y_interfaces_list = []

    # 2. 在每个 X 子域内部，寻找局部的 Y 界面
    for i in range(len(x_bounds) - 1):
        mask = (x >= x_bounds[i]) & (x <= x_bounds[i + 1])
        y_sub = y[mask]
        w_sub = weights[mask]

        y_inter = find_1d_interfaces(y_sub, w_sub, ny_interfaces)
        y_interfaces_list.append(y_inter)

    return x_interfaces, y_interfaces_list, x_bounds


# --- Data Prep ---
N_f = 6000  # 稍微增加点数以更好捕捉 4pi 高频
adam_epoch = 6000

lb, ub = np.array([-1.0, -1.0]), np.array([1.0, 1.0])
sampler = qmc.Halton(d=2, scramble=True, seed=1234)
sample1 = sampler.random(n=N_f)
X_f1_np = qmc.scale(sample1, lb, ub)
x_f = torch.tensor(X_f1_np[:, 0:1], dtype=torch.float32).to(device)
y_f = torch.tensor(X_f1_np[:, 1:2], dtype=torch.float32).to(device)

u_model = PINN([2, 32, 32, 32, 32, 1]).to(device)  # 增加了一点网络宽度处理高频
col_weights = nn.Parameter(torch.ones((N_f, 1), device=device))
optimizer_col_weights = torch.optim.Adam([col_weights], lr=0.001)

# --- 执行训练 ---
adam_training(u_model, adam_epoch, lr=0.001)

# --- 提取权重进行子域划分 ---
with torch.no_grad():
    real_weights = col_weights.detach().cpu().numpy().flatten()
    real_x_coords = x_f.detach().cpu().numpy().flatten()
    real_y_coords = y_f.detach().cpu().numpy().flatten()

# x方向找 1 个界面，y方向找 3 个界面
nx_interfaces = 1
ny_interfaces = 3

x_interfaces, y_interfaces_list, x_bounds = find_hierarchical_2d_interfaces(
    real_x_coords, real_y_coords, real_weights, nx_interfaces, ny_interfaces
)

print(f"\n[X 轴界面]: {x_interfaces}")
for i, y_inter in enumerate(y_interfaces_list):
    print(f"[X 子域 {i + 1} 内的 Y 轴界面]: {y_inter}")


# ----------------- 绘图功能 -----------------
def plot_hierarchical_2d_splitting(x, y, weights, x_inter, y_inter_list, x_bnds):
    plt.figure(figsize=(10, 8))

    # 绘制权重散点热力图
    sc = plt.scatter(x, y, c=weights, cmap='jet', s=15, alpha=0.8, edgecolors='none')
    cbar = plt.colorbar(sc)
    cbar.set_label('Collocation Weights (Error Indicator)', fontsize=12)

    # 1. 画 X 轴界面 (全局实线)
    for xi in x_inter:
        plt.axvline(x=xi, color='white', linestyle='-', linewidth=3, label='Global X Interface')
        plt.axvline(x=xi, color='black', linestyle='--', linewidth=1.5)  # 给白线加个黑边更显眼

    # 2. 画 Y 轴界面 (局部线段)
    for i in range(len(x_bnds) - 1):
        x_min, x_max = x_bnds[i], x_bnds[i + 1]
        for y_line in y_inter_list[i]:
            # 仅在该 x 子域内绘制 y 分割线
            plt.hlines(y=y_line, xmin=x_min, xmax=x_max, color='red', linestyle='--',
                       linewidth=2, label='Local Y Interface' if (i == 0 and y_line == y_inter_list[0][0]) else "")

    plt.xlim([-1.05, 1.05])
    plt.ylim([-1.05, 1.05])
    plt.title('Hierarchical Subdomain Splitting based on Learned Weights', fontsize=15)
    plt.xlabel('x coordinate', fontsize=12)
    plt.ylabel('y coordinate', fontsize=12)
    plt.legend(loc='upper right')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


# 调用绘图
plot_hierarchical_2d_splitting(real_x_coords, real_y_coords, real_weights, x_interfaces, y_interfaces_list, x_bounds)