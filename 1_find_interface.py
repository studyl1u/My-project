import torch
import torch.nn as nn
import numpy as np

from scipy.io import loadmat
import time

from skopt.sampler import Hammersly
from skopt.space import Space

device = 'cuda' if torch.cuda.is_available() else 'cpu'
if device == 'cuda':
    torch.cuda.init()

# Set seeds for reproducibility
torch.manual_seed(1234)
np.random.seed(1234)

# 修改后的 PINN 类
class PINN(nn.Module):
    def __init__(self, layers):
        super(PINN, self).__init__()
        # 网络构建不变
        self.layers = nn.ModuleList()
        for i in range(len(layers)-1):
            self.layers.append(nn.Linear(layers[i], layers[i+1]))
            if i < len(layers)-2:
                nn.init.xavier_normal_(self.layers[-1].weight)
                nn.init.zeros_(self.layers[-1].bias)
        self.activation = nn.Tanh()

    def forward(self, x):
        x_coord = x[:, 0:1]
        t_coord = x[:, 1:2]
        # 原始网络输出
        out = x
        for i, layer in enumerate(self.layers):
            out = layer(out)
            if i < len(self.layers)-1:
                out = self.activation(out)
        raw = out
        u = -torch.sin(np.pi * x_coord) + (1 - x_coord**2) * t_coord * raw
        return u

def f_model(u_model, x, t):
    """Calculates the PDE residual: u_t + u*u_x - (0.01/pi)*u_xx"""
    x.requires_grad_(True)
    t.requires_grad_(True)

    u = u_model(torch.cat([x, t], dim=1))

    u_xt = torch.autograd.grad(u, [x, t], grad_outputs=torch.ones_like(u), create_graph=True)
    u_x = u_xt[0]
    u_t = u_xt[1]

    u_xx = torch.autograd.grad(u_x, x, grad_outputs=torch.ones_like(u_x), create_graph=True)[0]

    f = u_t + u * u_x - (0.01 / np.pi) * u_xx
    return f


def u_x_model(u_model, x, t):
    """Returns u and its first derivative u_x"""
    x.requires_grad_(True)
    t.requires_grad_(True)
    u = u_model(torch.cat([x, t], dim=1))
    u_x = torch.autograd.grad(u, x, grad_outputs=torch.ones_like(u), create_graph=True)[0]
    return u, u_x

# 修改损失函数
def compute_loss(lbfgs=False):
    f_pred = f_model(u_model, x_f, t_f)
    mse_f = torch.mean((col_weights * f_pred) ** 2)
    if lbfgs:
        loss = mse_f
    else:
        loss = torch.sqrt(mse_f)
    return loss, mse_f

def L2_relative_error(u_model, x_raw, t_raw):

    X, T = np.meshgrid(x_raw, t_raw)
    X_star = np.hstack((X.flatten()[:, None], T.flatten()[:, None]))
    X_star_torch = torch.tensor(X_star, dtype=torch.float32).to(device)

    u_pred_torch = u_model(X_star_torch)
    f_pred_torch = f_model(u_model, X_star_torch[:, 0:1], X_star_torch[:, 1:2])

    u_pred = u_pred_torch.detach().cpu().numpy()
    f_u_pred = f_pred_torch.detach().cpu().numpy()
    u_star = Exact_u.T.flatten()[:, None]

    L2_error_u = np.linalg.norm(u_star - u_pred, 2) / np.linalg.norm(u_star, 2)
    return L2_error_u, f_u_pred, u_pred, X_star, X, T

# Adam 训练
def adam_training(u_model, adam_epoch, lr ):

    optimizer_adam = torch.optim.Adam(u_model.parameters(), lr=lr)
    # ... 初始化优化器：只包含网络参数和 col_weights
    print("Starting Adam training...")
    start_time = time.time()
    u_model.train()

    for epoch in range(adam_epoch):

        optimizer_adam.zero_grad()
        optimizer_col_weights.zero_grad()

        loss, mse_f = compute_loss()
        loss.backward()

        col_weights.grad *= -1   # 对抗训练
        optimizer_adam.step()
        optimizer_col_weights.step()
        # ...
        total_loss_history.append(loss.item())

        if (epoch+1) % 1000 == 0:
            elasped = time.time() - start_time
            print(f"It: {epoch+1}, Time: {elasped:6.2f}s, "
                  f"Loss: {loss.item():.4e}, "
                  f"MSE_f: {mse_f.item():.4e}")
            start_time = time.time()

# L-BFGS 训练（固定 col_weights）
# 注意：L-BFGS 只优化网络参数，col_weights 不参与
def lbfgs_training(u_model, max_iter):
    print("Starting L-BFGS training...")
    optimizer_lbfgs = torch.optim.LBFGS(
        u_model.parameters(),
        lr=0.8,
        max_iter=max_iter,
        history_size=50,
        line_search_fn="strong_wolfe"
    )
    def closure():
        optimizer_lbfgs.zero_grad()
        loss, _ = compute_loss(lbfgs=True)   # 注意 compute_loss 返回两个值，但只取 loss
        loss.backward()
        total_loss_history.append(loss.item())
        return loss
    optimizer_lbfgs.step(closure)

def get_residual_abs(u_model, x_cand, t_cand):
    u_model.eval()
    # 启用梯度计算以获取残差
    x_cand.requires_grad_(True)
    t_cand.requires_grad_(True)
    f = f_model(u_model, x_cand, t_cand)
    return torch.abs(f).detach()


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


lb = np.array([-1.0, 0.0])
ub = np.array([1.0, 1.0])

#N0 = 100
#N_b = 100
N_f = 3000
adam_epoch = 5000
max_iter = 18000
rard_epoch = 50
N_candidates = 100000
N_add = 20
k = 3  # 指数，k越大越倾向于在残差极大的地方加点
c = 0.001 # 常数，c越大分布越接近均匀分布
layer_sizes = [2, 32, 32, 32, 32, 1]


#######inital adam+L-BFGS###########
# Load data
data = loadmat('burgers_shock.mat')
t_raw = data['t'].flatten()[:, None]
x_raw = data['x'].flatten()[:, None]
Exact_u = np.real(data['usol'])

space = Space([(-1.0, 1.0), (0.0, 1.0)])  # 子域 2: x in [0, 1], t in [0, 1]
Hammersly_sampler = Hammersly(min_skip=0)
X_f1_np = np.array(Hammersly_sampler.generate(space.dimensions, N_f))
x_f = torch.tensor(X_f1_np[:, 0:1], dtype=torch.float32).to(device)
t_f = torch.tensor(X_f1_np[:, 1:2], dtype=torch.float32).to(device)

# Adaptive weights as learnable parameters
col_weights = nn.Parameter(torch.ones((N_f, 1), device=device))
#u_weights = nn.Parameter(torch.rand((N0, 1), device=device))

u_model = PINN(layer_sizes).to(device)

# Optimizers

optimizer_col_weights = torch.optim.Adam([col_weights], lr=0.001)
#optimizer_u_weights = torch.optim.Adam([u_weights], lr=0.001)
# --- Loss Tracking Lists --
total_loss_history = []

adam_training(u_model,adam_epoch,lr = 0.0005)
#lbfgs_training(u_model, 1000)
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


# --- 添加的绘图代码 ---
def plot_weight_distribution(x_coords, weights, interfaces, bounds):
    # 为累积图对数据进行排序
    sort_idx = np.argsort(x_coords)
    x_sorted = x_coords[sort_idx]
    w_sorted = weights[sort_idx]
    cum_weights = np.cumsum(w_sorted)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 10))

    # 1. 权重散点图
    ax1.scatter(x_coords, weights, s=15, alpha=0.4, color='dodgerblue', label='Collocation Weights')

    # 标出界面
    for i, interface in enumerate(interfaces):
        ax1.axvline(x=interface, color='red', linestyle='--', linewidth=2,
                    label='Interface' if i == 0 else "")

    # 标出全局边界
    ax1.axvline(x=bounds[0], color='black', linestyle='-', linewidth=2, label='Domain Boundary')
    ax1.axvline(x=bounds[-1], color='black', linestyle='-', linewidth=2)

    ax1.set_title('Distribution of Collocation Weights along X-axis', fontsize=14)
    ax1.set_xlabel('x coordinate', fontsize=12)
    ax1.set_ylabel('Weight Value', fontsize=12)
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 2. 累积权重分布图 (CDF 风格)
    ax2.plot(x_sorted, cum_weights, color='forestgreen', linewidth=2.5, label='Cumulative Weight')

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

    ax2.set_title('Cumulative Weight Distribution & Subdomain Splitting', fontsize=14)
    ax2.set_xlabel('x coordinate', fontsize=12)
    ax2.set_ylabel('Cumulative Weight', fontsize=12)
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


# 调用绘图函数
print("正在生成权重分布与界面划分图...")
plot_weight_distribution(real_x_coords, real_weights, interfaces, bounds)