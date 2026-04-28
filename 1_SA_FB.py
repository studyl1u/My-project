import torch
import torch.nn as nn
import numpy as np
import math
import time
from scipy.stats import qmc
from scipy.io import loadmat
from pyDOE import lhs

device = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.manual_seed(1234)
np.random.seed(1234)


# torch.manual_seed(12345)
# np.random.seed(12345)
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


class FBPINN(nn.Module):
    def __init__(self, layers, x_bounds, overlap_width, t_bounds=[0.0, 1.0], u_mean=0.0, u_std=1.0, tol=1e-8):
        super(FBPINN, self).__init__()
        self.x_bounds = x_bounds
        self.overlap_width = overlap_width
        self.n_subdomains = len(x_bounds)
        self.tol = tol  # 容差

        self.u_mean = u_mean
        self.u_std = u_std
        self.subnets = nn.ModuleList([SubNet(layers) for _ in range(self.n_subdomains)])

        self.t_c = (t_bounds[1] + t_bounds[0]) / 2.0
        self.t_hw = (t_bounds[1] - t_bounds[0]) / 2.0
        self.global_lb, self.global_ub = -1.0, 1.0

    def get_window(self, x, left, right):
        """
        移植 FBPINNs 源码的窗函数逻辑
        """
        # 计算控制斜率的 t
        t = math.log((1 - self.tol) / self.tol)

        # 左右重叠宽度（这里暂时设为相等，你也可以传入列表实现不等宽）
        wmin = self.overlap_width
        wmax = self.overlap_width

        # mu 是 Sigmoid 翻转的中心点, sd 是缩放因子
        mu_min, sd_min = left + wmin / 2, wmin / (2 * t)
        mu_max, sd_max = right - wmax / 2, wmax / (2 * t)

        # 处理全局边界：如果是最左侧或最右侧子域，则该侧不进行平滑衰减，直接保持 1
        if abs(left - self.global_lb) < 1e-6:
            w_left = torch.ones_like(x)
        else:
            w_left = torch.sigmoid((x - mu_min) / sd_min)

        if abs(right - self.global_ub) < 1e-6:
            w_right = torch.ones_like(x)
        else:
            w_right = torch.sigmoid((mu_max - x) / sd_max)

        return w_left * w_right

    def forward(self, x, t):

        global_out = torch.zeros_like(x)

        for i, (left, right) in enumerate(self.x_bounds):
            # 1. 局部输入归一化
            x_c = (right + left) / 2.0
            x_hw = (right - left) / 2.0
            norm_x = (x - x_c) / x_hw
            norm_t = (t - self.t_c) / self.t_hw

            # 2. 调用源码逻辑的窗函数
            window = self.get_window(x, left, right)

            # 3. 网络输出与反归一化
            net_input = torch.cat([norm_x, norm_t], dim=1)
            local_nn_output = self.subnets[i](net_input)
            local_out_unnorm = local_nn_output * self.u_std + self.u_mean

            # 4. 累加
            global_out = global_out + local_out_unnorm * window

        # 5. 应用硬约束
        u_ansatz = -torch.sin(math.pi * x) + (1 - x ** 2) * t * global_out
        return u_ansatz


# ==========================================
# 3. 物理残差模型
# ==========================================
def f_model(model, x, t):
    x.requires_grad_(True)
    t.requires_grad_(True)

    u = model(x, t)

    # 自动微分求导
    u_xt = torch.autograd.grad(u, [x, t], grad_outputs=torch.ones_like(u), create_graph=True)
    u_x, u_t = u_xt[0], u_xt[1]
    u_xx = torch.autograd.grad(u_x, x, grad_outputs=torch.ones_like(u_x), create_graph=True)[0]

    # Burgers Equation PDE
    f = u_t + u * u_x - (0.01 / math.pi) * u_xx
    return f


import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable


def plot_results(model, x_raw, t_raw, Exact_u):
    """
    绘制预测解、精确解对比以及绝对误差图，并计算 L2 相对误差
    """
    model.eval()

    # 1. 构造推理网格
    # x_raw: (Nx, 1), t_raw: (Nt, 1)
    X, T = np.meshgrid(x_raw.flatten(), t_raw.flatten())  # 生成 (Nt, Nx) 的网格

    # 展平以便输入模型
    x_flat = torch.tensor(X.flatten()[:, None], dtype=torch.float32, device=device)
    t_flat = torch.tensor(T.flatten()[:, None], dtype=torch.float32, device=device)

    # 2. 模型推理
    with torch.no_grad():
        u_pred_flat = model(x_flat, t_flat)
        u_pred = u_pred_flat.cpu().numpy().reshape(X.shape)  # 还原为 (Nt, Nx)

    # 3. 准备精确解 (注意数据维度对齐)
    # 假设 Exact_u 原始形状是 (Nx, Nt)，我们需要转置为 (Nt, Nx) 以匹配 meshgrid
    u_exact = Exact_u.T

    # 4. 计算误差
    error_abs = np.abs(u_exact - u_pred)
    l2_error = np.linalg.norm(u_exact - u_pred, 2) / np.linalg.norm(u_exact, 2)
    # --- L1 误差 ---
    # 绝对误差平均值 (MAE)
    l1_error_abs = np.mean(np.abs(u_exact - u_pred))
    # 相对 L1 误差
    l1_error_rel = np.sum(np.abs(u_exact - u_pred)) / np.sum(np.abs(u_exact))

    print(f"\n" + "=" * 30)
    print(f"Error Metrics Analysis:")
    print(f"L2 Relative Error: {l2_error:.4e}")
    print(f"L1 Absolute Error (MAE): {l1_error_abs:.4e}")
    print(f"L1 Relative Error: {l1_error_rel:.4e}")
    print("=" * 30 + "\n")

    # 5. 绘图
    fig = plt.figure(figsize=(18, 5))

    # --- 子图 1: Exact Solution ---
    ax1 = fig.add_subplot(131)
    h1 = ax1.imshow(u_exact, interpolation='nearest', cmap='rainbow',
                    extent=[x_raw.min(), x_raw.max(), t_raw.min(), t_raw.max()],
                    origin='lower', aspect='auto')
    divider1 = make_axes_locatable(ax1)
    cax1 = divider1.append_axes("right", size="5%", pad=0.05)
    fig.colorbar(h1, cax=cax1)
    ax1.set_title("Exact $u(t, x)$")
    ax1.set_xlabel("$x$")
    ax1.set_ylabel("$t$")

    # --- 子图 2: Predicted Solution ---
    ax2 = fig.add_subplot(132)
    h2 = ax2.imshow(u_pred, interpolation='nearest', cmap='rainbow',
                    extent=[x_raw.min(), x_raw.max(), t_raw.min(), t_raw.max()],
                    origin='lower', aspect='auto')
    divider2 = make_axes_locatable(ax2)
    cax2 = divider2.append_axes("right", size="5%", pad=0.05)
    fig.colorbar(h2, cax=cax2)
    ax2.set_title("SA-FBPINNs Prediction")
    ax2.set_xlabel("$x$")

    ax2.axvline(x=-0.348, color='k', linestyle='--', linewidth=1.5, alpha=0.8, label='Interface')
    ax2.axvline(x=0.344, color='k', linestyle='--', linewidth=1.5, alpha=0.8, label='Interface')

    # --- 子图 3: Absolute Error ---
    ax3 = fig.add_subplot(133)
    # 使用 log 尺度或者直接显示绝对误差
    h3 = ax3.imshow(error_abs, interpolation='nearest', cmap='viridis',
                    extent=[x_raw.min(), x_raw.max(), t_raw.min(), t_raw.max()],
                    origin='lower', aspect='auto')
    divider3 = make_axes_locatable(ax3)
    cax3 = divider3.append_axes("right", size="5%", pad=0.05)
    fig.colorbar(h3, cax=cax3)
    ax3.set_title("Absolute Error")
    ax3.set_xlabel("$x$")

    plt.tight_layout()
    plt.show()


def plot_loss_history(loss_history):
    """
    绘制损失下降曲线
    """
    plt.figure(figsize=(8, 5))
    plt.semilogy(loss_history, label='Total Loss', color='blue')
    plt.title('SA-FBPINNs Training Loss History')
    plt.xlabel('Epoch')
    plt.ylabel('Loss (Log Scale)')
    plt.grid(True, which="both", ls="-", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.show()


def lbfgs_training(u_model, max_iter_lbfgs, x_f, t_f, col_weights):  # 传入数据
    print("Starting L-BFGS training...")
    col_weights.requires_grad = False
    start_time = time.time()
    optimizer_lbfgs = torch.optim.LBFGS(
        u_model.parameters(),
        lr=0.5,  # L-BFGS 建议稍微调低学习率，0.5 较稳
        max_iter=max_iter_lbfgs,
        max_eval=int(max_iter_lbfgs * 1.25),  # 必须显式设置 max_eval
        tolerance_grad=1e-14,
        tolerance_change=1e-14,
        history_size=100,  # 100 足矣，过大会导致内存激增及病态 Hessian
        line_search_fn="strong_wolfe"
    )
    lbfgs_iter = 0

    def closure():
        nonlocal lbfgs_iter, start_time
        optimizer_lbfgs.zero_grad()
        f_pred = f_model(u_model, x_f, t_f)
        # 确保 col_weights 参与计算
        loss = torch.mean(col_weights * torch.square(f_pred))
        loss.backward()

        loss_history.append(loss.item())
        lbfgs_iter += 1
        if lbfgs_iter % 1000 == 0:
            elasped = time.time() - start_time
            print(f"L-BFGS Iter: {lbfgs_iter}, Time: {elasped:6.2f}s, Loss: {loss.item():.5e}")
            start_time = time.time()
        return loss

    optimizer_lbfgs.step(closure)


def adam_training(model, adam_epoch, lr, x_f, t_f, col_weights, optimizer_col_weights):
    print("Starting Adam training...")
    optimizer_adam = torch.optim.Adam(model.parameters(), lr=lr)
    start_time = time.time()
    model.train()

    for epoch in range(adam_epoch):
        optimizer_adam.zero_grad()
        optimizer_col_weights.zero_grad()

        f_pred = f_model(model, x_f, t_f)
        loss = torch.mean(col_weights * torch.square(f_pred))
        loss.backward()

        col_weights.grad *= -1  # 对抗训练
        optimizer_adam.step()
        optimizer_col_weights.step()
        # ...
        loss_history.append(loss.item())

        if (epoch + 1) % 1000 == 0:
            elasped = time.time() - start_time
            print(f"It: {epoch + 1}, Time: {elasped:6.2f}s, "
                  f"Loss: {loss.item():.4e}, ")
            start_time = time.time()
    print("Training finished.")


def RARD_training(u_model, epoch, N_candidates, N_add, col_weights, x_f, t_f):
    print(f"\n--- Starting RAR-D Training (k={k}, c={c}) ---")

    for ir in range(epoch):
        # 1. 在定义域内生成大量随机候选点 (X_rand)
        # sampler = qmc.Halton(d=2, scramble=True, seed=12345)
        # sample1 = sampler.random(n=N_candidates)
        # X_rand_np = qmc.scale(sample1, lb, ub)
        X_rand_np = lb + (ub - lb) * lhs(2, N_candidates)
        x_cand = torch.tensor(X_rand_np[:, 0:1], dtype=torch.float32).to(device)
        t_cand = torch.tensor(X_rand_np[:, 1:2], dtype=torch.float32).to(device)

        # 2. 计算候选点的残差值 |Y|
        Y_torch = f_model(u_model, x_cand, t_cand)
        Y = Y_torch.cpu().detach().numpy()

        # 3. 计算采样概率 (使用你提供的公式)
        # err_eq = |f|^k / mean(|f|^k) + c
        mean_pow_Y = np.mean(np.power(Y, k))
        err_eq = np.power(Y, k) / mean_pow_Y + c
        # 归一化概率
        p_normalized = (err_eq / np.sum(err_eq)).flatten()

        # 4. 根据概率分布随机抽取 N_add 个点
        idx_selected = np.random.choice(N_candidates, size=N_add, replace=False, p=p_normalized)

        x_selected = x_cand[idx_selected].detach()
        t_selected = t_cand[idx_selected].detach()

        # 5. 更新训练集 (x_f, t_f)
        x_f = torch.cat([x_f, x_selected], dim=0)
        t_f = torch.cat([t_f, t_selected], dim=0)

        with torch.no_grad():
            current_mean_weight = torch.mean(col_weights.data).item()
            new_weights_val = torch.ones((N_add, 1), device=device, dtype=torch.float64) * current_mean_weight
            updated_col_weights = torch.cat([col_weights.data, new_weights_val], dim=0)

        # 重新定义 Parameter 和对应的优化器
        col_weights = nn.Parameter(updated_col_weights)
        optimizer_col_weights = torch.optim.Adam([col_weights], lr=0.001)

        # 正确传入参数
        adam_training(u_model, 1000, 0.001, x_f, t_f, col_weights, optimizer_col_weights)

        print(
            f"RAR-D Iter {ir + 1}/{rard_epoch} | Total Points: {x_f.shape[0]}")

    print("RAR-D Training Completed.")
    # 【关键】将局部更新的变量返回给全局
    return x_f, t_f, col_weights
    # lbfgs_training(u_model, 500)
    # 6. 更新自适应权重 col_weights (使用当前均值)

def plot_weights_distribution(x_f, t_f, col_weights, x_bounds=None):
    """
    绘制配点在时空域的分布，颜色深浅代表自适应权重的大小
    """
    # 将 PyTorch Tensor 转换为 NumPy 数组以便绘图
    x_np = x_f.cpu().detach().numpy().flatten()
    t_np = t_f.cpu().detach().numpy().flatten()
    w_np = col_weights.cpu().detach().numpy().flatten()

    plt.figure(figsize=(10, 6))

    # 绘制散点图，c=w_np 表示颜色由权重大小决定
    # 使用 'jet' 或 'viridis' 都可以，透明度 alpha=0.7 方便观察密集区域
    scatter = plt.scatter(x_np, t_np, c=w_np, cmap='viridis', s=15, alpha=0.8, edgecolors='none')

    # 添加颜色条
    cbar = plt.colorbar(scatter)
    cbar.set_label('Adaptive Weight Value', fontsize=12)

    # 如果传入了子域边界，绘制垂直虚线辅助观察
    if x_bounds is not None:
        for i in range(len(x_bounds) - 1):
            # 取前一个子域的右边界或后一个子域的左边界附近的中心位置作为分割线
            boundary_x = x_bounds[i][1] - 0.075  # 减去 overlap/2 得到理论边界
            plt.axvline(x=boundary_x, color='red', linestyle='--', alpha=0.6,
                        label='Subdomain Interface' if i == 0 else "")
        plt.legend(loc='upper right')

    plt.title('Collocation Points and Adaptive Weights Distribution')
    plt.xlabel('$x$')
    plt.ylabel('$t$')

    # 根据你的求解域固定坐标轴范围
    plt.xlim([-1.0, 1.0])
    plt.ylim([0.0, 1.0])

    plt.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    plt.show()

# =========================================
# 4. 训练逻辑与主程序
# ==========================================
if __name__ == "__main__":
    # --- 1. 定义超参数 ---
    layer_sizes = [2, 32, 32, 32, 1]  # 注意：这是每个子网络的规模
    adam_epoch = 5000
    #####
    max_iter_lbfgs = 10000
    ####
    N_f = 5000  # 配置点数量
    overlap = 0.15
    #######
    rard_epoch = 10
    N_add = 80
    N_rard_candidates = 100000
    # 根据你的要求确定的子域划分
    x_bounds = [
        (-1.0, -0.348 + overlap / 2),
        (-0.348 - overlap / 2, 0.344 + overlap / 2),
        (0.344 - overlap / 2, 1.0)
    ]
    t_bounds = [0.0, 1.0]
    k = 2  # 指数，k越大越倾向于在残差极大的地方加点
    c = 0  # 常数，c越大分布越接近均匀分布

    # --- 2. 初始化 FBPINN ---
    model = FBPINN(layer_sizes, x_bounds, overlap, t_bounds).to(device)
    col_weights = nn.Parameter(torch.ones((N_f, 1), device=device))

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    optimizer_col_weights = torch.optim.Adam([col_weights], lr=0.0008)

    ############## --- 3. 生成配置点 (全局采样) ---##########
    # FBPINN 可以全局采样，窗口函数会自动将计算负荷分配给对应的子网络
    lb = np.array([-1.0, 0.0])
    ub = np.array([1.0, 1.0])
  #  sampler = qmc.Halton(d=2, scramble=True)
  #  X_f_np = qmc.scale(sampler.random(n=N_f), lb, ub)
    X_f_np = lb + (ub - lb) * lhs(2, N_f)

    x_f = torch.tensor(X_f_np[:, 0:1], dtype=torch.float32, device=device)
    t_f = torch.tensor(X_f_np[:, 1:2], dtype=torch.float32, device=device)

    # --- 4. 开始训练 ---
    loss_history = []  # 用于存储损失历史
    # Adam 阶段
    adam_training(model, adam_epoch, 0.002, x_f, t_f, col_weights, optimizer_col_weights)

    # RARD 阶段：接收返回的扩充后的数据
    x_f, t_f, col_weights = RARD_training(model, rard_epoch, N_rard_candidates, N_add, col_weights, x_f, t_f)

    # 为了避免 L-BFGS 被 Adam 阶段极端的权重带偏，在进入 L-BFGS 前，
    # 可以选择将 col_weights 均值化，或者保持现状观察。通常不需要特殊处理。

    # L-BFGS 阶段：传入完整数据
    lbfgs_training(model, max_iter_lbfgs, x_f, t_f, col_weights)

    ###################plot stage######################

    data = loadmat('burgers_shock.mat')
    t_raw = data['t'].flatten()[:, None]
    x_raw = data['x'].flatten()[:, None]
    Exact_u = np.real(data['usol'])

    plot_weights_distribution(x_f, t_f, col_weights, x_bounds)
    plot_loss_history(loss_history)
    plot_results(model, x_raw, t_raw, Exact_u)