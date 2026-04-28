import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
from scipy.interpolate import griddata
from pyDOE import lhs
import matplotlib.gridspec as gridspec
from mpl_toolkits.axes_grid1 import make_axes_locatable
import math
import time
from scipy.stats import qmc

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
    mse_f = torch.mean(col_weights * torch.square(f_pred))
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


lb = np.array([-1.0, 0.0])
ub = np.array([1.0, 1.0])

#N0 = 100
#N_b = 100
N_f = 5000
adam_epoch = 5000
max_iter = 18000
rard_epoch = 20
N_candidates = 100000
N_add = 50
k = 2  # 指数，k越大越倾向于在残差极大的地方加点
c = 0 # 常数，c越大分布越接近均匀分布
layer_sizes = [2, 32, 32, 32, 32, 1]


#######inital adam+L-BFGS###########
# Load data
data = loadmat('burgers_shock.mat')
t_raw = data['t'].flatten()[:, None]
x_raw = data['x'].flatten()[:, None]
Exact_u = np.real(data['usol'])

#sampler = qmc.Halton(d=2, scramble=True, seed=1234)
#sample1 = sampler.random(n=N_f)
#X_f1_np = qmc.scale(sample1, lb, ub)
#x_f = torch.tensor(X_f1_np[:, 0:1], dtype=torch.float32).to(device)
#t_f = torch.tensor(X_f1_np[:, 1:2], dtype=torch.float32).to(device)
# Collocation points
X_f_np = lb + (ub - lb) * lhs(2, N_f)
x_f = torch.tensor(X_f_np[:, 0:1], dtype=torch.float32).to(device)
t_f = torch.tensor(X_f_np[:, 1:2], dtype=torch.float32).to(device)

# Adaptive weights as learnable parameters
col_weights = nn.Parameter(torch.ones((N_f, 1), device=device))
#u_weights = nn.Parameter(torch.rand((N0, 1), device=device))

u_model = PINN(layer_sizes).to(device)

# Optimizers

optimizer_col_weights = torch.optim.Adam([col_weights], lr=0.001)
#optimizer_u_weights = torch.optim.Adam([u_weights], lr=0.001)
# --- Loss Tracking Lists --
total_loss_history = []

adam_training(u_model, adam_epoch, lr=0.001)
#lbfgs_training(u_model, 1000)

#####RARD STAGE######
print(f"\n--- Starting RAR-D Training (k={k}, c={c}) ---")
for ir in range(rard_epoch):
    # 1. 在定义域内生成大量随机候选点 (X_rand)
    #sampler = qmc.Halton(d=2, scramble=True, seed=1234)
    #sample1 = sampler.random(n=N_candidates)
    #X_rand_np = qmc.scale(sample1, lb, ub)
    X_rand_np = lb + (ub - lb) * lhs(2, N_candidates)
    x_cand = torch.tensor(X_rand_np[:, 0:1], dtype=torch.float32).to(device)
    t_cand = torch.tensor(X_rand_np[:, 1:2], dtype=torch.float32).to(device)

    # 2. 计算候选点的残差值 |Y|
    Y_torch = get_residual_abs(u_model, x_cand, t_cand)
    Y = Y_torch.cpu().numpy()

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

    # 6. 更新自适应权重 col_weights
    # 为新加入的点赋予初始权重（例如10.0，与你初始定义保持一致）
    with torch.no_grad():
        # 计算当前配点权重的标量均值
        current_mean_weight = torch.mean(col_weights.data).item()

        # 给新加入的子域点赋予这个均值
        new_weights_val = torch.ones((N_add, 1), device=device) * current_mean_weight

        # 拼接原有权重和新权重
        updated_col_weights = torch.cat([col_weights.data, new_weights_val], dim=0)

    # 重新将更新后的 Tensor 声明为需要求导的 Parameter
    col_weights = nn.Parameter(updated_col_weights)

    # 【重要】只针对发生维度改变的 col_weights 重新定义优化器
    # 保持 lr 与之前一致，避免学习率突变
    optimizer_col_weights = torch.optim.Adam([col_weights], lr=0.001)

    adam_training(u_model, 1000,0.0008)
    #lbfgs_training(u_model, 500)
    # 6. 更新自适应权重 col_weights (使用当前均值)

    # 打印进度
    l2_err, _, _, _, _, _ = L2_relative_error(u_model, x_raw, t_raw)
    print(
        f"RAR-D Iter {ir + 1}/{rard_epoch} | Total Points: {x_f.shape[0]} | L2 Error: {l2_err:.4e}")

print("RAR-D Training Completed.")

lbfgs_training(u_model,max_iter)
# Reshape for plotting
u_model.eval()
l2_error_u, f_u_pred, u_pred, X_star, X, T = L2_relative_error(u_model, x_raw, t_raw)
print('L2 Error u: %e' % l2_error_u)
U_pred: np.ndarray = griddata(X_star, u_pred.flatten(), (X, T), method='cubic')
FU_pred = griddata(X_star, f_u_pred.flatten(), (X, T), method='cubic')

######################################################################
############################# Plotting ###############################
######################################################################

#x_raw_np = x_raw
#t_raw_np = t_raw
#x0_np = x0.detach().cpu().numpy()
#tb_np = tb.detach().cpu().numpy()
#
#X0 = np.concatenate((x0_np, 0*x0_np), 1)
#X_lb = np.concatenate((0*tb_np + lb[0], tb_np), 1)
#X_ub = np.concatenate((0*tb_np + ub[0], tb_np), 1)
#X_u_train = np.vstack([X0, X_lb, X_ub])

fig = plt.figure(figsize=(13, 10))
ax = fig.add_subplot(111)
ax.axis('off')

####### Row 0: u(t,x) ##################
# 使用gridspec，但确保不重叠
gs0 = gridspec.GridSpec(1, 1, figure=fig)
gs0.update(top=1-0.06, bottom=1-1/3, left=0.15, right=0.85)
ax0 = fig.add_subplot(gs0[0])
h = ax0.imshow(U_pred.T, interpolation='nearest', cmap='YlGnBu',
              extent=(lb[1].item(), ub[1].item(), lb[0].item(), ub[0].item()),
              origin='lower', aspect='auto')
divider = make_axes_locatable(ax0)
cax = divider.append_axes("right", size="5%", pad=0.05)
fig.colorbar(h, cax=cax)

line = np.linspace(x_raw.min(), x_raw.max(), 2)[:,None]
ax0.plot(t_raw[25]*np.ones((2,1)), line, 'k--', linewidth=1, label='_nolegend_')  # 使用_nolegend_不显示在图例中
ax0.plot(t_raw[50]*np.ones((2,1)), line, 'k--', linewidth=1, label='_nolegend_')
ax0.plot(t_raw[75]*np.ones((2,1)), line, 'k--', linewidth=1, label='_nolegend_')

ax0.set_xlabel('$t$')
ax0.set_ylabel('$x$')
ax0.set_title('$u(t,x)$', fontsize=10)

####### Row 1: u(t,x) slices ##################
gs1 = gridspec.GridSpec(1, 3, figure=fig)
gs1.update(top=1-1/3, bottom=0, left=0.1, right=0.9, wspace=0.5)

ax1 = fig.add_subplot(gs1[0, 0])
ax1.plot(x_raw, Exact_u[:,25], 'b-', linewidth=2, label='Exact')
ax1.plot(x_raw, U_pred[25,:], 'r--', linewidth=2, label='Prediction')
ax1.set_xlabel('$x$')
ax1.set_ylabel('$u(t,x)$')
ax1.set_title('$t = %.2f$' % (t_raw[25]).item(), fontsize=10)
ax1.axis('square')
ax1.set_xlim([-1.1,1.1])
ax1.set_ylim([-1.1,1.1])

ax2 = fig.add_subplot(gs1[0, 1])
ax2.plot(x_raw, Exact_u[:,50], 'b-', linewidth=2, label='Exact')
ax2.plot(x_raw, U_pred[50,:], 'r--', linewidth=2, label='Prediction')
ax2.set_xlabel('$x$')
ax2.set_ylabel('$u(t,x)$')
ax2.axis('square')
ax2.set_xlim([-1.1,1.1])
ax2.set_ylim([-1.1,1.1])
ax2.set_title('$t = %.2f$' % (t_raw[50]).item(), fontsize=10)
ax2.legend(loc='upper center', bbox_to_anchor=(0.5, -0.3), ncol=5, frameon=False)

ax3 = fig.add_subplot(gs1[0, 2])
ax3.plot(x_raw, Exact_u[:,75], 'b-', linewidth=2, label='Exact')
ax3.plot(x_raw, U_pred[75,:], 'r--', linewidth=2, label='Prediction')
ax3.set_xlabel('$x$')
ax3.set_ylabel('$u(t,x)$')
ax3.axis('square')
ax3.set_xlim([-1.1,1.1])
ax3.set_ylim([-1.1,1.1])
ax3.set_title('$t = %.2f$' % (t_raw[75]).item(), fontsize=10)

plt.show()

#1.show u_pred across domain
fig, ax = plt.subplots()

ec = plt.imshow(U_pred.T, interpolation='nearest', cmap='rainbow',
            extent=(0.0, 1.0, -1.0, 1.0),
            origin='lower', aspect='auto')

ax.autoscale_view()
ax.set_xlabel('$t$')
ax.set_ylabel('$x$')
cbar = plt.colorbar(ec)
cbar.set_label('$u(x,t)$')
plt.title("Predicted $u(x,t)$",fontdict = {'fontsize': 14})
plt.show()

# 2.Show F_U_pred across domain, should be close to 0
ec = plt.imshow(U_pred.T, interpolation='nearest', cmap='rainbow',
            extent=(0.0, math.pi/2, -5.0, 5.0),
            origin='lower', aspect='auto')

ax.autoscale_view()
ax.set_xlabel('$x$')
ax.set_ylabel('$t$')
cbar = plt.colorbar(ec)
cbar.set_label('$\overline{f}_u$ prediction')
plt.show()

# 3. Calculate the Absolute Error
# Note: Exact_u is (x, t), U_pred is (t, x). We transpose Exact_u to match.
error_map = np.abs(Exact_u.T - U_pred)

# 4. Plot the Heatmap
# We use 'inferno' or 'rocket' for errors as they highlight peaks well
ec_error = plt.imshow(error_map.T, interpolation='nearest', cmap='inferno',
                extent=(lb[1].item(), ub[1].item(), lb[0].item(), ub[0].item()),
                origin='lower', aspect='auto')

ax.set_xlabel('$t$')
ax.set_ylabel('$x$')
cbar = plt.colorbar(ec_error)
cbar.set_label('Absolute Error $|u_{exact} - u_{pred}|$')
plt.title("Point-wise Absolute Error", fontdict={'fontsize': 14})
plt.show()

# --- Loss History Visualization ---
plt.figure(figsize=(10, 5))
plt.plot(total_loss_history, label='Total Loss', color='teal', alpha=0.8)

# Add a vertical line to show where Adam ends and L-BFGS begins
# Note: L-BFGS starts at index 6000 (the range of the Adam loop)
plt.axvline(x=adam_epoch, color='red', linestyle='--', alpha=0.6, label='Stage Switch (Adam to RARD)')
plt.axvline(x=25000, color='blue', linestyle='--', alpha=0.6, label='Stage Switch (RARD to L-BFGS)')
plt.yscale('log') # Loss is best viewed on a log scale
plt.xlabel('Iterations (Adam then L-BFGS closure calls)')
plt.ylabel('Loss')
plt.title('Training Loss History')
plt.legend()
plt.grid(True, which="both", ls="-", alpha=0.2)
plt.show()

# collocation point weights
# Move tensors to CPU, detach from the gradient graph, and convert to NumPy
t_f_plot = t_f.detach().cpu().numpy()
x_f_plot = x_f.detach().cpu().numpy()
weights_plot = col_weights.detach().cpu().numpy().flatten() # flatten to 1D for color/size

plt.figure(figsize=(10, 6))
plt.scatter(t_f_plot, x_f_plot, c=weights_plot, s=weights_plot/5, cmap='viridis')
plt.colorbar(label='Collocation Weights')
plt.xlabel('$t$')
plt.ylabel('$x$')
plt.title('Collocation Point Weights')
plt.show()

plt.hist(weights_plot, bins=50, alpha=0.7, edgecolor='black')
plt.xlabel('Weight Value')
plt.ylabel('Frequency')
plt.title('Weights Histogram')
plt.show()