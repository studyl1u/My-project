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
    mse_f = torch.mean(col_weights * torch.square(res))
    #mse_f = torch.mean(torch.square(col_weights * res))
    if lbfgs:
        loss = mse_f
    else:
        loss = torch.sqrt(mse_f)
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
            print(f"It: {epoch+1}, Time: {elapsed:6.2f}s, Loss: {loss.item():.4e}, MSE_f: {mse_f.item():.4e}")
            start_time = time.time()

    total_elapsed = time.time() - total_start_time
    print(f"Training completed in {total_elapsed:6.2f}s")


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
        loss_val, _ = compute_loss(lbfgs=True)
        loss_val.backward()
        loss_history.append(loss_val.item())
        return loss_val

    optimizer_lbfgs.step(closure)


# --- Data Prep ---
N_f = 3000
adam_epoch = 6000
max_iter = 15000
rard_epoch = 20
N_candidates = 100000
N_add = 25
k = 2
c = 0.01

lb, ub = np.array([-1.0, -1.0]), np.array([1.0, 1.0])
#X_f_np = lb + (ub - lb) * lhs(2, N_f)
#x_f = torch.tensor(X_f_np[:, 0:1], dtype=torch.float32).to(device)
#y_f = torch.tensor(X_f_np[:, 1:2], dtype=torch.float32).to(device)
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

adam_training(u_model, adam_epoch, lr=0.0005)

# --- RARD Stage ---
print(f"\n--- Starting RAR-D Training (k={k}, c={c}) ---")
for ir in range(rard_epoch):

    X_f_np = lb + (ub - lb) * lhs(2, N_candidates)
    x_cand = torch.tensor(X_f_np[:, 0:1], dtype=torch.float32).to(device)
    y_cand = torch.tensor(X_f_np[:, 1:2], dtype=torch.float32).to(device)

    #sampler = qmc.Halton(d=2, scramble=True, seed=1234)
    #sample1 = sampler.random(n=N_candidates)
    #X_rand_np = qmc.scale(sample1, lb, ub)
    #
    #x_cand = torch.tensor(X_rand_np[:, 0:1], dtype=torch.float32).to(device)
    #y_cand = torch.tensor(X_rand_np[:, 1:2], dtype=torch.float32).to(device)

    Y_torch = get_residual_abs(u_model, x_cand, y_cand)
    Y = Y_torch.cpu().numpy()

    mean_pow_Y = np.mean(np.power(Y, k))
    err_eq = np.power(Y, k) / mean_pow_Y + c
    p_normalized = (err_eq / np.sum(err_eq)).flatten()

    idx_selected = np.random.choice(N_candidates, size=N_add, replace=False, p=p_normalized)

    x_selected = x_cand[idx_selected].detach()
    y_selected = y_cand[idx_selected].detach()

    x_f = torch.cat([x_f, x_selected], dim=0)
    y_f = torch.cat([y_f, y_selected], dim=0)

    with torch.no_grad():
        current_mean_weight = torch.mean(col_weights.data).item()
        new_weights_val = torch.ones((N_add, 1), device=device) * current_mean_weight
        updated_col_weights = torch.cat([col_weights.data, new_weights_val], dim=0)

    col_weights = nn.Parameter(updated_col_weights)
    optimizer_col_weights = torch.optim.Adam([col_weights], lr=0.001)

    adam_training(u_model, 1000, lr=0.001)

    print(f"RAR-D Iter {ir + 1}/{rard_epoch} | Total Points: {x_f.shape[0]}")

print("RAR-D Training Completed.")

lbfgs_training(u_model, max_iter)


# --- Visualization ---
u_model.eval()
x_eval = np.linspace(-1, 1, 100); y_eval = np.linspace(-1, 1, 100)
X, Y = np.meshgrid(x_eval, y_eval)
X_star_t = torch.tensor(np.hstack((X.flatten()[:, None], Y.flatten()[:, None])), dtype=torch.float32).to(device)
u_pred = u_model(X_star_t).detach().cpu().numpy().reshape(100, 100)
u_exact = np.sin(np.pi * X) * np.sin(np.pi * Y)

u_pred_flat = u_pred.flatten()
u_exact_flat = u_exact.flatten()

l2_error = np.linalg.norm(u_pred_flat - u_exact_flat)
l2_relative_error = l2_error / np.linalg.norm(u_exact_flat)
l1_error_rel = np.sum(np.abs(u_exact_flat - u_pred_flat)) / np.sum(np.abs(u_exact_flat))
print(f"L2 absolute error: {l2_error:.6e}")
print(f"L2 relative error: {l2_relative_error:.6e}")
print(f"L1 relative error: {l1_error_rel:.6e}")


fig = plt.figure(figsize=(20, 16))

# 1. Loss History Plot
ax_loss = fig.add_subplot(231)
ax_loss.plot(loss_history, label='Total Loss', color='teal', alpha=0.8)
ax_loss.set_yscale('log')
ax_loss.set_xlabel('Iterations (Adam + L-BFGS)')
ax_loss.set_ylabel('Loss')
ax_loss.set_title('Loss Convergence History')
ax_loss.legend()
ax_loss.grid(True, which="both", ls="-", alpha=0.2)

# 2. Prediction Map
ax_pred = fig.add_subplot(232)
im1 = ax_pred.imshow(u_pred, extent=[-1, 1, -1, 1], origin='lower', cmap='rainbow')
ax_pred.set_title("SAPINN Prediction $u(x,y)$")
plt.colorbar(im1, ax=ax_pred)

# 3. Exact Solution
ax_exact = fig.add_subplot(233)
im2 = ax_exact.imshow(u_exact, extent=[-1, 1, -1, 1], origin='lower', cmap='rainbow')
ax_exact.set_title("Exact Solution $u(x,y)$")
plt.colorbar(im2, ax=ax_exact)

# 4. Absolute Error
ax_err = fig.add_subplot(234)
im3 = ax_err.imshow(np.abs(u_exact - u_pred), extent=[-1, 1, -1, 1], origin='lower', cmap='inferno')
ax_err.set_title("Absolute Error")
plt.colorbar(im3, ax=ax_err)

# 5. Weights Distribution
ax_weights = fig.add_subplot(235)
sc = ax_weights.scatter(x_f.detach().cpu().numpy(), y_f.detach().cpu().numpy(),
                        c=col_weights.detach().cpu().numpy().flatten(), 
                        s=5, cmap='viridis')
ax_weights.set_title("Adaptive Weights Distribution")
plt.colorbar(sc, ax=ax_weights)

# 6. Weights Histogram
ax_hist = fig.add_subplot(236)
ax_hist.hist(col_weights.detach().cpu().numpy().flatten(), bins=50, alpha=0.7, 
             edgecolor='black', color='steelblue')
ax_hist.set_xlabel('Weight Value')
ax_hist.set_ylabel('Frequency')
ax_hist.set_title('Weights Histogram')

plt.tight_layout()
plt.show()