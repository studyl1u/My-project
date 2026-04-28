import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from pyDOE import lhs

# --- (Standard setup from previous steps) ---

device = 'cuda' if torch.cuda.is_available() else 'cpu'
if device == 'cuda':
    torch.cuda.init()



class PINN(nn.Module):
    def __init__(self, layers):
        super(PINN, self).__init__()
        self.layers = nn.ModuleList([nn.Linear(layers[i], layers[i + 1]) for i in range(len(layers) - 1)])
        for layer in self.layers:
            nn.init.xavier_normal_(layer.weight)
            nn.init.zeros_(layer.bias)
        self.activation = nn.Tanh()

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1: x = self.activation(x)
        return x


def f_model(u_net, x, y):
    x.requires_grad_(True)
    y.requires_grad_(True)
    u = u_net(torch.cat([x, y], dim=1))
    u_g = torch.autograd.grad(u, [x, y], grad_outputs=torch.ones_like(u), create_graph=True)
    u_xx = torch.autograd.grad(u_g[0], x, grad_outputs=torch.ones_like(u_g[0]), create_graph=True)[0]
    u_yy = torch.autograd.grad(u_g[1], y, grad_outputs=torch.ones_like(u_g[1]), create_graph=True)[0]
    f_source = -2 * (np.pi ** 2) * torch.sin(np.pi * x) * torch.sin(np.pi * y)
    return u_xx + u_yy - f_source


# --- Data Prep ---
N_bc = 1000
N_f = 10000
lb, ub = np.array([-1, -1]), np.array([1.0, 1.0])
X_f_np = lb + (ub - lb) * lhs(2, N_f)
x_f = torch.tensor(X_f_np[:, 0:1], dtype=torch.float32).to(device)
y_f = torch.tensor(X_f_np[:, 1:2], dtype=torch.float32).to(device)
x_bound = np.linspace(-1, 1, N_bc)[:, None]
y_one = np.ones((N_bc, 1))
X_bc = torch.tensor(np.vstack([np.hstack([x_bound, y_one]), np.hstack([x_bound, -y_one]),
                               np.hstack([-y_one, x_bound]), np.hstack([y_one, x_bound])]), dtype=torch.float32).to(device)
u_bc = torch.zeros((4 * N_bc, 1)).to(device)

u_model = PINN([2, 20, 20, 20, 20, 20, 1]).to(device)
col_weights = nn.Parameter(torch.ones((N_f, 1), device=device)*5)
bc_weights = nn.Parameter(torch.ones((4 * N_bc, 1), device=device)*15)

opt_adam = torch.optim.Adam(u_model.parameters(), lr=0.0005)
opt_adaptive = torch.optim.Adam([col_weights, bc_weights], lr=0.05)

# --- Loss Tracking Lists ---
loss_history = []
mse_bc_history = []
mse_f_history = []


def compute_loss():
    u_bc_pred = u_model(X_bc)
    mse_bc = torch.mean((bc_weights * (u_bc_pred - u_bc)) ** 2)
    res = f_model(u_model, x_f, y_f)
    mse_f = torch.mean((col_weights * res) ** 2)
    total_loss = mse_bc + mse_f
    #total_loss = torch.log(mse_bc + mse_f)
    return total_loss, mse_bc, mse_f


# --- Training Stage 1: Adam ---
print("Stage 1: Adam")
for it in range(5000):
    opt_adam.zero_grad()
    opt_adaptive.zero_grad()
    loss, mse_bc, mse_f = compute_loss()
    loss.backward()
    col_weights.grad *= -1
    bc_weights.grad *= -1  # Min-Max game
    opt_adam.step()
    opt_adaptive.step()

    # Record history
    loss_history.append(loss.item())
    mse_bc_history.append(mse_bc.item())
    mse_f_history.append(mse_f.item())

# --- Training Stage 2: L-BFGS ---
print("Stage 2: L-BFGS")
optimizer_lbfgs = torch.optim.LBFGS(u_model.parameters(), max_iter=5000, line_search_fn="strong_wolfe")


def closure():
    optimizer_lbfgs.zero_grad()
    loss_val, mse_bc_val, mse_f_val = compute_loss()
    loss_val.backward()

    # Append L-BFGS evaluations to history
    loss_history.append(loss_val.item())
    mse_bc_history.append(mse_bc_val.item())
    mse_f_history.append(mse_f_val.item())
    return loss_val


optimizer_lbfgs.step(closure)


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
print(f"L2 absolute error: {l2_error:.6e}")
print(f"L2 relative error: {l2_relative_error:.6e}")


fig = plt.figure(figsize=(16, 12))

# 1. Loss History Plot
ax_loss = fig.add_subplot(221)
ax_loss.plot(loss_history, label='Total Loss', color='black', alpha=0.3)
ax_loss.plot(mse_bc_history, label='Boundary MSE', color='blue')
ax_loss.plot(mse_f_history, label='PDE Residual MSE', color='red')
ax_loss.set_yscale('log')
ax_loss.set_xlabel('Iterations (Adam + L-BFGS)')
ax_loss.set_ylabel('Loss')
ax_loss.set_title('Loss Convergence History')
ax_loss.legend()
ax_loss.grid(True, which="both", ls="-", alpha=0.2)



# 2. Prediction Map
ax_pred = fig.add_subplot(222)
im1 = ax_pred.imshow(u_pred, extent=[-1, 1, -1, 1], origin='lower', cmap='rainbow')
ax_pred.set_title("SAPINN Prediction $u(x,y)$")
plt.colorbar(im1, ax=ax_pred)

# 3. Absolute Error
ax_err = fig.add_subplot(223)
im2 = ax_err.imshow(np.abs(u_exact - u_pred), extent=[-1, 1, -1, 1], origin='lower', cmap='inferno')
ax_err.set_title("Absolute Error")
plt.colorbar(im2, ax=ax_err)

# 4. Weights Distribution
ax_weights = fig.add_subplot(224)
sc = ax_weights.scatter(x_f.detach().cpu().numpy(), y_f.detach().cpu().numpy(),
                        c=col_weights.detach().cpu().numpy(), s=5, cmap='viridis')
ax_weights.set_title("Adaptive Weights Distribution")
plt.colorbar(sc, ax=ax_weights)

plt.tight_layout()
plt.show()