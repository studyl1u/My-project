import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import scipy.io
from scipy.interpolate import griddata
from pyDOE import lhs
import matplotlib.gridspec as gridspec
from mpl_toolkits.axes_grid1 import make_axes_locatable
import math
import time

device = 'cuda' if torch.cuda.is_available() else 'cpu'
if device == 'cuda':
    torch.cuda.init()

# Set seeds for reproducibility
torch.manual_seed(1234)
np.random.seed(1234)

class PINN(nn.Module):
    def __init__(self, layers):
        super(PINN, self).__init__()

        # Build the neural network
        self.layers = nn.ModuleList()
        for i in range(len(layers) - 1):
            self.layers.append(nn.Linear(layers[i], layers[i + 1]))
            if i < len(layers) - 2:
                # Initialize with Xavier/Glorot Normal as in TF code
                nn.init.xavier_normal_(self.layers[-1].weight)
                nn.init.zeros_(self.layers[-1].bias)

        self.activation = nn.Tanh()

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = self.activation(x)
        return x


def f_model(u_net, x, t):
    """Calculates the PDE residual: u_t + u*u_x - (0.01/pi)*u_xx"""
    x.requires_grad_(True)
    t.requires_grad_(True)

    u = u_net(torch.cat([x, t], dim=1))

    u_xt = torch.autograd.grad(u, [x, t], grad_outputs=torch.ones_like(u), create_graph=True)
    u_x = u_xt[0]
    u_t = u_xt[1]

    u_xx = torch.autograd.grad(u_x, x, grad_outputs=torch.ones_like(u_x), create_graph=True)[0]

    f = u_t + u * u_x - (0.01 / np.pi) * u_xx
    return f


def u_x_model(u_net, x, t):
    """Returns u and its first derivative u_x"""
    x.requires_grad_(True)
    t.requires_grad_(True)
    u = u_net(torch.cat([x, t], dim=1))
    u_x = torch.autograd.grad(u, x, grad_outputs=torch.ones_like(u), create_graph=True)[0]
    return u, u_x

# --- Training Loop ---
def compute_loss():
    f_pred = f_model(u_model, x_f, t_f)
    u0_pred = u_model(torch.cat([x0, t0], 1))
    u_lb_pred, _ = u_x_model(u_model, x_lb, tb)
    u_ub_pred, _ = u_x_model(u_model, x_ub, tb)

    mse_0 = torch.mean((u_weights * (u0 - u0_pred)) ** 2)
    mse_b = torch.mean(u_lb_pred ** 2) + torch.mean(u_ub_pred ** 2)
    mse_f = torch.mean((col_weights * f_pred) ** 2)
    loss = torch.sqrt(mse_0 + mse_b + mse_f)
    #loss = torch.log(mse_0 + mse_b + mse_f)
    #loss = mse_0 + mse_b + mse_f
    return loss, mse_0, mse_f

# --- Data Preparation ---
lb = np.array([-1.0, 0.0])
ub = np.array([1.0, 1.0])

N0 = 100
N_b = 100
N_f = 12000
adam_epoch = 12000
layer_sizes = [2, 20, 20, 20, 20, 20, 20, 1]

# Load data
data = scipy.io.loadmat('burgers_shock.mat')
t_raw = data['t'].flatten()[:, None]
x_raw = data['x'].flatten()[:, None]
Exact_u = np.real(data['usol'])

# IC points
idx_x = np.random.choice(x_raw.shape[0], N0, replace=False)
x0 = torch.tensor(x_raw[idx_x, :], dtype=torch.float32).to(device)
t0 = torch.zeros_like(x0).to(device)
u0 = torch.tensor(Exact_u[idx_x, 0:1], dtype=torch.float32).to(device)

# BC points
idx_t = np.random.choice(t_raw.shape[0], N_b, replace=False)
tb = torch.tensor(t_raw[idx_t, :], dtype=torch.float32).to(device)
x_lb = torch.ones_like(tb).to(device) * lb[0]
x_ub = torch.ones_like(tb).to(device) * ub[0]

# Collocation points
X_f_np = lb + (ub - lb) * lhs(2, N_f)
x_f = torch.tensor(X_f_np[:, 0:1], dtype=torch.float32).to(device)
t_f = torch.tensor(X_f_np[:, 1:2], dtype=torch.float32).to(device)

# Adaptive weights as learnable parameters
col_weights = nn.Parameter(torch.ones((N_f, 1), device=device)*10)
u_weights = nn.Parameter(torch.rand((N0, 1), device=device))

u_model = PINN(layer_sizes).to(device)

# Optimizers
optimizer_adam = torch.optim.Adam(u_model.parameters(), lr=0.0001)
optimizer_weights = torch.optim.Adam([col_weights, u_weights], lr=0.005)

# --- Loss Tracking Lists ---
total_loss_history = []

#Training begin
print("Starting Adam training...")
start_time = time.time()
u_model.train()

for epoch in range(adam_epoch):
    optimizer_adam.zero_grad()
    optimizer_weights.zero_grad()

    total_loss, mse_0, mse_f = compute_loss()
    total_loss.backward()

    # Invert gradients for weights to maximize loss w.r.t weights (min-max game)
    col_weights.grad *= -1
    u_weights.grad *= -1

    optimizer_adam.step()
    optimizer_weights.step()

    total_loss_history.append(total_loss.item())


    if epoch % 1000 == 0:
        elasped = time.time() - start_time
        print( f"It: {epoch}, Time: {elasped:6.2f}s, "
              f"Loss: {total_loss.item():.4e}, "
              f"MSE_0: {mse_0.item():.4e}, "
              f"MSE_f: {mse_f.item():.4e}")
        start_time=time.time()

# L-BFGS training
print("Starting L-BFGS training...")
optimizer_lbfgs = torch.optim.LBFGS(
    u_model.parameters(),
    lr=0.8,
    max_iter=10000,
    history_size=50,
    line_search_fn="strong_wolfe"
)


def closure():
    optimizer_lbfgs.zero_grad()
    loss_val, _, _ = compute_loss()
    loss_val.backward()

    total_loss_history.append(loss_val.item())

    return loss_val

optimizer_lbfgs.step(closure)

# --- Prediction and Plotting ---
u_model.eval()
X, T = np.meshgrid(x_raw, t_raw)
X_star = np.hstack((X.flatten()[:, None], T.flatten()[:, None]))
X_star_torch = torch.tensor(X_star, dtype=torch.float32).to(device)

u_pred_torch = u_model(X_star_torch)
f_pred_torch = f_model(u_model, X_star_torch[:, 0:1], X_star_torch[:, 1:2])

u_pred = u_pred_torch.detach().cpu().numpy()
f_u_pred = f_pred_torch.detach().cpu().numpy()
u_star = Exact_u.T.flatten()[:, None]

L2_error_u = np.linalg.norm(u_star - u_pred, 2) / np.linalg.norm(u_star, 2)
print('L2 Error u: %e' % L2_error_u)

# Reshape for plotting
U_pred = griddata(X_star, u_pred.flatten(), (X, T), method='cubic')
FU_pred = griddata(X_star, f_u_pred.flatten(), (X, T), method='cubic')

######################################################################
############################# Plotting ###############################
######################################################################

x_raw_np = x_raw
t_raw_np = t_raw
x0_np = x0.detach().cpu().numpy()
tb_np = tb.detach().cpu().numpy()

X0 = np.concatenate((x0_np, 0*x0_np), 1)
X_lb = np.concatenate((0*tb_np + lb[0], tb_np), 1)
X_ub = np.concatenate((0*tb_np + ub[0], tb_np), 1)
X_u_train = np.vstack([X0, X_lb, X_ub])

fig = plt.figure(figsize=(13, 10))
ax = fig.add_subplot(111)
ax.axis('off')

####### Row 0: u(t,x) ##################
# 使用gridspec，但确保不重叠
gs0 = gridspec.GridSpec(1, 1, figure=fig)
gs0.update(top=1-0.06, bottom=1-1/3, left=0.15, right=0.85)
ax0 = fig.add_subplot(gs0[0])
h = ax0.imshow(U_pred.T, interpolation='nearest', cmap='YlGnBu',
              extent=[lb[1], ub[1], lb[0], ub[0]],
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
ax1.set_title('$t = %.2f$' % (t_raw[25]), fontsize=10)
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
ax2.set_title('$t = %.2f$' % (t_raw[50]), fontsize=10)
ax2.legend(loc='upper center', bbox_to_anchor=(0.5, -0.3), ncol=5, frameon=False)

ax3 = fig.add_subplot(gs1[0, 2])
ax3.plot(x_raw, Exact_u[:,75], 'b-', linewidth=2, label='Exact')
ax3.plot(x_raw, U_pred[75,:], 'r--', linewidth=2, label='Prediction')
ax3.set_xlabel('$x$')
ax3.set_ylabel('$u(t,x)$')
ax3.axis('square')
ax3.set_xlim([-1.1,1.1])
ax3.set_ylim([-1.1,1.1])
ax3.set_title('$t = %.2f$' % (t_raw[75]), fontsize=10)

plt.show()

#1.show u_pred across domain
fig, ax = plt.subplots()

ec = plt.imshow(U_pred.T, interpolation='nearest', cmap='rainbow',
            extent=[0.0, 1.0, -1.0, 1.0],
            origin='lower', aspect='auto')

ax.autoscale_view()
ax.set_xlabel('$t$')
ax.set_ylabel('$x$')
cbar = plt.colorbar(ec)
cbar.set_label('$u(x,t)$')
plt.title("Predicted $u(x,t)$",fontdict = {'fontsize': 14})
plt.show()

# 2.Show F_U_pred across domain, should be close to 0
ec = plt.imshow(FU_pred.T, interpolation='nearest', cmap='rainbow',
            extent=[0.0, math.pi/2, -5.0, 5.0],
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
                extent=[lb[1], ub[1], lb[0], ub[0]],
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
plt.axvline(x=adam_epoch, color='red', linestyle='--', alpha=0.6, label='Optimizer Switch (Adam to L-BFGS)')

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

