import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------------
# 1. 공통 파라미터
# ---------------------------------------------------------
v = 30.0
dt = 0.05
total_time = 60.0
lambda_0 = 1.0
D_r = 0.06
tumble_mean = np.deg2rad(68.0)
tumble_std = np.deg2rad(36.0)
tau_m = 4.0

food_center = np.array([150.0, 150.0])
sigma_food = 120.0

def food_concentration(x, y):
    r2 = (x - food_center[0])**2 + (y - food_center[1])**2
    return np.exp(-r2 / (2 * sigma_food**2))

steps = int(total_time / dt)
t = np.arange(steps) * dt
n_bacteria = 300

def simulate(n_cells, chi):
    x = np.zeros((n_cells, steps))
    y = np.zeros((n_cells, steps))
    angle = np.random.uniform(0, 2 * np.pi, size=n_cells)
    m = np.full(n_cells, food_concentration(0.0, 0.0))
    rot_noise_std = np.sqrt(2 * D_r * dt)

    for i in range(1, steps):
        c = food_concentration(x[:, i - 1], y[:, i - 1])
        signal = c - m
        m += (c - m) * (dt / tau_m)

        lam = lambda_0 * np.exp(-chi * signal)
        lam = np.clip(lam, 0.05 * lambda_0, 3.0 * lambda_0)

        tumble_mask = np.random.rand(n_cells) < (lam * dt)
        n_tumble = np.sum(tumble_mask)
        if n_tumble > 0:
            turn = np.random.normal(tumble_mean, tumble_std, size=n_tumble)
            sign = np.random.choice([-1.0, 1.0], size=n_tumble)
            angle[tumble_mask] += sign * turn

        angle += rot_noise_std * np.random.randn(n_cells)
        x[:, i] = x[:, i - 1] + v * np.cos(angle) * dt
        y[:, i] = y[:, i - 1] + v * np.sin(angle) * dt

    return x, y

# ---------------------------------------------------------
# 2. chi 값별 시뮬레이션 및 그래프
# ---------------------------------------------------------
chi_values = [0.0, 8.0, 25.0]
colors = ['tab:blue', 'tab:orange', 'tab:green']

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

for idx, chi in enumerate(chi_values):
    np.random.seed(42)
    x, y = simulate(n_bacteria, chi)
    dist = np.hypot(x - food_center[0], y - food_center[1])

    mean_d = np.mean(dist, axis=0)
    median_d = np.median(dist, axis=0)
    label_base = f'χ = {chi:.0f}' if chi > 0 else 'χ = 0 (Blind)'

    axes[0].plot(t, mean_d, color=colors[idx], lw=2, label=f'{label_base} (mean)')
    axes[0].plot(t, median_d, color=colors[idx], lw=2, ls='--', alpha=0.8, label=f'{label_base} (median)')

    # 오른쪽: 마지막 시점(t=60s) 먹이까지 거리 분포
    axes[1].hist(dist[:, -1], bins=30, range=(0, 600), alpha=0.45,
                 color=colors[idx], label=label_base, density=True)

axes[0].set_title(f'Mean vs Median Distance to Food (N={n_bacteria})')
axes[0].set_xlabel('Time (s)')
axes[0].set_ylabel('Distance to food (μm)')
axes[0].grid(alpha=0.3)
axes[0].legend(fontsize=8.5)

axes[1].set_title('Final Distance Distribution (t = 60 s)')
axes[1].set_xlabel('Distance to food (μm)')
axes[1].set_ylabel('Probability density')
axes[1].grid(alpha=0.3)
axes[1].legend()

plt.tight_layout()
plt.show()