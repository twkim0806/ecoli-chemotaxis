import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------------
# 1. 3D 물리 및 화학주성 파라미터
# ---------------------------------------------------------
v = 30.0
dt = 0.05
total_time = 60.0
lambda_0 = 1.0
D_r = 0.06
tumble_mean = np.deg2rad(68.0)
tumble_std = np.deg2rad(36.0)

tau_m = 4.0
chi = 20.0
food_center = np.array([120.0, 120.0, 120.0])
sigma_food = 130.0

def food_concentration_3d(pos):
    # pos shape: (N, 3)
    r2 = np.sum((pos - food_center)**2, axis=1)
    return np.exp(-r2 / (2 * sigma_food**2))

def random_unit_vectors(n):
    vec = np.random.randn(n, 3)
    return vec / np.linalg.norm(vec, axis=1, keepdims=True)

def orthonormal_basis(u):
    """단위 벡터 u에 수직인 두 단위 벡터 e1, e2 반환"""
    ref = np.zeros_like(u)
    use_x = np.abs(u[:, 2]) > 0.9
    ref[~use_x, 2] = 1.0
    ref[use_x, 0] = 1.0

    e1 = np.cross(u, ref)
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(u, e1)
    return e1, e2

steps = int(total_time / dt)
t = np.arange(steps) * dt
n_bacteria = 300

def simulate_3d(n_cells, use_chemotaxis=True):
    pos = np.zeros((n_cells, steps, 3))
    u = random_unit_vectors(n_cells)
    m = np.full(n_cells, food_concentration_3d(np.zeros((1, 3)))[0])
    rot_noise_std = np.sqrt(2 * D_r * dt)

    for i in range(1, steps):
        c = food_concentration_3d(pos[:, i - 1, :])
        if use_chemotaxis:
            signal = c - m
            m += (c - m) * (dt / tau_m)
            lam = np.clip(lambda_0 * np.exp(-chi * signal),
                          0.05 * lambda_0, 3.0 * lambda_0)
        else:
            lam = lambda_0

        e1, e2 = orthonormal_basis(u)

        # 1) 3D 텀블: 원뿔 각도 68도, 방위각 무작위
        tumble_mask = np.random.rand(n_cells) < (lam * dt)
        n_tumble = np.sum(tumble_mask)
        if n_tumble > 0:
            alpha = np.random.normal(tumble_mean, tumble_std, size=n_tumble)[:, None]
            phi = np.random.uniform(0, 2 * np.pi, size=n_tumble)[:, None]
            u_t = (np.cos(alpha) * u[tumble_mask] +
                   np.sin(alpha) * (np.cos(phi) * e1[tumble_mask] + np.sin(phi) * e2[tumble_mask]))
            u[tumble_mask] = u_t / np.linalg.norm(u_t, axis=1, keepdims=True)

        # 2) 3D 회전 확산 (접평면 두 축 방향)
        e1, e2 = orthonormal_basis(u)
        xi1 = np.random.randn(n_cells, 1)
        xi2 = np.random.randn(n_cells, 1)
        u = u + rot_noise_std * (xi1 * e1 + xi2 * e2)
        u /= np.linalg.norm(u, axis=1, keepdims=True)

        # 3) 위치 업데이트
        pos[:, i, :] = pos[:, i - 1, :] + v * u * dt

    return pos

# ---------------------------------------------------------
# 2. 시뮬레이션 실행 및 시각화
# ---------------------------------------------------------
np.random.seed(42)
pos_blind = simulate_3d(n_bacteria, use_chemotaxis=False)
pos_smart = simulate_3d(n_bacteria, use_chemotaxis=True)

dist_blind = np.linalg.norm(pos_blind - food_center, axis=2)
dist_smart = np.linalg.norm(pos_smart - food_center, axis=2)

fig = plt.figure(figsize=(13, 5.8))

# 왼쪽: 3D 궤적 (대표 4마리)
ax1 = fig.add_subplot(121, projection='3d')
for k in range(4):
    ax1.plot(pos_smart[k, :, 0], pos_smart[k, :, 1], pos_smart[k, :, 2], lw=1.2, alpha=0.85)
ax1.scatter(0, 0, 0, color='black', s=60, label='Start (0, 0, 0)')
ax1.scatter(*food_center, color='red', marker='*', s=220, label='Food peak')
ax1.set_title('3D E. coli Chemotaxis (4 cells, 60 s)')
ax1.set_xlabel('x (μm)')
ax1.set_ylabel('y (μm)')
ax1.set_zlabel('z (μm)')
ax1.legend()

# 오른쪽: 3D 먹이 중심까지 거리 비교 (평균 + 중앙값)
ax2 = fig.add_subplot(122)
ax2.plot(t, np.mean(dist_blind, axis=0), color='tab:blue', lw=2, label='Blind (mean)')
ax2.plot(t, np.median(dist_blind, axis=0), color='tab:blue', lw=2, ls='--', label='Blind (median)')
ax2.plot(t, np.mean(dist_smart, axis=0), color='tab:orange', lw=2, label=f'Chemotaxis χ={chi:.0f} (mean)')
ax2.plot(t, np.median(dist_smart, axis=0), color='tab:orange', lw=2, ls='--', label=f'Chemotaxis χ={chi:.0f} (median)')
ax2.set_title(f'3D Distance to Food Peak (N={n_bacteria})')
ax2.set_xlabel('Time (s)')
ax2.set_ylabel('Distance to food (μm)')
ax2.grid(alpha=0.3)
ax2.legend()

plt.tight_layout()
plt.show()