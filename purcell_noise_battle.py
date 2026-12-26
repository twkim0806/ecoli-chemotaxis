import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------------
# 1. 공통 물리 파라미터 (3D)
# ---------------------------------------------------------
v = 30.0                         # 유영 속도 (μm/s)
dt = 0.05                        # 시간 간격 (s)
total_time = 100.0               # 시뮬레이션 시간 (s)
steps = int(total_time / dt)

lambda_0 = 1.0                   # 기본 텀블 빈도 (1/s -> 기본 직진 거리 30 μm)
D_r = 0.06                       # 회전 확산 계수 (rad^2/s)
tumble_mean = np.deg2rad(68.0)
tumble_std = np.deg2rad(36.0)

tau_m = 4.0                      # 기억 시간 상수 (s)
chi = 15.0                       # 민감도
grad_x = 0.002                   # +x 방향 일정한 농도 기울기 (1/μm)
n_cells = 300                    # 조건당 대장균 수

def random_unit_vectors(n):
    vec = np.random.randn(n, 3)
    return vec / np.linalg.norm(vec, axis=1, keepdims=True)

def orthonormal_basis(u):
    ref = np.zeros_like(u)
    use_x = np.abs(u[:, 2]) > 0.9
    ref[~use_x, 2] = 1.0
    ref[use_x, 0] = 1.0

    e1 = np.cross(u, ref)
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(u, e1)
    return e1, e2

def run_battle(n, mode='wt', noise_std=0.0):
    """
    mode = 'wt'     : 실제 대장균 (비대칭, signal <= 0 이면 lambda_0 유지)
    mode = 'mutant' : 성급한 돌연변이 (대칭, signal < 0 이면 최대 5*lambda_0 까지 텀블 가속)
    """
    pos = np.zeros((n, 3))
    u = random_unit_vectors(n)
    m = np.zeros(n)
    rot_noise_std = np.sqrt(2 * D_r * dt)
    total_tumbles = 0

    for _ in range(1, steps):
        c_true = grad_x * pos[:, 0]
        # 수용체 측정 잡음 추가 (실제 대장균은 노이즈가 섞인 c_meas만 알 수 있음)
        c_meas = c_true + np.random.normal(0.0, noise_std, size=n)

        signal = c_meas - m
        m += (c_meas - m) * (dt / tau_m)

        if mode == 'wt':
            lam = np.clip(lambda_0 * np.exp(-chi * np.maximum(0.0, signal)),
                          0.05 * lambda_0, lambda_0)
        else:
            lam = np.clip(lambda_0 * np.exp(-chi * signal),
                          0.05 * lambda_0, 5.0 * lambda_0)

        # 1) 텀블
        tumble_mask = np.random.rand(n) < (lam * dt)
        n_tumble = int(np.sum(tumble_mask))
        total_tumbles += n_tumble

        if n_tumble > 0:
            e1, e2 = orthonormal_basis(u[tumble_mask])
            alpha = np.clip(np.random.normal(tumble_mean, tumble_std, size=n_tumble), 0, np.pi)[:, None]
            phi = np.random.uniform(0, 2 * np.pi, size=n_tumble)[:, None]
            u_t = (np.cos(alpha) * u[tumble_mask] +
                   np.sin(alpha) * (np.cos(phi) * e1 + np.sin(phi) * e2))
            u[tumble_mask] = u_t / np.linalg.norm(u_t, axis=1, keepdims=True)

        # 2) 회전 확산
        e1, e2 = orthonormal_basis(u)
        xi1 = np.random.randn(n, 1)
        xi2 = np.random.randn(n, 1)
        u = u + rot_noise_std * (xi1 * e1 + xi2 * e2)
        u /= np.linalg.norm(u, axis=1, keepdims=True)

        # 3) 위치 이동
        pos += v * u * dt

    drift_v = np.mean(pos[:, 0]) / total_time
    mean_run_time = (n * total_time) / max(total_tumbles, 1)
    mean_run_length = v * mean_run_time
    return drift_v, mean_run_length

# ---------------------------------------------------------
# 2. 노이즈 세기를 올려가며 대결 실행
# ---------------------------------------------------------
noise_levels = [0.0, 0.05, 0.10, 0.15, 0.25, 0.35, 0.50]

wt_drifts, mut_drifts = [], []
wt_runs, mut_runs = [], []

print(f"{'Noise':>6} | {'WT drift (μm/s)':>15} | {'Mutant drift':>13} | {'WT run (μm)':>11} | {'Mutant run (μm)':>15}")
print("-" * 72)

for ns in noise_levels:
    np.random.seed(42)
    dv_wt, rl_wt = run_battle(n_cells, mode='wt', noise_std=ns)
    np.random.seed(42)
    dv_mut, rl_mut = run_battle(n_cells, mode='mutant', noise_std=ns)

    wt_drifts.append(dv_wt)
    mut_drifts.append(dv_mut)
    wt_runs.append(rl_wt)
    mut_runs.append(rl_mut)

    print(f"{ns:6.2f} | {dv_wt:+15.2f} | {dv_mut:+13.2f} | {rl_wt:11.1f} | {rl_mut:15.1f}")

# ---------------------------------------------------------
# 3. 결과 시각화
# ---------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))

# 왼쪽: 노이즈에 따른 표류 속도 (누가 먹이를 더 빨리 찾는가?)
ax1.plot(noise_levels, wt_drifts, 'o-', color='tab:blue', lw=2, markersize=6, label='Wild-type (Asymmetric)')
ax1.plot(noise_levels, mut_drifts, 's--', color='tab:red', lw=2, markersize=6, label='Impatient Mutant (Symmetric)')
ax1.axhline(0, color='gray', ls=':', lw=1)
ax1.set_xlabel('Sensing noise (σ_noise)')
ax1.set_ylabel('Drift velocity toward food, v_x (μm/s)')
ax1.set_title('Chemotaxis Efficiency vs. Sensing Noise')
ax1.grid(True, alpha=0.3)
ax1.legend()

# 오른쪽: 노이즈에 따른 평균 직진 거리 (퍼셀의 30 μm 기준선 비교)
ax2.plot(noise_levels, wt_runs, 'o-', color='tab:blue', lw=2, markersize=6, label='Wild-type (Asymmetric)')
ax2.plot(noise_levels, mut_runs, 's--', color='tab:red', lw=2, markersize=6, label='Impatient Mutant (Symmetric)')
ax2.axhline(30.0, color='black', ls=':', lw=1.4, label='Baseline run length (30 μm)')
ax2.set_xlabel('Sensing noise (σ_noise)')
ax2.set_ylabel('Mean run length (μm)')
ax2.set_title('Mean Run Length Collapse under Noise')
ax2.grid(True, alpha=0.3)
ax2.legend()

plt.tight_layout()
plt.savefig('purcell_noise_battle.png', dpi=150)
plt.show()