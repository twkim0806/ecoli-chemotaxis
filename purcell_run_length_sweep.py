import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------------
# 1. 공통 물리 파라미터 (3D)
# ---------------------------------------------------------
v = 30.0                         # 유영 속도 (μm/s)
dt = 0.05                        # 시간 간격 (s)
total_time = 100.0               # 시뮬레이션 시간 (s)
steps = int(total_time / dt)

tumble_mean = np.deg2rad(68.0)
tumble_std = np.deg2rad(36.0)

tau_m = 4.0                      # 기억 시간 상수 (s)
chi = 15.0                       # 민감도
grad_x = 0.002                   # +x 방향 일정한 농도 기울기 (1/μm)
n_cells = 250                    # 조건당 대장균 수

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

def simulate_baseline_length(L0, D_r=0.06, noise_std=0.15):
    """
    L0 : 기본 직진 거리 (μm) -> lambda_0 = v / L0
    실제 대장균(Wild-type, 비대칭) 규칙으로 표류 속도 v_x 계산
    """
    lambda_0 = v / L0
    pos = np.zeros((n_cells, 3))
    u = random_unit_vectors(n_cells)
    m = np.zeros(n_cells)
    rot_noise_std = np.sqrt(2 * D_r * dt) if D_r > 0 else 0.0

    for _ in range(1, steps):
        c_true = grad_x * pos[:, 0]
        c_meas = c_true + (np.random.normal(0.0, noise_std, size=n_cells) if noise_std > 0 else 0.0)

        signal = c_meas - m
        m += (c_meas - m) * (dt / tau_m)

        # Wild-type 비대칭 규칙
        lam = np.clip(lambda_0 * np.exp(-chi * np.maximum(0.0, signal)),
                      0.05 * lambda_0, lambda_0)

        # 높은 lambda_0(짧은 L0)에서도 정확한 포아송 확률: 1 - exp(-lam * dt)
        p_tumble = 1.0 - np.exp(-lam * dt)
        tumble_mask = np.random.rand(n_cells) < p_tumble
        n_tumble = int(np.sum(tumble_mask))

        if n_tumble > 0:
            e1, e2 = orthonormal_basis(u[tumble_mask])
            alpha = np.clip(np.random.normal(tumble_mean, tumble_std, size=n_tumble), 0, np.pi)[:, None]
            phi = np.random.uniform(0, 2 * np.pi, size=n_tumble)[:, None]
            u_t = (np.cos(alpha) * u[tumble_mask] +
                   np.sin(alpha) * (np.cos(phi) * e1 + np.sin(phi) * e2))
            u[tumble_mask] = u_t / np.linalg.norm(u_t, axis=1, keepdims=True)

        # 3D 회전 확산
        if D_r > 0:
            e1, e2 = orthonormal_basis(u)
            xi1 = np.random.randn(n_cells, 1)
            xi2 = np.random.randn(n_cells, 1)
            u = u + rot_noise_std * (xi1 * e1 + xi2 * e2)
            u /= np.linalg.norm(u, axis=1, keepdims=True)

        pos += v * u * dt

    return np.mean(pos[:, 0]) / total_time

# ---------------------------------------------------------
# 2. 기본 직진 거리 L0 스윕 실행
# ---------------------------------------------------------
L0_list = [5, 10, 15, 20, 30, 45, 60, 100, 180]

drift_clean = []      # D_r = 0.06, noise = 0.0
drift_noisy = []      # D_r = 0.06, noise = 0.15 (현실 조건)
drift_no_dr = []      # D_r = 0.00, noise = 0.15 (회전 확산 제거)
drift_high_dr = []    # D_r = 0.25, noise = 0.15 (강한 회전 확산)

print(f"{'L0 (μm)':>7} | {'No Noise':>9} | {'Real (Dr=0.06)':>14} | {'No Dr (0.0)':>11} | {'High Dr (0.25)':>14}")
print("-" * 68)

for L0 in L0_list:
    np.random.seed(42)
    v_clean = simulate_baseline_length(L0, D_r=0.06, noise_std=0.0)
    np.random.seed(42)
    v_noisy = simulate_baseline_length(L0, D_r=0.06, noise_std=0.15)
    np.random.seed(42)
    v_nodr  = simulate_baseline_length(L0, D_r=0.0,  noise_std=0.15)
    np.random.seed(42)
    v_hidr  = simulate_baseline_length(L0, D_r=0.25, noise_std=0.15)

    drift_clean.append(v_clean)
    drift_noisy.append(v_noisy)
    drift_no_dr.append(v_nodr)
    drift_high_dr.append(v_hidr)

    print(f"{L0:7d} | {v_clean:+9.2f} | {v_noisy:+14.2f} | {v_nodr:+11.2f} | {v_hidr:+14.2f}")

# ---------------------------------------------------------
# 3. 시각화
# ---------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))

# 왼쪽: 노이즈 유무에 따른 최적 직진 거리
ax1.plot(L0_list, drift_clean, 'o--', color='tab:gray', lw=1.8, label='No sensing noise (σ=0)')
ax1.plot(L0_list, drift_noisy, 'o-', color='tab:blue', lw=2.2, label='With noise (σ=0.15, Real E. coli)')
ax1.axvline(30.0, color='tab:red', ls=':', lw=1.6, label='Purcell / E. coli baseline (30 μm)')
ax1.set_xscale('log')
ax1.set_xticks(L0_list)
ax1.get_xaxis().set_major_formatter(plt.ScalarFormatter())
ax1.set_xlabel('Baseline run length, L0 = v / λ0 (μm, log scale)')
ax1.set_ylabel('Drift velocity toward food, v_x (μm/s)')
ax1.set_title('Optimal Baseline Run Length (Purcell Hypothesis)')
ax1.grid(True, which='both', alpha=0.3)
ax1.legend()

# 오른쪽: 회전 확산(D_r)이 최적 직진 거리에 미치는 영향
ax2.plot(L0_list, drift_no_dr,   '^-', color='tab:green',  lw=2.0, label='No rotational diffusion (D_r = 0)')
ax2.plot(L0_list, drift_noisy,   'o-', color='tab:blue',   lw=2.2, label='Real water (D_r = 0.06)')
ax2.plot(L0_list, drift_high_dr, 's-', color='tab:orange', lw=2.0, label='Strong rot. noise (D_r = 0.25)')
ax2.axvline(30.0, color='tab:red', ls=':', lw=1.6, label='E. coli baseline (30 μm)')
ax2.set_xscale('log')
ax2.set_xticks(L0_list)
ax2.get_xaxis().set_major_formatter(plt.ScalarFormatter())
ax2.set_xlabel('Baseline run length, L0 = v / λ0 (μm, log scale)')
ax2.set_ylabel('Drift velocity toward food, v_x (μm/s)')
ax2.set_title('Why Too-Long Runs Fail: Role of Rotational Diffusion')
ax2.grid(True, which='both', alpha=0.3)
ax2.legend()

plt.tight_layout()
plt.savefig('purcell_run_length_sweep.png', dpi=150)
plt.show()