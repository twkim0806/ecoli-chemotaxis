import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------------
# 1. 물리 및 화학주성 파라미터 (3D)
# ---------------------------------------------------------
v = 30.0                         # 유영 속도 (μm/s)
dt = 0.05                        # 시간 간격 (s)
total_time = 120.0               # 총 시뮬레이션 시간 (s)
burn_in = 15.0                   # 초기 적응 안정화 구간 (측정 제외)

lambda_0 = 1.0                   # 기본 텀블 빈도 (1/s -> 평균 직진 시간 1.0 s)
D_r = 0.06                       # 회전 확산 계수 (rad^2/s)
tumble_mean = np.deg2rad(68.0)   # Berg & Brown (1972) 평균 텀블 각도
tumble_std = np.deg2rad(36.0)

tau_m = 4.0                      # 기억(적응) 시간 상수 (s)
chi = 15.0                       # 민감도
grad_x = 0.002                   # +x 방향 일정한 농도 기울기 (1/μm)

n_cells = 500
steps = int(total_time / dt)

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

def simulate_run_times(n, use_gradient=True):
    pos = np.zeros((n, 3))
    u = random_unit_vectors(n)
    m = np.zeros(n)              # 초기 농도 c(0) = 0
    rot_noise_std = np.sqrt(2 * D_r * dt)

    run_start_t = np.zeros(n)
    run_start_x = np.zeros(n)

    runs_up = []
    runs_down = []

    for i in range(1, steps):
        t = i * dt
        c = grad_x * pos[:, 0] if use_gradient else np.zeros(n)

        if use_gradient:
            signal = c - m
            m += (c - m) * (dt / tau_m)
            # Berg & Brown (1972) 실제 대장균(Wild-type) 비대칭 규칙:
            # signal > 0 일 때만 텀블 감소, signal <= 0 이면 lambda_0 유지
            lam = np.clip(lambda_0 * np.exp(-chi * np.maximum(0.0, signal)),
                          0.05 * lambda_0, lambda_0)
        else:
            lam = np.full(n, lambda_0)

        # 1) 텀블 발생 체크 및 직진 시간 기록
        tumble_mask = np.random.rand(n) < (lam * dt)
        n_tumble = np.sum(tumble_mask)

        if n_tumble > 0:
            if t > burn_in:
                durations = t - run_start_t[tumble_mask]
                dx = pos[tumble_mask, 0] - run_start_x[tumble_mask]
                runs_up.extend(durations[dx > 0])
                runs_down.extend(durations[dx <= 0])

            # 새 Run 시작점 갱신
            run_start_t[tumble_mask] = t
            run_start_x[tumble_mask] = pos[tumble_mask, 0]

            # 3D 텀블 (평균 68도 원뿔 회전)
            e1, e2 = orthonormal_basis(u[tumble_mask])
            alpha = np.clip(np.random.normal(tumble_mean, tumble_std, size=n_tumble), 0, np.pi)[:, None]
            phi = np.random.uniform(0, 2 * np.pi, size=n_tumble)[:, None]
            u_t = (np.cos(alpha) * u[tumble_mask] +
                   np.sin(alpha) * (np.cos(phi) * e1 + np.sin(phi) * e2))
            u[tumble_mask] = u_t / np.linalg.norm(u_t, axis=1, keepdims=True)

        # 2) 3D 회전 확산
        e1, e2 = orthonormal_basis(u)
        xi1 = np.random.randn(n, 1)
        xi2 = np.random.randn(n, 1)
        u = u + rot_noise_std * (xi1 * e1 + xi2 * e2)
        u /= np.linalg.norm(u, axis=1, keepdims=True)

        # 3) 위치 이동
        pos += v * u * dt

    drift_v = np.mean(pos[:, 0]) / total_time
    return np.array(runs_up), np.array(runs_down), drift_v

# ---------------------------------------------------------
# 2. 시뮬레이션 실행 (먹이 없음 vs 일정한 기울기)
# ---------------------------------------------------------
np.random.seed(42)
blind_up, blind_down, v_blind = simulate_run_times(n_cells, use_gradient=False)
blind_all = np.concatenate([blind_up, blind_down])

wt_up, wt_down, v_wt = simulate_run_times(n_cells, use_gradient=True)

print(f"[Blind]     mean run = {np.mean(blind_all):.3f} s | drift v_x = {v_blind:+.2f} μm/s")
print(f"[WT Down]   mean run = {np.mean(wt_down):.3f} s  (n={len(wt_down)})")
print(f"[WT Up]     mean run = {np.mean(wt_up):.3f} s  (n={len(wt_up)}) | drift v_x = {v_wt:+.2f} μm/s")

# ---------------------------------------------------------
# 3. Berg & Brown (1972) 스타일 시각화 (Semi-log 분포 + 평균 비교)
# ---------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

bins = np.linspace(0, 8.0, 33)  # 0.25초 간격
centers = 0.5 * (bins[:-1] + bins[1:])

def plot_semilog(ax, data, label, color, marker, ls='-'):
    counts, _ = np.histogram(data, bins=bins, density=True)
    valid = counts > 0
    ax.plot(centers[valid], counts[valid], marker=marker, linestyle=ls,
            color=color, label=label, markersize=4.5, linewidth=1.6)

plot_semilog(ax1, blind_all, f'No gradient (mean={np.mean(blind_all):.2f}s)', 'gray', 'o', '--')
plot_semilog(ax1, wt_down,   f'Down-gradient (mean={np.mean(wt_down):.2f}s)', 'tab:orange', 's', '-')
plot_semilog(ax1, wt_up,     f'Up-gradient (mean={np.mean(wt_up):.2f}s)', 'tab:blue', '^', '-')

ax1.set_yscale('log')
ax1.set_xlabel('Run duration (s)')
ax1.set_ylabel('Probability density (log scale)')
ax1.set_title('Run-time Distribution (Berg & Brown 1972 Repro)')
ax1.grid(True, which='both', alpha=0.3)
ax1.legend()

# 오른쪽: 평균 직진 시간 막대 그래프
labels = ['No gradient\n(Blind)', 'Down-gradient\n(Δx ≤ 0)', 'Up-gradient\n(Δx > 0)']
means = [np.mean(blind_all), np.mean(wt_down), np.mean(wt_up)]
bars = ax2.bar(labels, means, color=['gray', 'tab:orange', 'tab:blue'], alpha=0.85, width=0.55)

for bar, val in zip(bars, means):
    ax2.text(bar.get_x() + bar.get_width()/2, val + 0.04, f'{val:.2f} s',
             ha='center', va='bottom', fontsize=10.5, fontweight='bold')

ax2.set_ylabel('Mean run duration (s)')
ax2.set_title(f'Asymmetric Response (Drift v_x = {v_wt:+.2f} μm/s)')
ax2.set_ylim(0, max(means) * 1.2)
ax2.grid(True, axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('berg_brown_1972_repro.png', dpi=150)
plt.show()