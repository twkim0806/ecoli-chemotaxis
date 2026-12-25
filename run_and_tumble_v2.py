import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------------
# 1. 공통 물리 파라미터 (Berg & Brown 1972 기준)
# ---------------------------------------------------------
v = 30.0          # 수영 속도 (μm/s)
dt = 0.05         # 시간 간격 (s)
total_time = 60.0 # 총 시뮬레이션 시간 (s)
lambda_0 = 1.0    # 평균 텀블 빈도 (1/s)

# 실제 물리 파라미터 (v2용)
D_r = 0.06                      # 회전 확산 계수 (rad^2/s)
tumble_mean = np.deg2rad(68.0)  # 평균 텀블 각도 (68도 -> 라디안)
tumble_std = np.deg2rad(36.0)   # 표준편차 (36도 -> 라디안)

steps = int(total_time / dt)
t = np.arange(steps) * dt
n_bacteria = 500  # MSD를 매끄럽게 구하기 위한 대장균 마릿수

def simulate(n_cells, use_physics=False):
    """
    use_physics=False: v1 (회전 확산 없음, 완전 무작위 텀블)
    use_physics=True : v2 (회전 확산 D_r, 평균 68도 텀블)
    """
    x = np.zeros((n_cells, steps))
    y = np.zeros((n_cells, steps))
    angle = np.random.uniform(0, 2 * np.pi, size=n_cells)
    
    # 회전 확산 한 스텝당 표준편차: sqrt(2 * D_r * dt)
    rot_noise_std = np.sqrt(2 * D_r * dt)

    for i in range(1, steps):
        # 1) 텀블 발생 여부 판단
        tumble_mask = np.random.rand(n_cells) < (lambda_0 * dt)
        n_tumble = np.sum(tumble_mask)

        if n_tumble > 0:
            if use_physics:
                # 68도 근처의 크기 + 좌/우 무작위 부호
                turn = np.random.normal(tumble_mean, tumble_std, size=n_tumble)
                sign = np.random.choice([-1.0, 1.0], size=n_tumble)
                angle[tumble_mask] += sign * turn
            else:
                # 완전 무작위 방향 전환
                angle[tumble_mask] = np.random.uniform(0, 2 * np.pi, size=n_tumble)

        # 2) 직진 중 회전 브라운 운동 적용 (v2만)
        if use_physics:
            angle += rot_noise_std * np.random.randn(n_cells)

        # 3) 위치 업데이트
        x[:, i] = x[:, i - 1] + v * np.cos(angle) * dt
        y[:, i] = y[:, i - 1] + v * np.sin(angle) * dt

    return x, y

# ---------------------------------------------------------
# 2. 시뮬레이션 실행 (재현성을 위해 시드 고정 가능)
# ---------------------------------------------------------
np.random.seed(42)
x_v1, y_v1 = simulate(n_bacteria, use_physics=False)
x_v2, y_v2 = simulate(n_bacteria, use_physics=True)

# 평균제곱변위 MSD = <x^2 + y^2>
msd_v1 = np.mean(x_v1**2 + y_v1**2, axis=0)
msd_v2 = np.mean(x_v2**2 + y_v2**2, axis=0)

# 2D 이론적 유효확산계수: D_eff = v^2 / (2 * [lambda_0 * (1 - <cos(alpha)>) + D_r])
cos_alpha_v2 = np.mean(np.cos(np.random.normal(tumble_mean, tumble_std, size=100000)))
D_eff_v1 = v**2 / (2 * lambda_0)
D_eff_v2 = v**2 / (2 * (lambda_0 * (1 - cos_alpha_v2) + D_r))

print(f"이론 D_eff (v1, 완전 랜덤)      : {D_eff_v1:.1f} μm^2/s")
print(f"이론 D_eff (v2, D_r + 68도 텀블): {D_eff_v2:.1f} μm^2/s")

# ---------------------------------------------------------
# 3. 그래프 그리기
# ---------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))

# 왼쪽: 대표 1마리 궤적 (앞 30초)
cut = int(30.0 / dt)
axes[0].plot(x_v1[0, :cut], y_v1[0, :cut], alpha=0.8, lw=1.3, label='v1: Uniform, No $D_r$')
axes[0].plot(x_v2[0, :cut], y_v2[0, :cut], alpha=0.8, lw=1.3, label='v2: $68^\\circ$ Tumble + $D_r$')
axes[0].scatter(0, 0, color='black', s=50, zorder=5, label='Start')
axes[0].set_title('Single Trajectory (30 s)')
axes[0].set_xlabel('x (μm)')
axes[0].set_ylabel('y (μm)')
axes[0].axis('equal')
axes[0].grid(alpha=0.3)
axes[0].legend()

# 오른쪽: 500마리 MSD 비교 + 이론 직선
axes[1].plot(t, msd_v1, label='v1 simulation', lw=2)
axes[1].plot(t, 4 * D_eff_v1 * t, '--', color='tab:blue', alpha=0.7, label=f'v1 theory ($4D_{{eff}}t$)')
axes[1].plot(t, msd_v2, label='v2 simulation', lw=2)
axes[1].plot(t, 4 * D_eff_v2 * t, '--', color='tab:orange', alpha=0.7, label=f'v2 theory ($4D_{{eff}}t$)')
axes[1].set_title(f'Mean Squared Displacement (N={n_bacteria})')
axes[1].set_xlabel('Time (s)')
axes[1].set_ylabel('MSD $\\langle r^2(t) \\rangle$ ($\\mu m^2$)')
axes[1].grid(alpha=0.3)
axes[1].legend()

plt.tight_layout()
plt.show()