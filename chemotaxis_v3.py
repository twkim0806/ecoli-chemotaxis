import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------------
# 1. 물리 및 생물 파라미터
# ---------------------------------------------------------
v = 30.0                         # 수영 속도 (μm/s)
dt = 0.05                        # 시간 간격 (s)
total_time = 60.0                # 총 시뮬레이션 시간 (s)
lambda_0 = 1.0                   # 기본 텀블 빈도 (1/s)
D_r = 0.06                       # 회전 확산 계수 (rad^2/s)
tumble_mean = np.deg2rad(68.0)   # 평균 텀블 각도 (68도)
tumble_std = np.deg2rad(36.0)    # 텀블 각도 표준편차 (36도)

# 화학주성(Chemotaxis) 파라미터
tau_m = 4.0                      # 기억(적응) 시간 상수 (s)
chi = 8.0                        # 화학주성 민감도 (감각 예민도)

# 먹이(화합물) 농도장: (150, 150)에 중심을 둔 가우시안 분포
food_center = np.array([150.0, 150.0])
sigma_food = 120.0               # 먹이가 퍼진 너비 (μm)

def food_concentration(x, y):
    r2 = (x - food_center[0])**2 + (y - food_center[1])**2
    return np.exp(-r2 / (2 * sigma_food**2))

steps = int(total_time / dt)
t = np.arange(steps) * dt
n_bacteria = 300

def simulate(n_cells, use_chemotaxis=True):
    x = np.zeros((n_cells, steps))
    y = np.zeros((n_cells, steps))
    angle = np.random.uniform(0, 2 * np.pi, size=n_cells)
    
    # 초기 기억 m은 출발 위치 (0, 0)의 농도로 초기화
    m = np.full(n_cells, food_concentration(0.0, 0.0))
    rot_noise_std = np.sqrt(2 * D_r * dt)

    for i in range(1, steps):
        # 1) 현재 위치의 먹이 농도 측정 및 기억 업데이트
        c = food_concentration(x[:, i - 1], y[:, i - 1])
        
        if use_chemotaxis:
            signal = c - m
            m += (c - m) * (dt / tau_m)
            # 농도가 진해지면(signal > 0) lambda 감소 -> 직진 유지
            lam = lambda_0 * np.exp(-chi * signal)
            lam = np.clip(lam, 0.05 * lambda_0, 3.0 * lambda_0)
        else:
            lam = lambda_0

        # 2) 텀블 발생 여부 판단 (68도 분포)
        tumble_mask = np.random.rand(n_cells) < (lam * dt)
        n_tumble = np.sum(tumble_mask)
        if n_tumble > 0:
            turn = np.random.normal(tumble_mean, tumble_std, size=n_tumble)
            sign = np.random.choice([-1.0, 1.0], size=n_tumble)
            angle[tumble_mask] += sign * turn

        # 3) 직진 중 회전 브라운 운동
        angle += rot_noise_std * np.random.randn(n_cells)

        # 4) 위치 업데이트
        x[:, i] = x[:, i - 1] + v * np.cos(angle) * dt
        y[:, i] = y[:, i - 1] + v * np.sin(angle) * dt

    return x, y

# ---------------------------------------------------------
# 2. 시뮬레이션 실행
# ---------------------------------------------------------
np.random.seed(42)
x_blind, y_blind = simulate(n_bacteria, use_chemotaxis=False)
x_smart, y_smart = simulate(n_bacteria, use_chemotaxis=True)

# 먹이 중심까지의 평균 거리 계산
dist_blind = np.mean(np.hypot(x_blind - food_center[0], y_blind - food_center[1]), axis=0)
dist_smart = np.mean(np.hypot(x_smart - food_center[0], y_smart - food_center[1]), axis=0)

# ---------------------------------------------------------
# 3. 그래프 그리기
# ---------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13, 5.8))

# 왼쪽: 먹이 농도 배경 위 대표 궤적들
gx = np.linspace(-150, 350, 200)
gy = np.linspace(-150, 350, 200)
GX, GY = np.meshgrid(gx, gy)
GZ = food_concentration(GX, GY)

contour = axes[0].contourf(GX, GY, GZ, levels=20, cmap='YlGn', alpha=0.6)
plt.colorbar(contour, ax=axes[0], label='Food concentration $c(x, y)$')

for k in range(5):
    axes[0].plot(x_smart[k], y_smart[k], lw=1.2, alpha=0.9)
axes[0].scatter(0, 0, color='black', s=60, zorder=5, label='Start (0, 0)')
axes[0].scatter(*food_center, color='red', marker='*', s=180, zorder=6, label='Food peak')
axes[0].set_title('Trajectories with Chemotaxis (5 cells, 60 s)')
axes[0].set_xlabel('x (μm)')
axes[0].set_ylabel('y (μm)')
axes[0].set_xlim(-150, 350)
axes[0].set_ylim(-150, 350)
axes[0].set_aspect('equal')
axes[0].legend(loc='lower right')

# 오른쪽: 300마리의 먹이 중심까지 평균 거리 변화
axes[1].plot(t, dist_blind, lw=2, label='v2: Blind ($D_r$ + $68^\\circ$ only)')
axes[1].plot(t, dist_smart, lw=2, label='v3: Chemotaxis (adaptation)')
axes[1].set_title(f'Mean Distance to Food Peak (N={n_bacteria})')
axes[1].set_xlabel('Time (s)')
axes[1].set_ylabel('Distance to food (μm)')
axes[1].grid(alpha=0.3)
axes[1].legend()

plt.tight_layout()
plt.show()