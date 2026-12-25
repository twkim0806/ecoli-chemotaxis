import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

# ---------------------------------------------------------
# 1. 물리 및 화학주성 파라미터
# ---------------------------------------------------------
v = 30.0
dt = 0.05
total_time = 40.0                # 영상 길이 (시뮬레이션 시간, 초)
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
n_cells = 40                     # 그룹당 표시할 대장균 수

def simulate(n, chi):
    x = np.zeros((n, steps))
    y = np.zeros((n, steps))
    angle = np.random.uniform(0, 2 * np.pi, size=n)
    m = np.full(n, food_concentration(0.0, 0.0))
    rot_noise_std = np.sqrt(2 * D_r * dt)

    for i in range(1, steps):
        c = food_concentration(x[:, i - 1], y[:, i - 1])
        signal = c - m
        m += (c - m) * (dt / tau_m)

        lam = np.clip(lambda_0 * np.exp(-chi * signal),
                      0.05 * lambda_0, 3.0 * lambda_0)

        tumble_mask = np.random.rand(n) < (lam * dt)
        n_tumble = np.sum(tumble_mask)
        if n_tumble > 0:
            turn = np.random.normal(tumble_mean, tumble_std, size=n_tumble)
            sign = np.random.choice([-1.0, 1.0], size=n_tumble)
            angle[tumble_mask] += sign * turn

        angle += rot_noise_std * np.random.randn(n)
        x[:, i] = x[:, i - 1] + v * np.cos(angle) * dt
        y[:, i] = y[:, i - 1] + v * np.sin(angle) * dt

    return x, y

# ---------------------------------------------------------
# 2. 시뮬레이션 미리 계산
# ---------------------------------------------------------
np.random.seed(42)
x_blind, y_blind = simulate(n_cells, chi=0.0)
x_smart, y_smart = simulate(n_cells, chi=20.0)

# ---------------------------------------------------------
# 3. 애니메이션 화면 세팅
# ---------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.8, 6.2))

gx = np.linspace(-200, 350, 200)
gy = np.linspace(-200, 350, 200)
GX, GY = np.meshgrid(gx, gy)
GZ = food_concentration(GX, GY)

ax.contourf(GX, GY, GZ, levels=20, cmap='YlGn', alpha=0.55)
ax.scatter(0, 0, color='black', s=50, zorder=5, label='Start (0, 0)')
ax.scatter(*food_center, color='red', marker='*', s=200, zorder=6, label='Food peak')

# 현재 위치 점
pts_blind = ax.scatter([], [], color='dimgray', s=28, alpha=0.8, zorder=7, label='Blind (χ=0)')
pts_smart = ax.scatter([], [], color='royalblue', s=32, alpha=0.95, zorder=8, label='Chemotaxis (χ=20)')

# 최근 궤적 꼬리 (대표 8마리씩)
tail_len = 30  # 30스텝 = 최근 1.5초
n_trails = 8
trails_blind = [ax.plot([], [], color='dimgray', lw=0.9, alpha=0.45)[0] for _ in range(n_trails)]
trails_smart = [ax.plot([], [], color='royalblue', lw=1.2, alpha=0.65)[0] for _ in range(n_trails)]

time_text = ax.text(0.03, 0.95, '', transform=ax.transAxes, fontsize=11,
                    verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

ax.set_xlim(-200, 350)
ax.set_ylim(-200, 350)
ax.set_aspect('equal')
ax.set_xlabel('x (μm)')
ax.set_ylabel('y (μm)')
ax.set_title('E. coli Chemotaxis Animation')
ax.legend(loc='lower right', fontsize=8.5)

# 매 4스텝(0.2초)마다 1프레임씩 그려서 용량과 속도 최적화
frame_indices = range(0, steps, 4)

def update(frame):
    pts_blind.set_offsets(np.c_[x_blind[:, frame], y_blind[:, frame]])
    pts_smart.set_offsets(np.c_[x_smart[:, frame], y_smart[:, frame]])

    start = max(0, frame - tail_len)
    for k in range(n_trails):
        trails_blind[k].set_data(x_blind[k, start:frame+1], y_blind[k, start:frame+1])
        trails_smart[k].set_data(x_smart[k, start:frame+1], y_smart[k, start:frame+1])

    d_b = np.mean(np.hypot(x_blind[:, frame] - food_center[0], y_blind[:, frame] - food_center[1]))
    d_s = np.mean(np.hypot(x_smart[:, frame] - food_center[0], y_smart[:, frame] - food_center[1]))
    time_text.set_text(f't = {frame * dt:4.1f} s\nBlind avg d: {d_b:5.1f} μm\nSmart avg d: {d_s:5.1f} μm')

    return [pts_blind, pts_smart, time_text] + trails_blind + trails_smart

anim = FuncAnimation(fig, update, frames=frame_indices, interval=50, blit=True)

# ---------------------------------------------------------
# 4. GIF 파일로 저장 (완료까지 몇 초 걸릴 수 있음)
# ---------------------------------------------------------
print("GIF 저장 중...")
anim.save('ecoli_chemotaxis.gif', writer=PillowWriter(fps=20))
print("저장 완료: ecoli_chemotaxis.gif")

plt.show()