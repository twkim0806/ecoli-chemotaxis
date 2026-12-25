import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

# ---------------------------------------------------------
# 1. 3D 물리 및 화학주성 파라미터
# ---------------------------------------------------------
v = 30.0
dt = 0.05
total_time = 90.0                # 더 극명한 차이를 위해 90초로 연장
lambda_0 = 1.0
D_r = 0.06
tumble_mean = np.deg2rad(68.0)
tumble_std = np.deg2rad(36.0)

tau_m = 4.0
chi = 25.0                       # 민감도 상향
food_center = np.array([120.0, 120.0, 120.0])
sigma_food = 150.0               # 출발점에서도 기울기를 잘 느끼게 조금 넓힘

def food_concentration_3d(pos):
    r2 = np.sum((pos - food_center)**2, axis=1)
    return np.exp(-r2 / (2 * sigma_food**2))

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

steps = int(total_time / dt)
n_cells = 50                     # 그룹당 대장균 수

def simulate_3d(n, use_chemotaxis=True):
    pos = np.zeros((n, steps, 3))
    u = random_unit_vectors(n)
    m = np.full(n, food_concentration_3d(np.zeros((1, 3)))[0])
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

        # 1) 3D 텀블 (원뿔 각도 평균 68도)
        tumble_mask = np.random.rand(n) < (lam * dt)
        n_tumble = np.sum(tumble_mask)
        if n_tumble > 0:
            alpha = np.random.normal(tumble_mean, tumble_std, size=n_tumble)[:, None]
            phi = np.random.uniform(0, 2 * np.pi, size=n_tumble)[:, None]
            u_t = (np.cos(alpha) * u[tumble_mask] +
                   np.sin(alpha) * (np.cos(phi) * e1[tumble_mask] + np.sin(phi) * e2[tumble_mask]))
            u[tumble_mask] = u_t / np.linalg.norm(u_t, axis=1, keepdims=True)

        # 2) 3D 회전 확산
        e1, e2 = orthonormal_basis(u)
        xi1 = np.random.randn(n, 1)
        xi2 = np.random.randn(n, 1)
        u = u + rot_noise_std * (xi1 * e1 + xi2 * e2)
        u /= np.linalg.norm(u, axis=1, keepdims=True)

        # 3) 위치 업데이트
        pos[:, i, :] = pos[:, i - 1, :] + v * u * dt

    return pos

# ---------------------------------------------------------
# 2. 시뮬레이션 미리 계산
# ---------------------------------------------------------
np.random.seed(42)
pos_blind = simulate_3d(n_cells, use_chemotaxis=False)
pos_smart = simulate_3d(n_cells, use_chemotaxis=True)

# ---------------------------------------------------------
# 3. 3D 애니메이션 세팅
# ---------------------------------------------------------
fig = plt.figure(figsize=(8.0, 6.8))
ax = fig.add_subplot(111, projection='3d')

ax.scatter(0, 0, 0, color='black', s=60, label='Start (0, 0, 0)')
ax.scatter(*food_center, color='red', marker='*', s=260, zorder=10, label='Food peak')

# 현재 위치 점 (3D는 plot 마커로 업데이트하는 게 안정적이고 빠름)
pts_blind, = ax.plot([], [], [], 'o', color='dimgray', markersize=4.5, alpha=0.65, label='Blind (χ=0)')
pts_smart, = ax.plot([], [], [], 'o', color='royalblue', markersize=5.5, alpha=0.9, label=f'Chemotaxis (χ={chi:.0f})')

# 최근 궤적 꼬리 (대표 6마리씩)
tail_len = 40  # 최근 2.0초
n_trails = 6
trails_blind = [ax.plot([], [], [], color='dimgray', lw=0.9, alpha=0.35)[0] for _ in range(n_trails)]
trails_smart = [ax.plot([], [], [], color='royalblue', lw=1.2, alpha=0.55)[0] for _ in range(n_trails)]

# 화면 고정 텍스트 (2D 좌표계)
time_text = fig.text(0.05, 0.88, '', fontsize=10.5,
                     bbox=dict(boxstyle='round', facecolor='white', alpha=0.85))

ax.set_xlim(-220, 320)
ax.set_ylim(-220, 320)
ax.set_zlim(-220, 320)
ax.set_xlabel('x (μm)')
ax.set_ylabel('y (μm)')
ax.set_zlabel('z (μm)')
ax.set_title('3D E. coli Chemotaxis (90 s)', pad=12)
ax.legend(loc='upper right', fontsize=9)

# 매 6스텝(0.3초)마다 1프레임 -> 총 300프레임
frame_indices = list(range(0, steps, 6))

def update(idx):
    frame = frame_indices[idx]

    pts_blind.set_data(pos_blind[:, frame, 0], pos_blind[:, frame, 1])
    pts_blind.set_3d_properties(pos_blind[:, frame, 2])

    pts_smart.set_data(pos_smart[:, frame, 0], pos_smart[:, frame, 1])
    pts_smart.set_3d_properties(pos_smart[:, frame, 2])

    start = max(0, frame - tail_len)
    for k in range(n_trails):
        trails_blind[k].set_data(pos_blind[k, start:frame+1, 0], pos_blind[k, start:frame+1, 1])
        trails_blind[k].set_3d_properties(pos_blind[k, start:frame+1, 2])

        trails_smart[k].set_data(pos_smart[k, start:frame+1, 0], pos_smart[k, start:frame+1, 1])
        trails_smart[k].set_3d_properties(pos_smart[k, start:frame+1, 2])

    # 카메라를 천천히 회전 (90초 동안 180도 회전)
    ax.view_init(elev=22, azim=35 + idx * 0.6)

    d_b = np.mean(np.linalg.norm(pos_blind[:, frame, :] - food_center, axis=1))
    d_s = np.mean(np.linalg.norm(pos_smart[:, frame, :] - food_center, axis=1))
    time_text.set_text(
        f't = {frame * dt:4.1f} s / {total_time:.0f} s\n'
        f'Blind avg d : {d_b:5.1f} μm\n'
        f'Smart avg d : {d_s:5.1f} μm'
    )
    return [pts_blind, pts_smart, time_text] + trails_blind + trails_smart

anim = FuncAnimation(fig, update, frames=len(frame_indices), interval=50, blit=False)

# ---------------------------------------------------------
# 4. GIF 저장 (3D 300프레임이라 30~60초 정도 걸릴 수 있음)
# ---------------------------------------------------------
print("3D GIF 저장 중... (약 30~60초 소요)")
anim.save('ecoli_chemotaxis_3d.gif', writer=PillowWriter(fps=20))
print("저장 완료: ecoli_chemotaxis_3d.gif")

plt.show()