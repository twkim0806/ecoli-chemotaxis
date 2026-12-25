import numpy as np
import matplotlib.pyplot as plt

# 기본 물리 파라미터 (Berg & Brown 1972 기준)
v = 30.0          # 수영 속도 (μm/s)
dt = 0.05         # 시간 간격 (s)
total_time = 30.0 # 총 시뮬레이션 시간 (s)
lambda_0 = 1.0    # 평균 텀블 빈도 (1/s -> 평균 1초에 1번 방향 전환)

steps = int(total_time / dt)
x, y = np.zeros(steps), np.zeros(steps)
angle = np.random.uniform(0, 2 * np.pi)

for i in range(1, steps):
    # 매 스텝마다 확률 lambda_0 * dt로 방향 전환 (Tumble)
    if np.random.rand() < lambda_0 * dt:
        angle = np.random.uniform(0, 2 * np.pi)
    
    # 현재 방향으로 직진 (Run)
    x[i] = x[i - 1] + v * np.cos(angle) * dt
    y[i] = y[i - 1] + v * np.sin(angle) * dt

# 궤적 그리기
plt.figure(figsize=(6, 6))
plt.plot(x, y, lw=1.2, label='E. coli trajectory')
plt.scatter(x[0], y[0], color='green', s=60, zorder=5, label='Start')
plt.scatter(x[-1], y[-1], color='red', s=60, zorder=5, label='End')
plt.title('2D Run-and-Tumble (30 s, No Food)')
plt.xlabel('x (μm)')
plt.ylabel('y (μm)')
plt.axis('equal')
plt.grid(alpha=0.3)
plt.legend()
plt.show()