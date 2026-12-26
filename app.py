import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="E. coli Chemotaxis Simulator", layout="wide")

st.title("🦠 E. coli Chemotaxis Simulator")
st.caption("Berg & Brown (1972) 3D Run-and-Tumble 모델 & Purcell (1977) 가설 인터랙티브 검증기")

# ---------------------------------------------------------
# 1. 사이드바 파라미터 조작 패널
# ---------------------------------------------------------
st.sidebar.header("⚙️ 물리 & 생물 파라미터")

noise_std = st.sidebar.slider(
    "측정 잡음 (Sensing Noise, σ)", 0.0, 0.50, 0.15, 0.01,
    help="값이 커질수록(≥0.15) 성급한 돌연변이가 무너지고 실제 대장균이 역전합니다."
)
L0 = st.sidebar.slider(
    "기본 직진 거리 (Baseline Run Length, L0 [μm])", 5, 180, 30, 5,
    help="실제 대장균은 약 30 μm입니다. 너무 짧거나 길면 효율이 떨어집니다."
)
D_r = st.sidebar.slider(
    "회전 확산 계수 (Rotational Diffusion, D_r [rad²/s])", 0.0, 0.30, 0.06, 0.01,
    help="실제 물은 0.06입니다. 0으로 끄면 길게 직진할수록 무조건 유리해집니다."
)
chi = st.sidebar.slider("화학주성 민감도 (χ)", 5.0, 30.0, 15.0, 1.0)

st.sidebar.markdown("---")
st.sidebar.header("🧪 시뮬레이션 설정")
n_cells = st.sidebar.slider("대장균 개체 수 (종족당)", 50, 300, 150, 25)
total_time = st.sidebar.slider("시뮬레이션 시간 (s)", 30, 120, 60, 10)
seed = st.sidebar.number_input("랜덤 시드 (Seed)", min_value=0, max_value=9999, value=42)

# 고정 물리 상수
v = 30.0
dt = 0.05
tau_m = 4.0
grad_x = 0.002
tumble_mean = np.deg2rad(68.0)
tumble_std = np.deg2rad(36.0)

# ---------------------------------------------------------
# 2. 3D Run-and-Tumble 시뮬레이션 엔진
# ---------------------------------------------------------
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

@st.cache_data(show_spinner=False)
def simulate(mode, L0, D_r, noise_std, chi, n_cells, total_time, seed):
    np.random.seed(seed)
    steps = int(total_time / dt)
    lambda_0 = v / L0
    burn_in = min(10.0, total_time * 0.2)

    pos = np.zeros((n_cells, 3))
    u = random_unit_vectors(n_cells)
    m = np.zeros(n_cells)
    rot_noise_std = np.sqrt(2 * D_r * dt) if D_r > 0 else 0.0

    # 시각화용 기록 (평균 x 위치, 대표 5마리 궤적)
    mean_x = np.zeros(steps)
    sample_traj = np.zeros((steps, 5, 2))

    run_start_t = np.zeros(n_cells)
    run_start_x = np.zeros(n_cells)
    runs_up, runs_down = [], []
    total_tumbles = 0

    for i in range(1, steps):
        t = i * dt
        c_true = grad_x * pos[:, 0]
        c_meas = c_true + (np.random.normal(0.0, noise_std, size=n_cells) if noise_std > 0 else 0.0)

        signal = c_meas - m
        m += (c_meas - m) * (dt / tau_m)

        if mode == "wt":
            lam = np.clip(lambda_0 * np.exp(-chi * np.maximum(0.0, signal)),
                          0.05 * lambda_0, lambda_0)
        else:
            lam = np.clip(lambda_0 * np.exp(-chi * signal),
                          0.05 * lambda_0, 5.0 * lambda_0)

        p_tumble = 1.0 - np.exp(-lam * dt)
        tumble_mask = np.random.rand(n_cells) < p_tumble
        n_tumble = int(np.sum(tumble_mask))
        total_tumbles += n_tumble

        if n_tumble > 0:
            if t > burn_in:
                durations = t - run_start_t[tumble_mask]
                dx = pos[tumble_mask, 0] - run_start_x[tumble_mask]
                runs_up.extend(durations[dx > 0])
                runs_down.extend(durations[dx <= 0])

            run_start_t[tumble_mask] = t
            run_start_x[tumble_mask] = pos[tumble_mask, 0]

            e1, e2 = orthonormal_basis(u[tumble_mask])
            alpha = np.clip(np.random.normal(tumble_mean, tumble_std, size=n_tumble), 0, np.pi)[:, None]
            phi = np.random.uniform(0, 2 * np.pi, size=n_tumble)[:, None]
            u_t = (np.cos(alpha) * u[tumble_mask] +
                   np.sin(alpha) * (np.cos(phi) * e1 + np.sin(phi) * e2))
            u[tumble_mask] = u_t / np.linalg.norm(u_t, axis=1, keepdims=True)

        if D_r > 0:
            e1, e2 = orthonormal_basis(u)
            xi1 = np.random.randn(n_cells, 1)
            xi2 = np.random.randn(n_cells, 1)
            u = u + rot_noise_std * (xi1 * e1 + xi2 * e2)
            u /= np.linalg.norm(u, axis=1, keepdims=True)

        pos += v * u * dt
        mean_x[i] = np.mean(pos[:, 0])
        sample_traj[i] = pos[:5, :2]

    drift_v = mean_x[-1] / total_time
    mean_run_len = v * (n_cells * total_time) / max(total_tumbles, 1)

    return {
        "t": np.arange(steps) * dt,
        "mean_x": mean_x,
        "final_xy": pos[:, :2],
        "sample_traj": sample_traj,
        "drift_v": drift_v,
        "mean_run_len": mean_run_len,
        "runs_up": np.array(runs_up),
        "runs_down": np.array(runs_down),
    }

# ---------------------------------------------------------
# 3. 시뮬레이션 실행 및 결과 카드
# ---------------------------------------------------------
wt = simulate("wt", L0, D_r, noise_std, chi, n_cells, total_time, seed)
mut = simulate("mutant", L0, D_r, noise_std, chi, n_cells, total_time, seed)

tau_r_text = f"{1/(2*D_r):.1f} s" if D_r > 0 else "∞ (회전 확산 없음)"
diff_v = wt["drift_v"] - mut["drift_v"]

col1, col2, col3, col4 = st.columns(4)
col1.metric("🔵 실제 대장균 표류 속도", f"{wt['drift_v']:+.2f} μm/s", f"{diff_v:+.2f} vs 돌연변이")
col2.metric("🔴 성급한 돌연변이 표류 속도", f"{mut['drift_v']:+.2f} μm/s")
col3.metric("평균 직진 거리 (WT / Mutant)", f"{wt['mean_run_len']:.1f} / {mut['mean_run_len']:.1f} μm")
col4.metric("방향 유지 한계 시간 (1/2Dr)", tau_r_text)

# ---------------------------------------------------------
# 4. 그래프 탭
# ---------------------------------------------------------
tab1, tab2 = st.tabs(["🏁 실시간 경주 & 궤적", "📊 상류 vs 하류 직진 시간 분포"])

with tab1:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))

    # 왼쪽: 시간에 따른 평균 x 위치 (먹이 방향 = +x)
    ax1.plot(wt["t"], wt["mean_x"], color="tab:blue", lw=2.2, label=f"Wild-type (v_x = {wt['drift_v']:+.2f})")
    ax1.plot(mut["t"], mut["mean_x"], color="tab:red", ls="--", lw=2.2, label=f"Mutant (v_x = {mut['drift_v']:+.2f})")
    ax1.axhline(0, color="gray", ls=":", lw=1)
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Mean X position toward food (μm)")
    ax1.set_title("Race Toward Food (+X Gradient)")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    # 오른쪽: 최종 위치 분포 + 대표 궤적 (XY 투영)
    ax2.scatter(mut["final_xy"][:, 0], mut["final_xy"][:, 1], c="tab:red", alpha=0.35, s=18, label="Mutant final pos")
    ax2.scatter(wt["final_xy"][:, 0], wt["final_xy"][:, 1], c="tab:blue", alpha=0.45, s=18, label="WT final pos")
    for k in range(3):
        ax2.plot(wt["sample_traj"][:, k, 0], wt["sample_traj"][:, k, 1], color="tab:blue", alpha=0.4, lw=0.9)
    ax2.axvline(0, color="gray", ls=":", lw=1)
    ax2.set_xlabel("X position (μm)  →  Higher Food")
    ax2.set_ylabel("Y position (μm)")
    ax2.set_title("Final Swarm Positions & Sample Trajectories (XY)")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    plt.tight_layout()
    st.pyplot(fig)

with tab2:
    fig2, (ax3, ax4) = plt.subplots(1, 2, figsize=(12, 4.4))
    bins = np.linspace(0, 8.0, 33)
    centers = 0.5 * (bins[:-1] + bins[1:])

    def plot_run_dist(ax, res, title):
        for data, label, color, marker in [
            (res["runs_down"], "Down-gradient", "tab:orange", "s"),
            (res["runs_up"], "Up-gradient", "tab:blue", "^"),
        ]:
            if len(data) > 0:
                counts, _ = np.histogram(data, bins=bins, density=True)
                valid = counts > 0
                ax.plot(centers[valid], counts[valid], marker=marker, color=color,
                        lw=1.5, ms=4, label=f"{label} (mean={np.mean(data):.2f}s)")
        ax.set_yscale("log")
        ax.set_xlabel("Run duration (s)")
        ax.set_ylabel("Probability density (log)")
        ax.set_title(title)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()

    plot_run_dist(ax3, wt, "Wild-type (Asymmetric)")
    plot_run_dist(ax4, mut, "Impatient Mutant (Symmetric)")

    plt.tight_layout()
    st.pyplot(fig2)