# -*- coding: utf-8 -*-
"""
可组合的光学元件 + 角谱（Angular Spectrum）传输

设计：
  - 网格        make_grid()
  - 入射光束    gaussian()
  - 相位元件    phase_vortex / phase_axicon / phase_cylindrical_lens /
                phase_spherical_lens / phase_tilt / phase_aperture
  - 传输        propagate_asm()
  - 组合        build_elements() + compose()

所有元件都是"纯相位板"（|E|=1），可以任意顺序叠加。

单位：长度、波长、坐标一律用 mm（波长 632.8e-6 mm）。

坐标约定：
  extent 描述数据本身的物理范围（-L/2 .. +L/2），固定不变；
  view   只控制显示缩放（set_xlim / set_ylim），两者分开。
"""

import signal
import warnings

import numpy as np
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


# ============================================================
# 1. 网格
# ============================================================
def make_grid(N, L):
    """生成方形计算网格。返回 dict，所有元件共用同一套坐标。"""
    dx = L / N
    x = (np.arange(N) - N // 2 + 0.5) * dx
    X, Y = np.meshgrid(x, x)
    return {
        "N": N, "L": L, "dx": dx, "x": x,
        "X": X, "Y": Y,
        "R": np.hypot(X, Y),
        "PHI": np.arctan2(Y, X),
    }

# ============================================================
# 入射光束（振幅）
# ============================================================
def gaussian(grid, w0, x0=0.0, y0=0.0):
    """基模高斯光束：1/e 场半径 = w0。"""
    R2 = (grid["X"] - x0) ** 2 + (grid["Y"] - y0) ** 2
    return np.exp(-R2 / w0**2)

def aperture(grid, radius):
    """圆形硬光阑。"""
    return (grid["R"] <= radius).astype(float)

# ============================================================
# 相位元件
# ============================================================
def phase_vortex(grid, ell=1):
    """涡旋相位板：exp(i·ℓ·φ)，拓扑荷 ℓ。"""
    return np.exp(1j * ell * grid["PHI"])

def phase_axicon(grid, lam, alpha_deg, n=1.458):
    """
    轴锥镜（锥透镜 / axicon）。

    厚度 t(r) = t0 − r·tan(α)，相位延迟 = k·(n−1)·t(r)
    → 相位 = −k·(n−1)·tan(α)·r （常数项丢掉无影响）

    alpha_deg : 底角（base angle），常用 0.5°–5°
    n         : 材料折射率。1.458 = 熔石英 @633 nm；BK7 约 1.515。
                注意 n=1 时相位恒为 0（等于没有元件），别踩这个坑。
    """
    k = 2 * np.pi / lam
    if abs(n - 1.0) < 1e-12:
        raise ValueError("轴锥镜 n=1 时相位恒为 0，请给真实折射率（如 1.458）")
    return np.exp(-1j * k * (n - 1) * np.tan(np.deg2rad(alpha_deg)) * grid["R"])

def phase_cylindrical_lens(grid, lam, f, axis="x"):
    """柱面镜：只在 axis 方向聚焦，f 为焦距（正=会聚）。"""
    k = 2 * np.pi / lam
    coord = grid["X"] if axis == "x" else grid["Y"]
    return np.exp(-1j * k * coord**2 / (2 * f))

def phase_spherical_lens(grid, lam, f):
    """薄球面透镜（傍轴）：exp(-i·k·r²/(2f))。"""
    k = 2 * np.pi / lam
    return np.exp(-1j * k * grid["R"] ** 2 / (2 * f))

def phase_tilt(grid, lam, tx_deg=0.0, ty_deg=0.0):
    """倾斜（棱镜/光楔）：给一个横向线性相位。"""
    k = 2 * np.pi / lam
    return np.exp(1j * k * (np.sin(np.deg2rad(tx_deg)) * grid["X"]
                            + np.sin(np.deg2rad(ty_deg)) * grid["Y"]))

# ============================================================
# 角谱传输
# ============================================================
def sampling_limit(grid, lam):
    """角谱法（传递函数采样）允许的最大传播距离。"""
    return grid["N"] * grid["dx"] ** 2 / lam

def propagate_asm(E, grid, lam, z):
    """
    角谱传输 z。
    传递函数 H = exp(i·k·z·sqrt(1 - (λfx)² - (λfy)²))，
    倏逝波（根号内 < 0）置零。
    """
    N, dx = grid["N"], grid["dx"]
    k = 2 * np.pi / lam

    fx = np.fft.fftfreq(N, dx)
    FX, FY = np.meshgrid(fx, fx)
    arg = 1.0 - (lam * FX) ** 2 - (lam * FY) ** 2

    H = np.zeros_like(arg, dtype=complex)
    m = arg > 0
    H[m] = np.exp(1j * k * z * np.sqrt(arg[m]))

    return np.fft.ifft2(np.fft.fft2(E) * H)

# ============================================================
# 元件选择与组合
# ============================================================
def build_elements(grid, lam, spec):
    """
    把一份"配方"翻译成相位因子列表。

    spec 例：
        [("vortex", {"ell": 1}),
         ("axicon", {"alpha_deg": 1.0}),
         ("cyl",    {"f": 0.5, "axis": "x"})]
    """
    table = {
        "vortex": lambda p: phase_vortex(grid, **p),
        "axicon": lambda p: phase_axicon(grid, lam, **p),
        "cyl":    lambda p: phase_cylindrical_lens(grid, lam, **p),
        "lens":   lambda p: phase_spherical_lens(grid, lam, **p),
        "tilt":   lambda p: phase_tilt(grid, lam, **p),
    }
    out = []
    for name, params in spec:
        if name not in table:
            raise ValueError(f"未知元件: {name}，可选 {list(table)}")
        out.append((name, table[name](params)))
    return out

def compose(E0, elements):
    """按顺序把所有相位因子乘上去。"""
    E = E0.astype(complex).copy()
    for _, ph in elements:
        E = E * ph
    return E

# ============================================================
# 绘图工具（extent 与 view 分开）
# ============================================================
def field_extent(grid):
    """数据真实的物理范围（毫米），用于 imshow 的 extent，永远不变。"""
    h = grid["L"] / 2
    return [-h, h, -h, h]

def draw_field(ax, data, grid, title, cmap, vmin=None, vmax=None, view=None):
    """画一张场图。view 只做缩放，不影响 extent。"""
    im = ax.imshow(data, extent=field_extent(grid), origin="lower",
                   cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title)
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_aspect("equal")          
    if view:
        ax.set_xlim(-view, view)
        ax.set_ylim(-view, view)
    return im

# ============================================================
# 主程序
# ============================================================
if __name__ == "__main__":

    # ---------- 参数 ----------
    lam = 632.8e-6      # 波长 632.8 nm
    w0 = 1.0            # 束腰 1 mm
    z = 100.0           # 传播距离 100 mm
    N = 1024
    L = 10.0            # 窗口 10 mm
    VIEW = 0.5         # 显示半宽 mm（

    # ---------- 元件配方（改这里）----------
    # 单元素示例：
    #   [("vortex", {"ell": 1})]
    #   [("axicon", {"alpha_deg": 1.0})]
    #   [("cyl",    {"f": 0.5, "axis": "x"})]
    # 组合示例：
    #   [("vortex", {"ell": 1}), ("axicon", {"alpha_deg": 0.5})]
    SPEC = [("vortex", {"ell": 2}), ("axicon", {"alpha_deg": 1})]

    # ---------- 计算 ----------
    g = make_grid(N, L)
    E0 = gaussian(g, w0)                      # 入射振幅
    elements = build_elements(g, lam, SPEC)   # 相位因子
    E1 = compose(E0, elements)                # 相位调制后的场
    E2 = propagate_asm(E1, g, lam, z)         # 传播到 z

    I0, I1, I2 = np.abs(E0) ** 2, np.abs(E1) ** 2, np.abs(E2) ** 2
    Imax_in  = I1.max()   # 初始面峰值
    Imax_out = I2.max()   # 传播后峰值（轴锥/透镜会把它放大很多倍）

    # ---------- 自检 ----------
    zmax = sampling_limit(g, lam)
    P_in, P_out = I1.sum() * g["dx"] ** 2, I2.sum() * g["dx"] ** 2
    print(f"网格     : N={N}, L={L:.1f} mm, dx={g['dx']:.5f} mm")
    print(f"元件     : " + " → ".join(n for n, _ in elements))
    print(f"采样上限 : z_max = {zmax:.1f} mm, 本次 z = {z:.1f} mm "
          f"({'OK' if z < zmax else '超限'})")
    print(f"总功率   : 入射 {P_in:.6e} / 出射 {P_out:.6e} "
          f"/ 相对误差 {abs(P_out-P_in)/P_in:.2e}")
    print(f"峰值     : 初始 {Imax_in:.4f} -> 传播后 {Imax_out:.4f}  (x{Imax_out/Imax_in:.2f})")

    view = VIEW

    # ---------- 图一：传播后 ----------
    fig1, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")
    im = draw_field(a1, I2 / Imax_out, g, f"传播后强度  z = {z:.0f} mm",
                    "inferno", vmin=0, vmax=1, view=view)
    fig1.colorbar(im, ax=a1, fraction=0.046)

    ph2 = np.angle(E2).copy()
    ph2[I2 < 0.02 * Imax_out] = np.nan        # 低光强处相位是噪声
    im = draw_field(a2, ph2, g, "传播后相位（强度 > 2% 峰值）",
                    "twilight", vmin=-np.pi, vmax=np.pi, view=view)
    cb = fig1.colorbar(im, ax=a2, fraction=0.046)
    cb.set_ticks([-np.pi, 0, np.pi])
    cb.set_ticklabels(["-π", "0", "π"])
    fig1.suptitle("图一 · 传播后", fontsize=13)

    # ---------- 图二：初始面 ----------
    fig2 = plt.figure(figsize=(11, 8))
    gs = fig2.add_gridspec(2, 2, hspace=0.35, wspace=0.35)

    ax1 = fig2.add_subplot(gs[0, 0])
    im = draw_field(ax1, I1 / Imax_in, g, "初始面强度（z = 0，归一化到自身峰值）",
                    "inferno", vmin=0, vmax=1, view=view)
    fig2.colorbar(im, ax=ax1, fraction=0.046)

    ax2 = fig2.add_subplot(gs[0, 1])
    ph1 = np.angle(E1).copy()
    im = draw_field(ax2, ph1, g, "初始面相位", "twilight",
                    vmin=-np.pi, vmax=np.pi, view=view)
    cb = fig2.colorbar(im, ax=ax2, fraction=0.046)
    cb.set_ticks([-np.pi, 0, np.pi])
    cb.set_ticklabels(["-π", "0", "π"])

    ax3 = fig2.add_subplot(gs[1, :])
    x_mm = g["x"]
    mid = N // 2
    ax3.plot(x_mm, I1[mid] / Imax_in, "-", lw=1.8, label="强度")
    ax3.axhline(0, color="gray", lw=0.6)
    ax3.set_xlabel("x (mm)")
    ax3.set_ylabel("归一化强度")
    ax3.yaxis.set_label_coords(-0.055, 0.5)   # 防止整宽子图把 ylabel 挤出画布
    ax3.set_title("初始面 y = 0 截面")
    if view:
        ax3.set_xlim(-view, view)
    ax3.grid(alpha=0.3)
    ax3.legend()

    fig2.suptitle("图二 · 初始面（振幅 + 相位）", fontsize=13)
   

    with warnings.catch_warnings():
        # colorbar 的 Axes 与 tight_layout 不兼容，会刷一条 UserWarning，这里挡掉
        warnings.filterwarnings("ignore", message=".*not compatible with tight_layout.*")
        fig2.tight_layout(rect=(0.01, 0, 1, 1))

    # 关闭窗口请点右上角的 ×。
    # 在终端里按 Ctrl+C、或在 IDE 里点「停止」，会向 Qt 事件循环抛 KeyboardInterrupt，
    # matplotlib 的 _allow_interrupt 会把它原样抛出来，看起来像报错——这里兜住。
    plt.rcParams["figure.raise_window"] = True
    for _f in (fig1, fig2):
        try:
            _f.canvas.manager.window.raise_()
        except Exception:
            pass

    # 打开窗口期间屏蔽 SIGINT。
    # 原因：VS Code / 终端在「前一个进程还占着终端时再次点运行」会向进程组发 CTRL_C_EVENT，
    # 这不是键盘操作，但会被 matplotlib 的 _allow_interrupt 转成 KeyboardInterrupt 抛出来。
    # 屏蔽后窗口照常显示，关窗口（右上角 ×）进程就结束。
    _prev_sigint = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        plt.show()
    except KeyboardInterrupt:
        print("\n[提示] 绘图窗口被外部中断，已退出。")
    finally:
        signal.signal(signal.SIGINT, _prev_sigint)
