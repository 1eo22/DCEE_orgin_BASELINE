import copy
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from Environment.isotropic_plume_model import calculate_concentration


class Visualizer:
    """
    DCEE 可视化工具。
    支持动态源点移动和动态风向变化的实时展示。
    """

    def __init__(self, env_cfg, uav_cfg):
        self.env_cfg = env_cfg
        self.uav_cfg = uav_cfg

        # 定义自定义色标: 白色(无) -> 冷色 -> 暖色
        colors = ["#FFFFFF", "#B3E5FC", "#4FC3F7", "#81C784", "#FFF176", "#FB8C00", "#E53935"]
        self.plume_cmap = LinearSegmentedColormap.from_list("plume_gradient", colors, N=256)

        # 固定色标范围，保证不同时间帧可比较
        self.v_min = 0.01
        self.v_max = 20.0
        self.levels = np.logspace(np.log10(self.v_min), np.log10(self.v_max), 50)
        self.norm = LogNorm(vmin=self.v_min, vmax=self.v_max)

        # 初始化画布
        plt.ion()
        self.fig, self.ax = plt.subplots(figsize=(10, 8))
        self.ax.set_facecolor("white")

        # 独立创建 colorbar，避免每帧重绘时重复创建
        mappable = plt.cm.ScalarMappable(norm=self.norm, cmap=self.plume_cmap)
        mappable.set_array([])
        self.fig.colorbar(mappable, ax=self.ax, label="Concentration (log scale)")

        # 轨迹记录
        self.traj_x = []
        self.traj_y = []

        # 动态真值历史
        self.time_history = []
        self.source_x_history = []
        self.source_y_history = []
        self.wind_dir_history = []

        # 快照记录 (用于 4 阶段总结图)
        self.snapshots = {}
        self.target_steps = [10, 30, 60, 200]

        # 预计算网格
        self.X, self.Y, self.grid_points = self._prepare_grid_data()

        # 初始真值 (t=0)
        init_source = np.array(self.env_cfg.source_start_pos, dtype=float)
        init_wind = float(self.env_cfg.wind_dir_start_angle)
        self._plot_background_on_ax(self.ax, source_pos=init_source, wind_dir=init_wind, title="DCEE Autonomous Search")

    def _prepare_grid_data(self):
        """预计算背景网格坐标，减少重复开销。"""
        x = np.linspace(self.env_cfg.x_min, self.env_cfg.x_max, 100)
        y = np.linspace(self.env_cfg.y_min, self.env_cfg.y_max, 100)
        X, Y = np.meshgrid(x, y)

        z_level = float(self.uav_cfg.start_pos[2])
        grid_points = np.stack([X.ravel(), Y.ravel(), np.ones(X.size) * z_level], axis=1)
        return X, Y, grid_points

    def _compute_background_concentration(self, source_pos: np.ndarray, wind_dir: float) -> np.ndarray:
        """基于当前动态真值计算背景浓度场。"""
        z_flat = calculate_concentration(
            pos=self.grid_points,
            source_pos=source_pos,
            qs=self.env_cfg.qs_true,
            us=self.env_cfg.us_true,
            phi_s=wind_dir,
            zeta1=self.env_cfg.zeta1_true,
            zeta2=self.env_cfg.zeta2_true,
        )
        return z_flat.reshape(self.X.shape)

    def _draw_wind_indicator(self, ax, wind_dir: float):
        """绘制风向箭头和角度标签。"""
        x_range = self.env_cfg.x_max - self.env_cfg.x_min
        y_range = self.env_cfg.y_max - self.env_cfg.y_min

        anchor_x = self.env_cfg.x_min + 0.08 * x_range
        anchor_y = self.env_cfg.y_max - 0.08 * y_range
        arrow_len = 0.14 * min(x_range, y_range)

        dx = arrow_len * np.cos(wind_dir)
        dy = arrow_len * np.sin(wind_dir)

        ax.annotate(
            "",
            xy=(anchor_x + dx, anchor_y + dy),
            xytext=(anchor_x, anchor_y),
            arrowprops=dict(arrowstyle="->", color="navy", lw=2.0),
            zorder=8,
        )
        ax.text(
            anchor_x,
            anchor_y - 0.06 * y_range,
            f"Wind: {np.rad2deg(wind_dir):.1f} deg",
            color="navy",
            fontsize=9,
            zorder=8,
        )

    def _plot_background_on_ax(self, ax, source_pos: np.ndarray, wind_dir: float, title: str = "DCEE Autonomous Search"):
        """在指定 axis 绘制动态背景浓度场 + 动态真值标注。"""
        background_z = self._compute_background_concentration(source_pos, wind_dir)

        ax.contourf(
            self.X,
            self.Y,
            background_z,
            levels=self.levels,
            cmap=self.plume_cmap,
            norm=self.norm,
            extend="both",
        )

        ax.grid(True, linestyle=":", alpha=0.3, zorder=1)
        ax.plot(source_pos[0], source_pos[1], "ko", markersize=8, zorder=6)
        self._draw_wind_indicator(ax, wind_dir)

        ax.set_xlim(self.env_cfg.x_min, self.env_cfg.x_max)
        ax.set_ylim(self.env_cfg.y_min, self.env_cfg.y_max)
        ax.set_aspect("equal")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_title(title)

    def _record_dynamic_history(self, sim_time: float, true_source_pos: np.ndarray, true_wind_dir: float):
        """记录动态真值时间序列。"""
        if sim_time is None:
            return

        sim_time = float(sim_time)
        if self.time_history and abs(self.time_history[-1] - sim_time) < 1e-9:
            return

        self.time_history.append(sim_time)
        self.source_x_history.append(float(true_source_pos[0]))
        self.source_y_history.append(float(true_source_pos[1]))
        self.wind_dir_history.append(float(true_wind_dir))

    def save_snapshot(self, current_step, uav_pos, particles, weights, true_source_pos=None, true_wind_dir=None, sim_time=None):
        """记录轨迹、动态真值历史，以及关键时刻快照。"""
        self.traj_x.append(uav_pos[0])
        self.traj_y.append(uav_pos[1])

        if true_source_pos is None:
            true_source_pos = np.array(self.env_cfg.source_pos, dtype=float)
        else:
            true_source_pos = np.array(true_source_pos, dtype=float)

        if true_wind_dir is None:
            true_wind_dir = float(self.env_cfg.phi_s_true)
        else:
            true_wind_dir = float(true_wind_dir)

        if sim_time is None:
            sim_time = float(current_step)

        self._record_dynamic_history(sim_time, true_source_pos, true_wind_dir)

        if current_step in self.target_steps:
            self.snapshots[current_step] = {
                "uav_pos": copy.deepcopy(uav_pos),
                "particles": copy.deepcopy(particles),
                "weights": copy.deepcopy(weights),
                "traj_x": list(self.traj_x),
                "traj_y": list(self.traj_y),
                "true_source_pos": copy.deepcopy(true_source_pos),
                "true_wind_dir": float(true_wind_dir),
                "sim_time": float(sim_time),
            }

    def update(self, uav_pos, particles, weights, true_source_pos=None, true_wind_dir=None, sim_time=None):
        """更新实时画面（动态背景 + 粒子云 + 轨迹 + UAV）。"""
        if true_source_pos is None:
            true_source_pos = np.array(self.env_cfg.source_pos, dtype=float)
        else:
            true_source_pos = np.array(true_source_pos, dtype=float)

        if true_wind_dir is None:
            true_wind_dir = float(self.env_cfg.phi_s_true)
        else:
            true_wind_dir = float(true_wind_dir)

        if sim_time is None:
            sim_time = float(len(self.traj_x))

        self.ax.clear()
        title = f"DCEE Autonomous Search (t = {sim_time:.1f}s)"
        self._plot_background_on_ax(self.ax, source_pos=true_source_pos, wind_dir=true_wind_dir, title=title)

        show_num = min(1500, len(weights))
        show_idx = np.random.choice(len(weights), size=show_num, p=weights, replace=False)
        self.ax.scatter(
            particles["sx"][show_idx],
            particles["sy"][show_idx],
            c="lime",
            s=1.5,
            alpha=0.6,
            zorder=4,
        )

        self.ax.plot(self.traj_x, self.traj_y, "r-", linewidth=2.5, zorder=5)
        self.ax.plot(uav_pos[0], uav_pos[1], "ro", markersize=6, zorder=6)

        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
        plt.pause(0.01)

    def plot_multi_stage_summary(self):
        """绘制 4 阶段总结图像。"""
        summary_fig, axes = plt.subplots(4, 1, figsize=(8, 20), constrained_layout=True)

        for i, step in enumerate(self.target_steps):
            ax = axes[i]
            if step not in self.snapshots:
                ax.text(0.5, 0.5, f"No data for t={step}s", transform=ax.transAxes)
                continue

            data = self.snapshots[step]
            source_pos = np.array(data.get("true_source_pos", self.env_cfg.source_pos), dtype=float)
            wind_dir = float(data.get("true_wind_dir", self.env_cfg.phi_s_true))
            sim_time = float(data.get("sim_time", step))

            self._plot_background_on_ax(ax, source_pos=source_pos, wind_dir=wind_dir, title="")
            ax.text(0.82, 0.9, f"t={sim_time:.1f}s", transform=ax.transAxes, fontweight="bold")

            parts = data["particles"]
            weights = data["weights"]
            show_num = min(2000, len(weights))
            show_idx = np.random.choice(len(weights), size=show_num, p=weights, replace=False)
            ax.scatter(parts["sx"][show_idx], parts["sy"][show_idx], c="lime", s=1, alpha=0.5, zorder=4)

            ax.plot(data["traj_x"], data["traj_y"], "r-", linewidth=2, zorder=5)
            ax.plot(data["uav_pos"][0], data["uav_pos"][1], "ro", markersize=6, zorder=6)

            if i == 0:
                ax.set_title("DCEE Autonomous Search Process (Dynamic Environment)")

        summary_fig.savefig("dcee_summary_stages.png", dpi=300)
        print("4阶段总结图像已保存为 dcee_summary_stages.png")

    def plot_dynamic_timeline(self, save_path="dynamic_environment_timeline.png"):
        """绘制源点/风向随时间变化曲线。"""
        if not self.time_history:
            print("没有动态环境时间序列数据可供绘制。")
            return

        t = np.asarray(self.time_history)
        sx = np.asarray(self.source_x_history)
        sy = np.asarray(self.source_y_history)
        wind = np.rad2deg(np.unwrap(np.asarray(self.wind_dir_history)))

        fig, axes = plt.subplots(2, 1, figsize=(10, 8), constrained_layout=True)

        axes[0].plot(t, sx, color="darkgreen", linewidth=2, label="Source x(t)")
        axes[0].plot(t, sy, color="teal", linewidth=2, label="Source y(t)")
        axes[0].set_xlabel("Simulation Time (s)")
        axes[0].set_ylabel("Position (m)")
        axes[0].set_title("Dynamic Source Motion")
        axes[0].grid(True, linestyle=":", alpha=0.5)
        axes[0].legend()

        axes[1].plot(t, wind, color="navy", linewidth=2, label="Wind Direction")
        axes[1].set_xlabel("Simulation Time (s)")
        axes[1].set_ylabel("Angle (deg)")
        axes[1].set_title("Dynamic Wind Direction Rotation")
        axes[1].grid(True, linestyle=":", alpha=0.5)
        axes[1].legend()

        fig.savefig(save_path, dpi=300)
        print(f"动态环境曲线图已保存为: {save_path}")

    def show_final(self):
        """生成并保存总结图，不阻塞显示。"""
        self.plot_multi_stage_summary()
        self.plot_dynamic_timeline()
        plt.ioff()
