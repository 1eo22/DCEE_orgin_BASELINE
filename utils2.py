import matplotlib.pyplot as plt
import numpy as np

class PerformanceTracker:
    """
    DCEE 性能追踪工具 (RMSE 绘图)
    负责记录估计位置与真实位置之间的 RMSE 曲线
    """
    def __init__(self, env_cfg):
        self.env_cfg = env_cfg
        self.true_source_pos = env_cfg.source_pos
        
        # 历史记录
        self.time_history = []
        self.rmse_history = []
        
    def record_rmse(self, current_time, estimated_s_bar):
        """
        计算并记录当前时刻的 RMSE
        RMSE = sqrt((sx-sx_true)^2 + (sy-sy_true)^2 + (sz-sz_true)^2)
        """
        # 计算欧几里得距离作为误差
        error = np.linalg.norm(estimated_s_bar - self.true_source_pos)
        
        self.time_history.append(current_time)
        self.rmse_history.append(error)
        
    def _moving_average(self, data, window_size=10):
        """移动平均平滑处理"""
        if len(data) < window_size:
            return data
        window = np.ones(int(window_size)) / float(window_size)
        return np.convolve(data, window, 'same')

    def plot_rmse_curve(self, save_path="rmse_convergence.png"):
        """绘制 RMSE 随时间变化的曲线图"""
        if not self.time_history:
            print("没有 RMSE 数据可供绘制。")
            return

        plt.figure(figsize=(10, 6))
        
        # 1. 绘制原始曲线 (浅色)
        plt.plot(self.time_history, self.rmse_history, color='lightblue', 
                 alpha=0.5, linewidth=1, label='Raw RMSE')
        
        # 2. 绘制平滑曲线 (深色)
        smooth_rmse = self._moving_average(self.rmse_history, window_size=max(5, len(self.rmse_history)//20))
        plt.plot(self.time_history, smooth_rmse, color='royalblue', 
                 linewidth=2, label='Smoothed RMSE (Moving Average)')
        
        # 图表细节
        plt.xlabel('Simulation Time (s)')
        plt.ylabel('RMSE (m)')
        plt.title('Source Location Estimation Error (RMSE)')
        plt.grid(True, linestyle=':', alpha=0.6)
        plt.legend()
        
        # 保存图像
        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        print(f"RMSE 收敛曲线已保存至: {save_path}")
        # 不在此处调用 plt.show()，交由主程序统一控制显示
