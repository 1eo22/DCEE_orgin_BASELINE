import numpy as np
import time
import copy
import matplotlib.pyplot as plt
from Environment.env_config import EnvConfig, UAVConfig
from Environment.world import Environment
from InferenceEngine.inference_config import InferenceConfig
from InferenceEngine.particle_filter import ParticleFilter
from Planner.planner_config import PlannerConfig
from Planner.predictor import Predictor
from Planner.objective_function import ObjectiveFunction
from Planner.dcee_planner import DCEEPlanner
from utils import Visualizer
from utils2 import PerformanceTracker

def run_simulation(enable_vis=True):
    print("="*50)
    print("DCEE Autonomous Search Simulation Starting...")
    print("="*50)

    # 1. 初始化配置 (Initialization)
    env_cfg = EnvConfig()
    uav_cfg = UAVConfig()
    inf_cfg = InferenceConfig()
    plan_cfg = PlannerConfig()

    # 将推理先验范围同步到当前地图边界，避免地图尺寸变化后先验仍固定在 50x50。
    inf_cfg.area_x_range = (env_cfg.x_min, env_cfg.x_max)
    inf_cfg.area_y_range = (env_cfg.y_min, env_cfg.y_max)
    inf_cfg.area_z_range = (env_cfg.z_min, env_cfg.z_max)

    # 2. 实例化各个模块 (Instantiation)
    # --- 环境 ---
    env = Environment(env_cfg, uav_cfg)
    
    # --- 推理引擎 (粒子滤波) ---
    pf = ParticleFilter(inf_cfg)
    
    # --- 决策规划器 ---
    predictor = Predictor(env.sensor) 
    obj_func = ObjectiveFunction(
        exploration_weight=plan_cfg.exploration_weight,
        exploitation_weight=plan_cfg.exploitation_weight
    )
    planner = DCEEPlanner(plan_cfg, uav_cfg, predictor, obj_func)

    # --- 可视化 ---
    vis = Visualizer(env_cfg, uav_cfg) if enable_vis else None
    
    # --- 性能追踪 ---
    tracker = PerformanceTracker(env_cfg)

    # 3. 重置环境获取初始状态
    current_pos = env.reset()
    print(f"无人机初始位置: {current_pos}")
    print(f"地图边界: x[{env_cfg.x_min}, {env_cfg.x_max}], y[{env_cfg.y_min}, {env_cfg.y_max}]")
    print(f"初始真实源位置: {env.true_source_pos}")
    print(f"初始真实风向: {np.rad2deg(env.true_wind_dir):.1f} deg")
    print(f"最大步数预算: {env_cfg.max_steps}")
    print("-" * 30)

    # 4. 主仿真循环 (Main Loop)
    start_time = time.time()
    
    try:
        for k in range(env_cfg.max_steps):
            # A. 决策 (Planning)
            action_idx = planner.plan(pf.particles, pf.weights, current_pos)
            
            # B. 执行 (Action)
            next_pos, measurement, done, info = env.step(action_idx)
            
            # C. 估计 (Inference)
            pf.update(measurement, next_pos)
            
            # D. 获取当前 Belief 状态统计量
            s_bar, uncertainty = pf.get_belief_stats()
            
            # 记录 RMSE 性能
            tracker.record_rmse(k, s_bar)
            
            # E. 记录快照 (用于 4 阶段总结图)
            if vis:
                vis.save_snapshot(
                    k + 1,
                    next_pos,
                    pf.particles,
                    pf.weights,
                    true_source_pos=info.get("true_source_pos"),
                    true_wind_dir=info.get("true_wind_dir"),
                    sim_time=info.get("sim_time")
                )
                # 如果成功或结束，确保后续的总结图槽位都有数据
                if done:
                    last_data = {
                        'uav_pos': next_pos.copy(),
                        'particles': copy.deepcopy(pf.particles),
                        'weights': pf.weights.copy(),
                        'traj_x': list(vis.traj_x),
                        'traj_y': list(vis.traj_y),
                        'true_source_pos': np.array(info.get("true_source_pos"), dtype=float),
                        'true_wind_dir': float(info.get("true_wind_dir", env.true_wind_dir)),
                        'sim_time': float(info.get("sim_time", env.current_time))
                    }
                    for target in vis.target_steps:
                        if target not in vis.snapshots:
                            vis.snapshots[target] = last_data
            
            # F. 更新可视化 (Visualizer)
            if vis and k % 2 == 0: # 每2步更新一次画面以平衡性能
                vis.update(
                    next_pos,
                    pf.particles,
                    pf.weights,
                    true_source_pos=info.get("true_source_pos"),
                    true_wind_dir=info.get("true_wind_dir"),
                    sim_time=info.get("sim_time")
                )
            
            # F. 打印进度 (每 10 步打印一次或关键信息)
            if k % 10 == 0 or info['success']:
                print(f"Step {k:03d} | Pos: {next_pos} | Meas: {measurement:.4f} | "
                      f"Est Source: {s_bar} | True Source: {info.get('true_source_pos')} | "
                      f"Wind: {np.rad2deg(info.get('true_wind_dir', 0.0)):.1f}deg | Uncert: {uncertainty:.2f}")
            
            # 更新当前位置
            current_pos = next_pos
            
            # G. 检查是否结束
            if done:
                print("-" * 30)
                if info['success']:
                    print(f" 成功！在第 {k} 步定位到源头！")
                else:
                    print(" 任务超时：已达到最大飞行预算。")
                break
                
    except KeyboardInterrupt:
        print("\n仿真被用户手动中断。")

    if vis:
        vis.show_final()
    
    # 绘制并保存 RMSE 曲线
    tracker.plot_rmse_curve()
    
    # 最终统一显示所有图表 (阻塞)
    print("正在打开总结图表...")
    plt.show()

    end_time = time.time()
    print("="*50)
    print(f"仿真结束。总耗时: {end_time - start_time:.2f} 秒")
    print("="*50)

if __name__ == "__main__":
    run_simulation(enable_vis=True)
