import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 页面基础配置
st.set_page_config(page_title="ALM Performance Analysis", layout="wide")

# ==========================================
# 1. 计算引擎与数据模拟
# ==========================================
@st.cache_data
def generate_sector_data(seed, n_stocks, n_sectors=10):
    """行业聚类模型数据生成"""
    np.random.seed(seed)
    n_days = 252
    # 动态计算每个行业的股票数量
    indices = np.arange(n_stocks)
    sector_assignments = np.array_split(indices, n_sectors)
    
    market_f = np.random.normal(0.0005, 0.015, (n_days, 1))
    sector_fs = np.random.normal(0, 0.012, (n_days, n_sectors))
    returns = np.zeros((n_days, n_stocks))
    
    for s in range(n_sectors):
        target_indices = sector_assignments[s]
        for i in target_indices:
            # 强化行业联动强度
            beta_m, beta_s = np.random.uniform(0.7, 1.3), np.random.uniform(1.2, 2.0)
            returns[:, i] = beta_m * market_f.flatten() + beta_s * sector_fs[:, s] + np.random.normal(0, 0.01, n_days)
            
    df = pd.DataFrame(returns)
    return df.cov().values, df.corr().values, df.mean().values

def alm_solver(Sigma, r, r_target, rho, iters=25):
    """增广拉格朗日求解器"""
    n = len(r)
    A = np.vstack([np.ones(n), r])
    b = np.array([1.0, r_target])
    x, lam = np.ones(n)/n, np.zeros(2)
    AtA, Atb = A.T @ A, A.T @ b
    S_reg = Sigma + 1e-10 * np.eye(n)
    history = []
    for _ in range(iters):
        left = S_reg + rho * AtA
        right = rho * Atb - A.T @ lam
        x = np.linalg.solve(left, right)
        res = A @ x - b
        lam += rho * res
        history.append(np.linalg.norm(res))
    return x, history

@st.cache_data
def get_benchmark_comparison(Sigma, r, r_target, rho_range):
    """计算精度对比曲线"""
    alm_errs = [alm_solver(Sigma, r, r_target, rho, iters=20)[1][-1] for rho in rho_range]
    pen_errs = []
    n = len(r)
    A = np.vstack([np.ones(n), r]); b = np.array([1.0, r_target])
    AtA, Atb = A.T @ A, A.T @ b
    S_reg = Sigma + 1e-10 * np.eye(n)
    for rho in rho_range:
        x_p = np.linalg.solve(S_reg + rho * AtA, rho * Atb)
        pen_errs.append(np.linalg.norm(A @ x_p - b))
    return alm_errs, pen_errs

# ==========================================
# 2. 侧边栏交互控制
# ==========================================
st.sidebar.title("控制面板")
seed_val = st.sidebar.number_input("随机种子 (Seed)", value=100)
# 修改为连续拉条，范围 10 到 300
n_dim = st.sidebar.slider("资产维度 (N)", min_value=10, max_value=300, value=100, step=1)
st.sidebar.markdown("---")
# 全局统一的 Rho 测试范围：1e-6 到 1e6，100倍递增
global_rho_list = [1e-6, 1e-4, 1e-2, 1.0, 100.0, 10000.0, 1000000.0]
run_btn = st.sidebar.button("执行计算")

# ==========================================
# 3. 页面主体展示 (田字格布局)
# ==========================================
st.header("增广拉格朗日法 (ALM) 大规模优化实验分析")

if run_btn:
    with st.spinner('正在执行矩阵运算...'):
        Sigma, Corr, r = generate_sector_data(seed_val, n_dim)
        r_target = np.mean(r) * 1.15
        alm_line, pen_line = get_benchmark_comparison(Sigma, r, r_target, global_rho_list)
        
        row1_col1, row1_col2 = st.columns(2)
        row2_col1, row2_col2 = st.columns(2)
        fig_size = (7, 5)

        with row1_col1:
            st.subheader("收敛速度演示")
            fig1, ax1 = plt.subplots(figsize=fig_size)
            colors = plt.cm.viridis(np.linspace(0, 1, len(global_rho_list)))
            for i, rho in enumerate(global_rho_list):
                _, hist = alm_solver(Sigma, r, r_target, rho)
                ax1.plot(hist, 'o-', label=f'rho={rho:.0e}', markersize=3, color=colors[i], linewidth=1.5)
            ax1.set_yscale('log')
            ax1.set_xlabel("Iteration Step")
            ax1.set_ylabel("Residual ||Ax - b||")
            ax1.legend(fontsize=8, ncol=2); ax1.grid(True, linestyle='--', alpha=0.6)
            st.pyplot(fig1)

        with row1_col2:
            st.subheader("数值精度对比")
            fig2, ax2 = plt.subplots(figsize=fig_size)
            ax2.plot(global_rho_list, pen_line, 'ro--', label='Penalty Method')
            ax2.plot(global_rho_list, alm_line, 'bs-', label='ALM (Proposed)')
            ax2.set_xscale('log'); ax2.set_yscale('log')
            ax2.set_xlabel("Penalty Parameter (Rho)")
            ax2.set_ylabel("Final Residual")
            ax2.legend(); ax2.grid(True, linestyle='--', alpha=0.6)
            st.pyplot(fig2)

        with row2_col1:
            st.subheader("资产相关性矩阵")
            fig3, ax3 = plt.subplots(figsize=fig_size)
            im = ax3.imshow(Corr, cmap='RdBu_r', vmin=-1, vmax=1)
            plt.colorbar(im, ax=ax3, fraction=0.046, pad=0.04)
            ax3.axis('off')
            st.pyplot(fig3)

        with row2_col2:
            st.subheader("资产最终权重分布")
            fig4, ax4 = plt.subplots(figsize=fig_size)
            # 使用典型值 rho=1.0 展示结果
            x_opt, _ = alm_solver(Sigma, r, r_target, 1.0, iters=30)
            ax4.stem(range(len(x_opt)), x_opt, markerfmt=' ', basefmt="r-")
            ax4.set_xlabel("Asset Index")
            ax4.set_ylabel("Weight")
            ax4.grid(True, linestyle='--', alpha=0.6)
            st.pyplot(fig4)

    st.success(f"计算完成。当前维度: {n_dim} | 惩罚参数覆盖范围: 10^-6 至 10^6")
else:
    st.info("请在左侧侧边栏配置参数后点击执行。")