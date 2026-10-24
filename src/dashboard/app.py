import os, sys, json
import numpy as np

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(os.path.dirname(current_dir)))
if not os.path.exists(os.path.join(project_root, 'results')):
    project_root = os.getcwd()
results_dir = os.path.join(project_root, 'results')

sys.path.insert(0, project_root)

import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(page_title="PCRL-PCM Dashboard", page_icon="❄️", layout="wide")

st.title("❄️ PCRL-PCM: Điều khiển Kho Lạnh Thông Minh")
st.markdown("*Physics-Constrained RL cho TES-PCM dịch tải làm mát cắt đỉnh điện*")

@st.cache_data
def load_data():
    dp = os.path.join(results_dir, 'dashboard_data.npz')
    if not os.path.exists(dp):
        return None
    loaded = dict(np.load(dp, allow_pickle=True))
    raw = {}
    for k, v in loaded.items():
        if isinstance(v, np.ndarray) and v.ndim == 0:
            raw[k] = v.item()
        else:
            raw[k] = v
    return raw

raw = load_data()

if raw is None:
    st.error("Chưa có dữ liệu. Chạy lệnh: `python -m src.evaluate`")
    st.stop()

methods_order = ['PCRL', 'RL+LSTM', 'PureRL', 'MPC', 'RuleBased', 'RuleBased-Spr', 'No-TES']
available = [m for m in methods_order if f'{m}_data' in raw]
prices = raw.get('prices', np.ones(24)*1500)
loads = raw.get('loads', np.ones(24)*5)
hours_24 = np.arange(24)
price_hours = np.arange(len(prices)) * 24.0 / len(prices)

colors = {
    'PCRL': '#00CC96',
    'RL+LSTM': '#AB63FA',
    'PureRL': '#636EFA',
    'MPC': '#FFA15A',
    'RuleBased': '#19D3F3',
    'RuleBased-Spr': '#B6E880',
    'No-TES': '#EF553B'
}

tab1, tab2, tab3, tab4 = st.tabs(["📈 Tổng quan SoC & Nhiệt độ", "⚡ Công suất Sạc/Xả", "💰 So sánh Chi phí", "📋 Bảng Chỉ số"])

with tab1:
    st.subheader("Trạng thái Tích trữ Lạnh (SoC) và Nhiệt độ PCM")
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06,
                        subplot_titles=("State of Charge (1 = Đá, 0 = Nước)", "Nhiệt độ Trung bình PCM (°C)", "Giá Điện (VND/kWh)"))

    for method in available:
        d = raw[f'{method}_data']
        h = d['hour']
        n = len(h)
        h_plot = np.array(h) if len(h) <= 500 else np.array(h)[::max(1, len(h)//500)]

        step = max(1, n // 500)
        h_ds = np.array(h)[::step]
        SoC_ds = np.array(d['SoC'])[::step]
        T_ds = np.array(d['T_avg'])[::step]

        fig.add_trace(go.Scatter(x=h_ds, y=SoC_ds, name=method,
                                 line=dict(color=colors.get(method, '#888'), width=2)), row=1, col=1)
        fig.add_trace(go.Scatter(x=h_ds, y=T_ds, name=f'{method} T',
                                 line=dict(color=colors.get(method, '#888'), width=1, dash='dot'),
                                 showlegend=False), row=2, col=1)

    fig.add_trace(go.Bar(x=price_hours, y=prices, name='Giá điện',
                         width=24.0 / len(prices),
                         marker_color='rgba(255,215,0,0.5)',
                         marker_line_color='gold', showlegend=False), row=3, col=1)

    fig.update_yaxes(title_text="SoC", row=1, col=1, range=[-0.05, 1.05])
    fig.update_yaxes(title_text="T (°C)", row=2, col=1)
    fig.update_yaxes(title_text="VND/kWh", row=3, col=1)
    fig.update_xaxes(title_text="Giờ", row=3, col=1, dtick=2, range=[-0.5, 23.5])
    fig.update_layout(height=650, hovermode='x unified', legend=dict(orientation='h', y=1.12))
    st.plotly_chart(fig, use_container_width=True)
with tab2:
    st.subheader("Công suất Sạc/Xả PCM (kW)")
    st.markdown("*Dương = Xả lạnh (giải nhiệt), Âm = Sạc lạnh (tích trữ đá)*")

    fig2 = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06,
                         subplot_titles=("Công suất PCM (kW)", "Phụ tải Làm mát (kW)"))

    for method in available:
        d = raw[f'{method}_data']
        n_pts = len(d['hour'])
        step = max(1, n_pts // 500)
        h_ds = np.array(d['hour'])[::step]
        act_ds = np.array(d['action'])[::step] * 10.0
          
        fig2.add_trace(go.Scatter(x=h_ds, y=act_ds, name=method,
                                  line=dict(color=colors.get(method, '#888'), width=2)), row=1, col=1)

    fig2.add_hline(y=0, line_dash="dash", line_color="gray", row=1, col=1)
    fig2.add_trace(go.Scatter(x=hours_24, y=loads, name='Phụ tải',
                              fill='tozeroy', line=dict(color='red', width=2),
                              fillcolor='rgba(255,0,0,0.1)', showlegend=False), row=2, col=1)

    fig2.update_yaxes(title_text="Công suất (kW)", row=1, col=1)
    fig2.update_yaxes(title_text="Tải (kW)", row=2, col=1)
    fig2.update_xaxes(title_text="Giờ", row=2, col=1, dtick=2, range=[-0.5, 23.5])
    fig2.update_layout(height=550, hovermode='x unified', legend=dict(orientation='h', y=1.12))
    st.plotly_chart(fig2, use_container_width=True)

with tab3:
    st.subheader("Chi phí Tích lũy theo Giờ")
    fig3 = go.Figure()
    for method in available:
        d = raw[f'{method}_data']
        n_pts = len(d['hour'])
        step = max(1, n_pts // 500)
        h_ds = np.array(d['hour'])[::step]
        cost_ds = np.array(d['step_cost'])[::step]
        cumulative = np.cumsum(cost_ds)
        fig3.add_trace(go.Scatter(x=h_ds, y=cumulative, name=method,
                                  line=dict(color=colors.get(method, '#888'), width=2)))
    fig3.update_xaxes(title_text="Giờ", dtick=2, range=[-0.5, 23.5])
    fig3.update_yaxes(title_text="Chi phí lũy kế (VND)")
    fig3.update_layout(height=400, hovermode='x unified', legend=dict(orientation='h', y=1.12))
    st.plotly_chart(fig3, use_container_width=True)

    st.subheader("So sánh Tổng Chi phí")
    total_costs = {}
    for method in available:
        d = raw[f'{method}_data']
        total_costs[method] = sum(d['step_cost'])

    fig_bar = go.Figure()
    fig_bar.add_trace(go.Bar(x=list(total_costs.keys()), y=list(total_costs.values()),
                             marker_color=[colors.get(m, '#888') for m in total_costs.keys()],
                             text=[f"{v:,.0f}" for v in total_costs.values()], textposition='auto'))
    fig_bar.update_layout(height=400, yaxis_title="Tổng Chi phí (VND)")
    st.plotly_chart(fig_bar, use_container_width=True)

with tab4:
    st.subheader("Bảng Chỉ số Định lượng")
    baseline_c = total_costs.get('Baseline', max(total_costs.values())) if total_costs else 1

    rows = []
    for method in available:
        d = raw[f'{method}_data']
        c = sum(d['step_cost'])
        saving = (baseline_c - c) / baseline_c * 100 if baseline_c > 0 else 0
        peak_pcm = max(abs(a) * 10.0 for a in d['action'])
        phys_per_step = d['phys_cum'][-1] / len(d['hour']) if d.get('phys_cum') else 0
        dt_h = (d['hour'][1] - d['hour'][0]) if len(d['hour']) > 1 else 1 / 30
        comfort_Kh = float(np.sum(d.get('comfort', np.zeros(len(d['hour']))))) * dt_h
        rows.append({
            'Phương pháp': method,
            'Tổng chi phí (VND)': f"{c:,.0f}",
            'Tiết kiệm (%)': f"{saving:+.1f}%",
            'Công suất đỉnh PCM (kW)': f"{peak_pcm:.1f}",
            'Vi phạm tiện nghi (K·h)': f"{comfort_Kh:.3f}",
            'Phần dư vật lý/step': f"{phys_per_step:.4f}",
            'SoC trung bình': f"{np.mean(d['SoC']):.3f}",
        })
    st.dataframe(rows, use_container_width=True, hide_index=True)

    st.subheader("Đánh giá Hiệu quả")
    col1, col2 = st.columns(2)
    with col1:
        for method in available:
            d = raw[f'{method}_data']
            c = sum(d['step_cost'])
            saving = (baseline_c - c) / baseline_c * 100 if baseline_c > 0 else 0
            st.metric(label=f"{method} Tiết kiệm", value=f"{saving:+.1f}%")

    with col2:
        st.markdown("### Ghi chú")
        st.markdown("""
        Năm cấu hình so sánh (đề cương mục 6.4):

        - **PCRL** — SAC + hai cơ chế vật lý: phạt mềm λ(φ)·‖r̂‖² và chiếu an toàn cứng
        - **RL+LSTM** — SAC + surrogate dữ liệu-thuần (đối chứng: có surrogate nhưng không vật lý)
        - **PureRL** — SAC không ràng buộc vật lý
        - **MPC** — quy hoạch động, dự báo hoàn hảo, chân trời 24 h, bước 30 phút (mốc thực nghiệm mạnh, không phải trần tối ưu)
        - **RuleBased** — luật ưu tiên công suất: bảo đảm tải trước, giá sau
        - **RuleBased-Spr** — như trên nhưng trải phẳng công suất nạp ban đêm ( đối chứng về đỉnh nạp)
        - **No-TES** — không trữ lạnh, chiller đủ tải chạy trực tiếp (tham chiếu)

        Bảng trên đọc thẳng từ `results/dashboard_data.npz`; không có con số nào
        được ghi cứng trong trang này. Kết quả nhiều seed kèm khoảng tin cậy và
        kiểm định Wilcoxon nằm ở `results/summary.json`.
        """)

st.sidebar.header("⚙️ Thông số")
st.sidebar.markdown("### Vật liệu PCM (nước/đá)")
st.sidebar.markdown("- T_melt = 0 °C, T_freeze = −0.5 °C (trễ nhiệt)")
st.sidebar.markdown("- Lòng bể 1,00 × 0,60 × 0,45 m = 0,27 m³ (**25,1 kWh** nhiệt ẩn)")
st.sidebar.markdown("- 20 tấm trao đổi nhiệt, bước 50 mm → A = 10,8 m²")
st.sidebar.markdown("- Miền 1D = ô đơn vị dày 25 mm (nửa lớp PCM), 30 nút")
st.sidebar.markdown("- Bộ trao đổi nhiệt chiếm 20% thể tích đầu bể")
st.sidebar.markdown("- h_eff: 5.000 W/(m³·K)")
st.sidebar.markdown("### Thiết bị")
st.sidebar.markdown("- COP chiller: 2,96 (truc tiep) / 2,17 (nap da)")
st.sidebar.markdown("- **Công suất chiller: 8 kW nhiệt** — nhỏ hơn đỉnh tải, nên giờ cao điểm buộc phải dùng kho lạnh")
st.sidebar.markdown("- P_max sạc/xả: 10 kW nhiệt")
st.sidebar.markdown("- Công suất hợp đồng: 3 kW điện")
st.sidebar.markdown("---")
st.sidebar.markdown("### Kịch bản")
st.sidebar.markdown("- Giá điện **TOU EVN** (TT 16/2014/TT-BCT): thấp điểm 1.190 / bình thường 1.834 / cao điểm 3.314 VND/kWh")
st.sidebar.markdown("- Cao điểm 9–11 h và 17–20 h; thấp điểm 22–4 h")
st.sidebar.markdown("- Tải lạnh: mô hình RC (ISO 13790) + EPW Hà Nội, đỉnh ~10 kW")
st.sidebar.markdown("- Tiện nghi: setpoint 24 °C, dải ±1 K")
