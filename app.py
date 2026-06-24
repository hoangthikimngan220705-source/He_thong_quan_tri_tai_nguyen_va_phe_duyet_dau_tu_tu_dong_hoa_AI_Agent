import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
import os

# ==============================================================================
# 1. THIẾT KẾ ĐỘC QUYỀN VỚI TÔNG MÀU SANG TRỌNG: ROYAL AMETHYST & CYBER GOLD
# ==============================================================================
st.set_page_config(
    page_title="Hệ thống Quản trị Tài nguyên và Phê duyệt Đầu tư Tự động hóa AI Agent",
    page_icon="🦾",
    layout="wide"
)

st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&display=swap');
    
    html, body, [class*="css"], .stApp { 
        background-color: #0A0F1D !important; 
        color: #E2E8F0 !important;
        font-family: 'Space Grotesk', sans-serif !important;
    }
    
    [data-testid="stSidebar"] {
        background-color: #111827 !important;
        border-right: 1px solid #1F2937;
    }
    
    .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6, .stApp p, .stApp span, .stApp div {
        color: #E2E8F0 !important;
    }
    
    .main-title { 
        font-size: 26px; 
        font-weight: 700; 
        background: linear-gradient(135deg, #F59E0B 0%, #D946EF 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        letter-spacing: -0.5px; 
        margin-bottom: 4px; 
    }
    .sub-title { font-size: 13px; color: #9CA3AF; margin-bottom: 35px; font-weight: 400; line-height: 1.6; }
    
    .control-box {
        background: #111827;
        padding: 22px;
        border-radius: 12px;
        border: 1px solid #1F2937;
        margin-bottom: 25px;
    }
    
    .kpi-container { display: flex; gap: 20px; margin-bottom: 25px; }
    .kpi-card { 
        background: #111827; 
        padding: 24px; 
        border-radius: 14px; 
        border: 1px solid #1F2937;
        border-left: 5px solid #D946EF;
        width: 100%;
    }
    
    .insight-card {
        background: #111827;
        padding: 30px;
        border-radius: 16px;
        border: 1px solid #1F2937;
        margin-top: 15px;
    }
    
    .stDataFrame div { color: #FFFFFF !important; }
    </style>
""", unsafe_allow_html=True)

STRATEGIC_COLOR_PALETTE = {
    'Phân khu Đột phá Chuỗi giá trị (Autonomous Edge)': '#38BDF8',      
    'Phân khu Kiểm soát Cốt lõi (Human-centric Guardrail)': '#F43F5E', 
    'Danh mục Tối ưu & Thử nghiệm (Incubation Pipeline)': '#FBBF24',   
    'Vùng Duy trì Cơ bản (Standard Operation)': '#9CA3AF'
}

# ==============================================================================
# 2. KHAI THÁC DỮ LIỆU THỰC TẾ WORKBANK - ĐỒNG BỘ 100% CHO KHOA HỌC MÁY TÍNH
# ==============================================================================
@st.cache_data
def load_and_process_workbank_data():
    try:
        required_files = ['task_statement_with_metadata.csv', 'domain_worker_desires.csv', 'expert_rated_technological_capability.csv', 'domain_worker_metadata.csv']
        for f in required_files:
            if not os.path.exists(f):
                return None, f"Hệ thống không tìm thấy file cấu trúc thực tế: {f}"
                
        meta_df = pd.read_csv('task_statement_with_metadata.csv')
        worker_df = pd.read_csv('domain_worker_desires.csv')
        expert_df = pd.read_csv('expert_rated_technological_capability.csv')
        
        agg_expert = expert_df.groupby('Task ID')['Automation Capacity Rating'].mean().reset_index()
        agg_worker = worker_df.groupby('Task ID')['Automation Desire Rating'].mean().reset_index()

        reason_cols = [
            'Reasons for Automation Desire - Free Time', 'Reasons for Automation Desire - Repetitive',
            'Reasons for Automation Desire - Human Error', 'Reasons for Automation Desire - Stress',
            'Reasons for Automation Desire - Difficulty', 'Reasons for Automation Desire - Scale'
        ]
        agg_reasons = worker_df.groupby('Task ID')[reason_cols].sum().reset_index()

        merged = pd.merge(agg_expert, agg_worker, on='Task ID', how='inner')
        merged = pd.merge(merged, agg_reasons, on='Task ID', how='inner')
        final_df = pd.merge(merged, meta_df, on='Task ID', how='inner')

        final_df.rename(columns={
            'Automation Capacity Rating': 'ai_capability',
            'Automation Desire Rating': 'worker_desire',
            'Occupation (O*NET-SOC Title)': 'Occupation',
            'Task': 'Task Statement'
        }, inplace=True)

        final_df['Occupation Mean Annual Wage'] = pd.to_numeric(final_df['Occupation Mean Annual Wage'], errors='coerce').fillna(118000)
        final_df['employment'] = pd.to_numeric(final_df['Occupation Employment'], errors='coerce').fillna(6000)

        if 'Skill (O*NET Work Activity)' in final_df.columns:
            final_df['Skill_Clean'] = final_df['Skill (O*NET Work Activity)'].astype(str).str.replace(r"[\[\]']", "", regex=True)
            final_df['Skill_Category'] = final_df['Skill_Clean'].apply(lambda x: x.split(',')[0] if ',' in x else x)
        else:
            final_df['Skill_Category'] = 'Computer Science Systems Framework'

        final_df['Occupation'] = final_df['Occupation'].astype(str)
        lower_occ = final_df['Occupation'].str.lower()
        
        cs_regex = r'(computer|software|developer|programmer|network|security|systems analyst|infosec)'
        df_filtered = final_df[lower_occ.str.contains(cs_regex, regex=True, na=False)].copy()
        
        if df_filtered.empty:
            df_filtered = final_df.copy()
            
        df_filtered = df_filtered.loc[:, ~df_filtered.columns.duplicated()].copy()
        df_filtered = df_filtered.dropna(subset=['Occupation', 'Task Statement'])
        
        df_filtered['priority_score'] = (
            (df_filtered['ai_capability'] * 0.6 + df_filtered['worker_desire'] * 0.4) * np.log10(df_filtered['Occupation Mean Annual Wage'] * np.sqrt(df_filtered['employment']))
        ).round(2)
        
        return df_filtered, None
    except Exception as e:
        return None, str(e)

working_universe, error_msg = load_and_process_workbank_data()

if error_msg:
    st.error(f"⚠️ Cảnh báo lỗi cấu trúc tệp tin dữ liệu: {error_msg}")
else:
    # ==============================================================================
    # 3. GIAO DIỆN PANEL ĐIỀU KHIỂN & PHÂN TÁCH BÁO CÁO CHIẾN LƯỢC
    # ==============================================================================
    st.sidebar.markdown("### 🧬 ARCHITECTURE PANEL")
    roles_list = ['Toàn bộ phân hệ Khoa học Máy tính'] + list(working_universe['Occupation'].unique())
    selected_role = st.sidebar.selectbox("Lựa chọn vị trí nhân sự:", roles_list)

    if selected_role != 'Toàn bộ phân hệ Khoa học Máy tính':
        dataset = working_universe[working_universe['Occupation'] == selected_role].copy()
    else:
        dataset = working_universe.copy()

    st.markdown("<div class='main-title'>🦾 HỆ THỐNG QUẢN TRỊ TÀI NGUYÊN VÀ PHÊ DUYỆT ĐẦU TƯ TỰ ĐỘNG HÓA AI AGENT TRONG DOANH NGHIỆP</div>", unsafe_allow_html=True)
    st.markdown("<div class='sub-title'>Hệ thống Dashboard phân cấp quản trị doanh nghiệp, tối ưu hóa danh mục vốn và hoạch định bài toán kinh tế (ROI) triển khai Đặc vụ thông minh trong khối ngành Khoa học Máy tính.</div>", unsafe_allow_html=True)

    tab_overview, tab_matrix, tab_diagnostic, tab_interactive_editor = st.tabs([
        "📈 Tổng Quan Tài Nguyên", 
        "🔮 Ma Trận Điều Phối Đặc Vụ", 
        "🧪 Phòng Chẩn Đoán Tác Vụ",
        "📊 Bảng Điều Phối Động"
    ])

    if 'global_cutoff_point' not in st.session_state:
        st.session_state['global_cutoff_point'] = 3.5

    def classify_division(row, cut_point):
        if row['ai_capability'] >= cut_point and row['worker_desire'] >= cut_point:
            return 'Phân khu Đột phá Chuỗi giá trị (Autonomous Edge)'
        elif row['ai_capability'] >= cut_point and row['worker_desire'] < cut_point:
            return 'Phân khu Kiểm soát Cốt lõi (Human-centric Guardrail)'
        elif row['ai_capability'] < cut_point and row['worker_desire'] >= cut_point:
            return 'Danh mục Tối ưu & Thử nghiệm (Incubation Pipeline)'
        else:
            return 'Vùng Duy trì Cơ bản (Standard Operation)'

    dataset['Strategic_Division'] = dataset.apply(lambda r: classify_division(r, st.session_state['global_cutoff_point']), axis=1)

    # --------------------------------------------------------------------------
    # TAB 1: TỔNG QUAN TÀI NGUYÊN
    # --------------------------------------------------------------------------
    with tab_overview:
        metric_total = len(dataset)
        metric_edge = len(dataset[dataset['Strategic_Division'] == 'Phân khu Đột phá Chuỗi giá trị (Autonomous Edge)'])
        pct_edge = (metric_edge / metric_total * 100) if metric_total > 0 else 0
        avg_salary = dataset['Occupation Mean Annual Wage'].mean()
        
        st.markdown(f"""
            <div class='kpi-container'>
                <div class='kpi-card'>
                    <div style='color: #9CA3AF; font-size: 13px;'>📋 Quy mô tác vụ kỹ thuật phân rã thực tế</div>
                    <div style='font-size: 30px; font-weight: 700; color: #F59E0B;'>{metric_total:,} tác vụ</div>
                </div>
                <div class='kpi-card' style='border-left-color: #38BDF8;'>
                    <div style='color: #9CA3AF; font-size: 13px;'>⚡ Tỷ lệ sẵn sàng phân phối Đặc vụ tự trị</div>
                    <div style='font-size: 30px; font-weight: 700; color: #38BDF8;'>{pct_edge:.1f}%</div>
                </div>
                <div class='kpi-card' style='border-left-color: #FBBF24;'>
                    <div style='color: #9CA3AF; font-size: 13px;'>💰 Thu nhập năm trung bình phân khúc công nghệ</div>
                    <div style='font-size: 30px; font-weight: 700; color: #FBBF24;'>${avg_salary:,.0f}</div>
                </div>
            </div>
        """, unsafe_allow_html=True)
        
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Cơ cấu phân vị tác vụ theo phân vùng chiến lược**")
            counts = dataset['Strategic_Division'].value_counts().reset_index()
            fig_bar = px.bar(counts, x='count', y='Strategic_Division', orientation='h', color='Strategic_Division', color_discrete_map=STRATEGIC_COLOR_PALETTE, text_auto=True)
            fig_bar.update_layout(template="plotly_dark", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', showlegend=False, yaxis_title=None, height=320)
            st.plotly_chart(fig_bar, use_container_width=True)
        with c2:
            st.markdown("**⭐ DANH SÁCH TÁC VỤ KHOA HỌC MÁY TÍNH CÓ CHỈ SỐ ƯU TIÊN PHÁT TRIỂN CAO NHẤT**")
            st.dataframe(dataset.sort_values(by='priority_score', ascending=False)[['Occupation', 'Task Statement', 'priority_score']].head(5), hide_index=True, use_container_width=True)

    # --------------------------------------------------------------------------
    # TAB 2: MA TRẬN PHÂN TẦNG QUYẾT ĐỊNH
    # --------------------------------------------------------------------------
    with tab_matrix:
        st.subheader("🔮 Ma trận phân tầng điều phối và ranh giới quản trị Đặc vụ AI")
        st.markdown("<div class='control-box'>", unsafe_allow_html=True)
        col_s1, col_s2 = st.columns(2)
        with col_s1:
            slider_val = st.slider("🎚️ **Điều chỉnh điểm tọa độ cắt ranh giới ma trận:**", 1.0, 5.0, st.session_state['global_cutoff_point'], 0.1, key="main_matrix_slider")
            st.session_state['global_cutoff_point'] = slider_val
        with col_s2:
            size_mode = st.radio("🌌 **Cơ chế biểu diễn kích thước đốm dữ liệu thực tế:**", ["Theo Giá trị Tài chính Lương hằng năm", "Theo Quy mô Lực lượng Lao động"], horizontal=True)
        st.markdown("</div>", unsafe_allow_html=True)
        
        dataset['Strategic_Division'] = dataset.apply(lambda r: classify_division(r, slider_val), axis=1)
        metric_size = 'Occupation Mean Annual Wage' if "Lương" in size_mode else 'employment'
        
        fig_scatter = px.scatter(
            dataset, x='worker_desire', y='ai_capability', color='Strategic_Division', size=metric_size,
            color_discrete_map=STRATEGIC_COLOR_PALETTE, hover_name='Occupation',
            hover_data={'Task Statement': True, 'priority_score': True},
            labels={'worker_desire': 'Nhu cầu mong muốn giải phóng áp lực lao động (Human Desire)', 'ai_capability': 'Năng lực đáp ứng thực tế của AI (AI Capacity)'},
            height=580, size_max=25
        )
        fig_scatter.add_shape(type="line", x0=1, y0=slider_val, x1=5, y1=slider_val, line=dict(color="#374151", width=2, dash="dash"))
        fig_scatter.add_shape(type="line", x0=slider_val, y0=1, x1=slider_val, y1=5, line=dict(color="#374151", width=2, dash="dash"))
        fig_scatter.update_layout(template="plotly_dark", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', xaxis=dict(range=[0.8, 5.2]), yaxis=dict(range=[0.8, 5.2]))
        st.plotly_chart(fig_scatter, use_container_width=True)

    # --------------------------------------------------------------------------
    # TAB 3: PHÒNG CHẨN ĐOÁN VÀ ĐỀ XUẤT KIẾN TRÚC AGENT
    # --------------------------------------------------------------------------
    with tab_diagnostic:
        st.subheader("🧪 Phòng phân tích chuyên sâu căn nguyên áp lực công việc")
        task_list = dataset['Task Statement'].unique().tolist()
        if task_list:
            selected_task = st.selectbox("Lựa chọn đầu việc kỹ thuật cụ thể từ hệ thống dữ liệu:", task_list)
            row = dataset[dataset['Task Statement'] == selected_task].iloc[0]
            color_code = STRATEGIC_COLOR_PALETTE.get(row['Strategic_Division'], '#FFFFFF')
            
            st.markdown(f"""
            <div class='insight-card'>
                <h4 style='color: #F59E0B; font-weight:700;'>🧪 BÓC TÁCH CẤU TRÚC ĐỘNG LỰC DỮ LIỆU KHẢO SÁT CHUYÊN SÂU</h4>
                <p style='font-size:16px; font-weight:600; line-height:1.6;'>"{selected_task}"</p>
                <p style='color:#9CA3AF; font-size:13px;'><b>Chức danh chức nghiệp O*NET:</b> {row['Occupation']}</p>
                <hr style='border: 0; border-top: 1px solid #1F2937; margin: 20px 0;'>
                <div style='display: grid; grid-template-columns: 1fr 1fr; gap: 20px;'>
                    <p style='font-size:14px; margin:0;'>💳 <b>Quỹ lương vận hành hằng năm:</b> ${row['Occupation Mean Annual Wage']:,.0f}/năm</p>
                    <p style='font-size:14px; margin:0;'>📈 <b>Trọng số ưu tiên phát triển:</b> <span style='font-weight:700; color:#D946EF;'>{row['priority_score']} điểm</span></p>
                </div>
                <h3 style='color:{color_code}; font-weight: 700; margin-top: 15px;'>🔮 ĐỊNH HƯỚNG KIẾN TRÚC: {row['Strategic_Division'].upper()}</h3>
            </div>
            """, unsafe_allow_html=True)
            
            g_c1, g_c2, p_c = st.columns([1, 1, 1.4])
            with g_c1:
                fig_g1 = go.Figure(go.Indicator(mode="gauge+number", value=row['ai_capability'], title={'text': "🤖 Khả năng đáp ứng của AI", 'font': {'size': 12}}, gauge={'axis': {'range': [1, 5]}, 'bar': {'color': '#D946EF'}, 'threshold': {'line': {'color': "red", 'width': 2}, 'value': st.session_state['global_cutoff_point']}}))
                fig_g1.update_layout(template="plotly_dark", paper_bgcolor='rgba(0,0,0,0)', height=180, margin=dict(l=20, r=20, t=40, b=20))
                st.plotly_chart(fig_g1, use_container_width=True)
            with g_c2:
                fig_g2 = go.Figure(go.Indicator(mode="gauge+number", value=row['worker_desire'], title={'text': "🙋 Nguyện vọng giải phóng từ nhân sự", 'font': {'size': 12}}, gauge={'axis': {'range': [1, 5]}, 'bar': {'color': '#38BDF8'}, 'threshold': {'line': {'color': "red", 'width': 2}, 'value': st.session_state['global_cutoff_point']}}))
                fig_g2.update_layout(template="plotly_dark", paper_bgcolor='rgba(0,0,0,0)', height=180, margin=dict(l=20, r=20, t=40, b=20))
                st.plotly_chart(fig_g2, use_container_width=True)
            with p_c:
                st.markdown("<p style='text-align:center; font-size:13px; color:#9CA3AF;'>📊 Phân tích cơ cấu lý do thúc đẩy tự động hóa</p>", unsafe_allow_html=True)
                labels = ['Quỹ thời gian', 'Tính lặp lại cao', 'Hạn chế sai số', 'Áp lực công việc', 'Độ khó kỹ thuật', 'Yêu cầu quy mô lớn']
                values = [row[f'Reasons for Automation Desire - {k}'] for k in ['Free Time', 'Repetitive', 'Human Error', 'Stress', 'Difficulty', 'Scale']]
                if sum(values) > 0:
                    fig_pie = go.Figure(data=[go.Pie(labels=labels, values=values, hole=.4, marker=dict(colors=px.colors.qualitative.Safe))])
                    fig_pie.update_layout(template="plotly_dark", paper_bgcolor='rgba(0,0,0,0)', height=200, margin=dict(l=0, r=0, t=10, b=0), legend=dict(font=dict(size=8)))
                    st.plotly_chart(fig_pie, use_container_width=True)
                else:
                    st.info("Đầu việc này chưa ghi nhận phân rã lý do chi tiết.")

            st.markdown("### 🎯 Định hướng cấu hình giải pháp công nghệ chiến lược:")
            if row['Strategic_Division'] == 'Phân khu Đột phá Chuỗi giá trị (Autonomous Edge)':
                st.success("⚡ **KIẾN TRÚC ĐẶC VỤ TỰ TRỊ TOÀN DIỆN (AUTONOMOUS MULTI-AGENT ARCHITECTURE):** Khuyến dùng hệ thống Đa Đặc vụ tự trị độc lập để xử lý hoàn toàn các tác vụ viết mã cấu trúc nền (Boilerplate code), tối ưu quy trình CI/CD hoặc tự động hóa kịch bản kiểm thử (Automated Unit Testing).")
            elif row['Strategic_Division'] == 'Phân khu Kiểm soát Cốt lõi (Human-centric Guardrail)':
                st.error("🔒 **MÔ HÌNH TRỢ LÝ ĐỒNG HÀNH THIẾT LẬA RÀO CHẮN (GUARDRAIL COPILOT):** Năng lực công nghệ của AI rất cao nhưng liên quan trực tiếp tới an toàn hạ tầng và bảo mật hệ thống mạng (DevOps/SysOps). Triển khai mô hình trợ lý đồng hành, tích hợp bộ lọc rào chắn và bắt buộc giữ chuyên gia con người phê duyệt thực thi cuối.")
            elif row['Strategic_Division'] == 'Danh mục Tối ưu & Thử nghiệm (Incubation Pipeline)':
                st.warning("🧪 **DANH MỤC THỬ NGHIỆM PHÒNG R&D (INCUBATION PROCESS):** Nhân sự áp lực cao nhưng trình độ logic toán học của hệ thống chưa đạt độ tin cậy tuyệt đối để phát minh kiến trúc giải thuật mới hoặc chứng minh toán học phức tạp. Duy trì chạy thủ công bằng kỹ sư hệ thống cao cấp và đưa vào danh mục theo dõi R&D.")
            else:
                st.info("🛡️ **VÙNG DUY TRÌ VẬN HÀNH ỔN ĐỊNH (STABLE OPERATION):** Nhóm công việc có giá trị chuyển đổi thấp và biên lợi nhuận thấp. Đóng băng ngân sách đầu tư công nghệ tại vùng này để ưu tiên dòng vốn đầu tư cho các phân khu mang lại tỷ suất ROI đột phá hơn.")

    # --------------------------------------------------------------------------
    # TAB 4: BẢNG HOẠCH ĐỊNH HOẠT ĐỘNG TƯƠNG TÁC
    # --------------------------------------------------------------------------
    with tab_interactive_editor:
        st.subheader("📊 Bảng Quản Lý Hoạch Định Triển Khai Chiến Lược (Real-time ROI)")
        st.markdown("Cập nhật quyết định phê duyệt dự án, phân cấp mức độ ưu tiên hoặc điều chỉnh dự toán chi phí ngân sách trên bảng điều khiển tương tác:")

        if 'cs_editor_df' not in st.session_state:
            st.session_state['cs_editor_df'] = pd.DataFrame({
                "Phê duyệt triển khai": [True, True, False, False],
                "Nội dung tác vụ lõi (Khoa học Máy tính)": [
                    "Write repetitive boilerplate source code and generate automated unit testing scripts across components.",
                    "Monitor distributed infrastructure performance and dynamically scale container orchestration units.",
                    "Conduct architecture evaluation and algorithmic optimization for high-dimensional neural structures.",
                    "Execute static code analysis to scan vulnerabilities and enforce cryptographic compliance parameters."
                ],
                "Phân cấp Ưu tiên": ["Khẩn cấp (High)", "Trung bình (Medium)", "Thấp (Low)", "Trung bình (Medium)"],
                "Quỹ lương Vận hành ($/Năm)": [115000, 125000, 135000, 120000],
                "Kiến trúc Agent Khuyến nghị": [
                    "⚡ Đột phá Chuỗi giá trị (Autonomous Edge)", 
                    "🔒 Kiểm soát Cốt lõi (Human-centric Guardrail)", 
                    "🧪 Tối ưu & Thử nghiệm (Incubation Pipeline)",
                    "⚡ Đột phá Chuỗi giá trị (Autonomous Edge)"
                ]
            })

        edited_data = st.data_editor(
            st.session_state['cs_editor_df'],
            column_config={
                "Phê duyệt triển khai": st.column_config.CheckboxColumn("Phê duyệt?", help="Tích chọn để duyệt cấp ngân sách đầu tư"),
                "Phân cấp Ưu tiên": st.column_config.SelectboxColumn("Mức độ ưu tiên", options=["Khẩn cấp (High)", "Trung bình (Medium)", "Thấp (Low)"], required=True),
                "Quỹ lương Vận hành ($/Năm)": st.column_config.NumberColumn("Ngân sách dự toán ($)", format="$%d"),
                "Nội dung tác vụ lõi (Khoa học Máy tính)": st.column_config.TextColumn("Tác vụ kỹ thuật", width="large", disabled=True)
            },
            disabled=["Nội dung tác vụ lõi (Khoa học Máy tính)", "Kiến trúc Agent Khuyến nghị"],
            hide_index=True, use_container_width=True
        )

        st.markdown("---")
        approved_set = edited_data[edited_data["Phê duyệt triển khai"] == True]
        budget_saved = approved_set["Quỹ lương Vận hành ($/Năm)"].sum()

        col_metric1, col_metric2 = st.columns(2)
        with col_metric1:
            st.metric(label="Số dự án AI Agent được cấp phép đầu tư", value=f"{len(approved_set)} / {len(edited_data)} dự án")
        with col_metric2:
            st.metric(label="Tổng quỹ lương được tối ưu hóa thành công (ROI hằng năm)", value=f"${budget_saved:,.0f}", delta="Hiệu suất tối ưu")

        st.session_state['cs_editor_df'] = edited_data