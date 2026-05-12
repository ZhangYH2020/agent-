# streamlit_app.py
import streamlit as st
import asyncio
import json
import logging
from datetime import datetime
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
import re
from typing import Dict, List, Any

# 导入你的股票分析核心系统
from main import StockResearchSystem, extract_recommendations

# 页面配置
st.set_page_config(
    page_title="美股研究分析系统",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# 自定义CSS样式
st.markdown(
    """
<style>
    /* 侧边栏宽度 */
    .css-1d391kg, .css-1lcbmhc, .css-1544g2n {
        width: 400px !important;
        min-width: 400px !important;
    }

    section[data-testid="stSidebar"] {
        width: 400px !important;
        min-width: 400px !important;
    }

    section[data-testid="stSidebar"] > div {
        width: 400px !important;
        min-width: 400px !important;
    }

    /* 主内容边距 */
    .main .block-container {
        margin-left: 420px !important;
        max-width: calc(100% - 440px) !important;
    }

    .main-header {
        text-align: center;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 10px;
        margin-bottom: 2rem;
        color: white;
    }

    .metric-card {
        background: white;
        padding: 1rem;
        border-radius: 8px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        border-left: 4px solid #667eea;
        margin: 0.5rem 0;
    }

    .recommendation-card {
        padding: 1.5rem;
        border-radius: 12px;
        margin: 1rem 0;
        border: 1px solid #e0e0e0;
        background: white;
    }

    .buy-card { border-left: 5px solid #4CAF50; }
    .sell-card { border-left: 5px solid #f44336; }
    .hold-card { border-left: 5px solid #FF9800; }

    .status-running { color: #2196F3; }
    .status-completed { color: #4CAF50; }
    .status-error { color: #f44336; }

    .sidebar-header {
        background: linear-gradient(45deg, #667eea, #764ba2);
        padding: 1rem;
        border-radius: 8px;
        margin-bottom: 1rem;
        text-align: center;
        color: white;
    }
</style>
""",
    unsafe_allow_html=True,
)


def init_session_state():
    """初始化会话状态"""
    if "analysis_results" not in st.session_state:
        st.session_state.analysis_results = None
    if "analysis_running" not in st.session_state:
        st.session_state.analysis_running = False
    if "system" not in st.session_state:
        st.session_state.system = None


def validate_api_keys(openai_key: str) -> tuple:
    """校验API密钥格式"""
    errors = []

    if not openai_key or len(openai_key.strip()) < 10:
        errors.append("GROQ API密钥格式错误（过短）")

    return len(errors) == 0, errors


def create_sidebar():
    """创建侧边栏：API输入、参数配置、操作按钮"""
    st.sidebar.markdown(
        """
    <div class="sidebar-header">
        <h2>🔧 系统配置</h2>
        <p>请输入你的API凭证</p>
    </div>
    """,
        unsafe_allow_html=True,
    )

    openai_api = st.sidebar.text_input(
        "🤖 GROQ API密钥",
        type="password",
        help="从Groq平台获取API密钥",
        placeholder="gsk_...",
    )

    st.sidebar.markdown("---")

    # 分析参数
    st.sidebar.markdown("### 📊 分析参数")

    analysis_type = st.sidebar.selectbox(
        "分析类型",
        [
            "短线交易 (1-7天)",
            "中线投资 (1-4周)",
            "大盘整体分析",
        ],
        help="选择你需要的分析模式",
    )

    custom_query = st.sidebar.text_area(
        "自定义查询（可选）",
        placeholder="输入特定需求或股票代码...",
        help="留空则执行通用美股分析",
    )

    st.sidebar.markdown("---")

    # 操作按钮
    col1, col2 = st.sidebar.columns(2)

    with col1:
        analyze_button = st.button(
            "🚀 开始分析",
            type="primary",
            use_container_width=True,
            disabled=st.session_state.analysis_running,
        )

    with col2:
        clear_button = st.button(
            "🗑️ 清空结果",
            use_container_width=True,
            disabled=st.session_state.analysis_running,
        )

    if clear_button:
        st.session_state.analysis_results = None
        st.rerun()

    # 状态提示
    if st.session_state.analysis_running:
        st.sidebar.markdown(
            """
        <div class="metric-card">
            <div class="status-running">🔄 分析进行中...</div>
        </div>
        """,
            unsafe_allow_html=True,
        )

    # 关于信息
    st.sidebar.markdown("---")
    st.sidebar.markdown("### ℹ️ 关于系统")
    st.sidebar.info(
        """
    本系统使用AI智能体自动完成：

    • 🔍 筛选优质美股
    • 📊 实时行情&技术指标分析
    • 📰 最新新闻&情绪分析
    • 🎯 生成买卖/持有建议

    **技术支持**: LangChain + GROQ
    """
    )

    return analyze_button, openai_api, analysis_type, custom_query


def display_header():
    """展示页面头部标题"""
    st.markdown(
        """
    <div class="main-header">
        <h1>📈 美股AI研究分析系统</h1>
        <p>多智能体自动化美股分析工具</p>
        <p><em>实时数据 • 技术分析 • 新闻情绪 • 交易建议</em></p>
    </div>
    """,
        unsafe_allow_html=True,
    )


def parse_recommendations_from_text(text: str) -> List[Dict[str, Any]]:
    """
    从 AI 输出的 JSON 文本中解析股票推荐结果（JSON 版）
    支持解析单个 JSON 对象或包含在 Markdown 代码块中的 JSON
    """
    recommendations = []

    try:
        # 1. 提取 JSON 字符串
        json_str = ""
        code_block_match = re.search(r"```json\s*(.*?)\s*```", text, re.DOTALL)
        if code_block_match:
            json_str = code_block_match.group(1).strip()
        else:
            # 【关键修改】：兜底方案改为匹配最外层的 [ ] 或 { }
            # 这个正则会寻找第一个 [ 或 { 到 最后一个 ] 或 } 之间的内容
            json_match = re.search(r"([\[\{].*[\]\}])", text, re.DOTALL)
            if json_match:
                json_str = json_match.group(1).strip()
            else:
                json_str = text.strip()

        # 2. 解析 JSON
        data = json.loads(json_str)

        # 3. 统一格式处理
        # 考虑到 Agent 可能会返回单个对象，也可能返回对象列表
        raw_list = data if isinstance(data, list) else [data]

        for item in raw_list:
            # 字段映射与容错处理（保持与你原程序逻辑兼容）
            rec = {
                "symbol": item.get("symbol", "N/A"),
                "company": item.get("company_name", "N/A"),
                "action": item.get("recommendation", "HOLD"),
                "target_price": item.get("target_price", 0.0),
                "current_price": item.get("entry_strategy", {}).get("current_price", 0.0),
                "confidence": item.get("confidence_level", "中"),
                # 保留完整的解析数据，方便后续节点使用
                "full_analysis": item
            }
            recommendations.append(rec)

    except json.JSONDecodeError as e:
        logging.error(f"JSON 解析失败: {e}. 原始文本内容: {text[:200]}...")
    except Exception as e:
        logging.error(f"解析过程中出现未知错误: {e}")

    return recommendations


def display_recommendations(text_output: str):
    """可视化展示股票推荐卡片"""
    recommendations = parse_recommendations_from_text(text_output)

    if not recommendations:
        st.warning("未找到结构化的股票推荐结果")
        return

    st.markdown("## 🎯 交易建议")

    for i, rec in enumerate(recommendations):
        action = rec["action"].upper()

        # 根据建议样式设置卡片
        if action == "BUY" or action == "买入":
            card_class = "buy-card"
            action_color = "🟢"
            action_text = "买入"
        elif action == "SELL" or action == "卖出":
            card_class = "sell-card"
            action_color = "🔴"
            action_text = "卖出"
        else:
            card_class = "hold-card"
            action_color = "🟡"
            action_text = "持有"

        st.markdown(
            f"""
        <div class="recommendation-card {card_class}">
            <h3>{action_color} {rec["symbol"]} - {rec["company"]}</h3>
        </div>
        """,
            unsafe_allow_html=True,
        )

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("操作", f"{action_color} {action_text}")

        with col2:
            st.metric("当前价格", f"${rec['current_price']}")

        with col3:
            st.metric("目标价格", f"${rec['target_price']}")

        with col4:
            st.metric("置信度", rec["confidence"])


def display_analysis_results(results: Dict[str, Any]):
    """展示完整分析结果"""
    if not results:
        st.info("暂无分析结果")
        return

    # 格式化输出
    formatted_output = st.session_state.system.format_results_for_display(results)

    # 时间展示
    col1, col2 = st.columns([3, 1])
    with col1:
        st.markdown("## 📊 完整分析报告")
    with col2:
        timestamp = results.get("timestamp", datetime.now().isoformat())
        st.markdown(f"**生成时间**: {timestamp[:19].replace('T', ' ')}")

    # 展示推荐结果
    display_recommendations(formatted_output)

    st.markdown("---")

    # 展开查看完整报告
    with st.expander("📋 查看完整分析原文", expanded=False):
        st.markdown("### 原始分析输出")
        st.text(formatted_output)

        # 调试用原始数据
        if st.checkbox("显示原始数据（调试）"):
            st.json(results)


async def run_analysis(
        openai_api: str, analysis_type: str, custom_query: str
):
    """异步运行股票分析"""
    try:
        # 初始化核心系统
        system = StockResearchSystem(openai_api)
        st.session_state.system = system

        # 生成分析查询语句
        if custom_query.strip():
            query = custom_query
        else:
            query_map = {
                "短线交易 (1-7天)": "针对当前市场，提供适合短线交易(1-7天)的优质美股（纳斯达克/纽交所）全面分析与交易建议",
                "中线投资 (1-4周)": "分析适合中线投资(1-4周)的美股，结合财报、板块趋势和技术形态",
                "大盘整体分析": "对当前美股市场进行全面分析，筛选各板块优质标的",
            }
            query = query_map.get(
                analysis_type, query_map["短线交易 (1-7天)"]
            )

        # 执行分析
        results = await system.analyze_stocks(query)
        return results

    except Exception as e:
        return {"error": str(e), "status": "error"}


def enhanced_main():
    """主函数（增强版：图表+导出）"""
    init_session_state()
    display_header()

    # 创建侧边栏
    analyze_button, openai_api, analysis_type, custom_query = (
        create_sidebar()
    )

    # 导出功能
    if st.session_state.analysis_results:
        st.sidebar.markdown("---")
        st.sidebar.markdown("### 📤 导出结果")

        if st.sidebar.button("📊 导出CSV", use_container_width=True):
            try:
                formatted_output = st.session_state.system.format_results_for_display(st.session_state.analysis_results)
                recommendations = parse_recommendations_from_text(formatted_output)
                if recommendations:
                    df = pd.DataFrame(recommendations)
                    csv = df.to_csv(index=False, encoding="utf-8-sig")
                    st.sidebar.download_button(
                        label="💾 保存文件",
                        data=csv,
                        file_name=f"美股分析_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )
            except Exception as e:
                st.sidebar.error(f"导出失败：{str(e)}")

    # 点击开始分析
    if analyze_button:
        is_valid, errors = validate_api_keys(openai_api)

        if not is_valid:
            st.error("❌ 请修复以下问题：")
            for error in errors:
                st.error(f"• {error}")
            return

        st.session_state.analysis_running = True

        with st.status("🔄 AI智能体分析中...", expanded=True) as status:
            st.write("🔍 初始化AI智能体...")
            st.write("📊 筛选优质美股...")

            try:
                # 运行分析
                results = asyncio.run(
                    run_analysis(
                        openai_api, analysis_type, custom_query
                    )
                )

                if results.get("status") == "error":
                    st.error(f"❌ 分析失败：{results.get('error')}")
                    status.update(label="❌ 分析失败", state="error")
                else:
                    st.session_state.analysis_results = results
                    st.write("✅ 市场数据分析完成")
                    st.write("📰 新闻情绪分析完成")
                    st.write("🎯 生成交易建议完成")
                    status.update(label="✅ 分析完成！", state="complete")

            except Exception as e:
                st.error(f"❌ 未知错误：{str(e)}")
                status.update(label="❌ 分析失败", state="error")

            finally:
                st.session_state.analysis_running = False

        # 自动刷新展示结果
        if st.session_state.analysis_results and not st.session_state.analysis_running:
            st.rerun()

    # 展示结果
    if st.session_state.analysis_results:
        display_analysis_results(st.session_state.analysis_results)

        # 价格对比图表
        formatted_output = st.session_state.system.format_results_for_display(
            st.session_state.analysis_results
        )
        recommendations = parse_recommendations_from_text(formatted_output)

        if recommendations:
            st.markdown("---")
            st.markdown("## 📊 价格对比图表")
            symbols = [rec["symbol"] for rec in recommendations]
            current_prices = []
            target_prices = []

            for rec in recommendations:
                try:
                    current = float(str(rec["current_price"]).replace(",", ""))
                    target = float(str(rec["target_price"]).replace(",", ""))
                    current_prices.append(current)
                    target_prices.append(target)
                except:
                    current_prices.append(0)
                    target_prices.append(0)

            fig = go.Figure()
            fig.add_trace(go.Bar(name="当前价", x=symbols, y=current_prices, marker_color="lightblue"))
            fig.add_trace(go.Bar(name="目标价", x=symbols, y=target_prices, marker_color="darkblue"))
            fig.update_layout(title="当前价 vs 目标价", yaxis_title="美元($)", barmode="group", height=400)
            st.plotly_chart(fig, use_container_width=True)

    else:
        # 欢迎页
        st.markdown("## 👋 欢迎使用美股AI分析系统")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("""
            ### 🚀 使用步骤
            1. 侧边栏输入API密钥
            2. 选择分析类型
            3. 点击「开始分析」等待AI完成
            """)
        with col2:
            st.markdown("""
            ### 🤖 AI工作流程
            🔍 选股智能体 → 筛选优质美股
            📊 数据智能体 → 实时行情分析
            📰 新闻智能体 → 情绪分析
            🎯 建议智能体 → 生成买卖策略
            """)

        # 风险提示
        st.markdown("---")
        st.warning("""
        ⚠️ 重要声明：
        本工具仅用于学习研究，不构成投资建议。
        投资有风险，入市需谨慎！
        """)


if __name__ == "__main__":
    enhanced_main()