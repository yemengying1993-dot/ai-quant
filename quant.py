import streamlit as st
import akshare as ak
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import time

# --- 1. 页面配置 ---
st.set_page_config(page_title="AI全资产实战实验室V13", layout="wide")

# --- 2. 核心策略引擎 ---
class QuantEngine:
    @staticmethod
    def get_indicators(df):
        df = df.copy()
        col_map = {
            '开盘价': '开盘', '收盘价': '收盘', '最高价': '最高', '最低价': '最低', '成交量': '成交量',
            'open': '开盘', 'close': '收盘', 'high': '最高', 'low': '最低', 'volume': '成交量'
        }
        df = df.rename(columns=col_map)
        df['MA5'] = df['收盘'].rolling(5).mean()
        df['MA20'] = df['收盘'].rolling(20).mean()
        delta = df['收盘'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss.replace(0, np.nan)
        df['RSI'] = 100 - (100 / (1 + rs))
        df['BIAS'] = (df['收盘'] - df['MA20']) / df['MA20'] * 100
        return df

    @staticmethod
    def check_signal(df, strategy_name, is_etf=False):
        if len(df) < 20: return False
        curr, prev = df.iloc[-1], df.iloc[-2]
        bias_limit = -4 if is_etf else -8 
        rsi_limit = 42 if is_etf else 35 

        if strategy_name == "放量金叉":
            return (prev['MA5'] <= prev['MA20']) and (curr['MA5'] > curr['MA20']) and (curr['成交量'] > prev['成交量'])
        elif strategy_name == "RSI抄底":
            return prev['RSI'] <= rsi_limit and curr['RSI'] > prev['RSI']
        elif strategy_name == "乖离率超跌":
            return curr['BIAS'] < bias_limit and curr['BIAS'] > prev['BIAS']
        return False

    @staticmethod
    def backtest(df, strategy_name, is_etf=False, hold_days=5, stop_loss=0.05):
        df = QuantEngine.get_indicators(df).dropna()
        if len(df) < hold_days + 2: return 0, 0, 0
        df = df.reset_index(drop=True)
        signals = []
        cost = 0.0005 if is_etf else 0.003
        for i in range(len(df) - hold_days - 1):
            if QuantEngine.check_signal(df.iloc[:i+1], strategy_name, is_etf):
                signals.append(i)
        if not signals: return 0, 0, 0
        returns = []
        for idx in signals:
            buy_p = df.loc[idx + 1, '开盘']
            sell_p = df.loc[idx + 1 + hold_days, '开盘']
            pnl = (sell_p - buy_p) / buy_p
            for d in range(1, hold_days + 1):
                if (df.loc[idx + 1 + d, '最低'] - buy_p) / buy_p <= -stop_loss:
                    pnl = -stop_loss
                    break
            returns.append(pnl - cost)
        return len([r for r in returns if r > 0]) / len(returns), np.prod([1 + r for r in returns]) - 1, len(signals)

# --- 3. 数据与绘图 ---
@st.cache_data(ttl=3600)
def load_asset_lists():
    try:
        s_raw = ak.stock_zh_a_spot_em()
        s_list = s_raw.sort_values(by="成交额", ascending=False)[['代码', '名称', '成交额']]
        e_raw = ak.fund_etf_spot_em()
        e_list = e_raw.rename(columns={'基金代码': '代码', '基金简称': '名称'})
        e_list = e_list.sort_values(by="成交额", ascending=False)[['代码', '名称', '成交额']]
        return s_list, e_list
    except Exception as e:
        st.error(f"数据列表加载失败: {e}")
        return pd.DataFrame(), pd.DataFrame()

def fetch_history(code, is_etf):
    try:
        if is_etf:
            symbol = ("sh" if str(code).startswith('5') else "sz") + str(code)
            df = ak.stock_zh_index_daily_em(symbol=symbol).tail(120)
            df.columns = ['日期', '开盘', '收盘', '最高', '最低', '成交量', '成交额']
        else:
            df = ak.stock_zh_a_hist(symbol=code, period="daily", adjust="qfq").tail(120)
            df = df.iloc[:, :7]
            df.columns = ['日期', '开盘', '收盘', '最高', '最低', '成交量', '成交额']
        return df
    except:
        return pd.DataFrame()

def plot_res(df, name):
    df = QuantEngine.get_indicators(df).tail(80)
    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.05, 
        row_heights=[0.6, 0.2, 0.2],
        subplot_titles=(f"{name} 走势", "成交量", "RSI指标")
    )
    fig.add_trace(go.Candlestick(x=df['日期'], open=df['开盘'], high=df['最高'], low=df['最低'], close=df['收盘'], name="K线"), row=1, col=1)
    fig.add_trace(go.Scatter(x=df['日期'], y=df['MA5'], name="MA5", line=dict(color='orange', width=1.5)), row=1, col=1)
    fig.add_trace(go.Scatter(x=df['日期'], y=df['MA20'], name="MA20", line=dict(color='cyan', width=1.5)), row=1, col=1)
    colors = ['#ef5350' if row['收盘'] >= row['开盘'] else '#26a69a' for _, row in df.iterrows()]
    fig.add_trace(go.Bar(x=df['日期'], y=df['成交量'], name="成交量", marker_color=colors), row=2, col=1)
    fig.add_trace(go.Scatter(x=df['日期'], y=df['RSI'], name="RSI", line=dict(color='#ffffff')), row=3, col=1)
    fig.update_layout(template="plotly_dark", height=800, xaxis_rangeslider_visible=False, showlegend=False)
    return fig

# --- 4. 界面逻辑 ---
stocks_df, etfs_df = load_asset_lists()
st.title("🏹 AI 全资产量化实验室 V13")

tab1, tab2 = st.tabs(["🔍 自动化扫描", "🧪 深度回测"])

with tab1:
    c1, c2 = st.columns([1, 4])
    with c1:
        mode = st.radio("资产范围", ["个股 (全A股)", "全量ETF"])
        strat = st.selectbox("选股策略", ["放量金叉", "RSI抄底", "乖离率超跌"])
        
        # --- 新增：策略白话解读模块 ---
        strategy_tips = {
            "放量金叉": "💡 **逻辑**：短期均线上穿长期均线且成交量放大，暗示趋势由弱转强，适合抓上升波段。",
            "RSI抄底": "💡 **逻辑**：寻找超跌后的反弹。当RSI从低位拐头向上，代表下跌动能减弱，适合左侧埋伏。",
            "乖离率超跌": "💡 **逻辑**：股价偏离20日均线过远，存在强烈的‘回归均线’需求，适合抄底暴跌后的修复。"
        }
        st.info(strategy_tips[strat])
        # ----------------------------

        limit = st.number_input("扫描成交额前 N 名", min_value=10, max_value=1000, value=100, step=50)
        go_btn = st.button("🚀 开始扫描", use_container_width=True)
        
        if not etfs_df.empty:
            st.caption(f"📊 当前成交榜首ETF: {etfs_df.iloc[0]['名称']}")

    if go_btn:
        with c2:
            hits = []
            targets = stocks_df['代码'].tolist()[:limit] if mode == "个股 (全A股)" else etfs_df['代码'].tolist()[:limit]
            is_etf_mode = mode != "个股 (全A股)"
            pbar = st.progress(0); status_msg = st.empty()
            
            for i, code in enumerate(targets):
                status_msg.text(f"🔍 正在扫描: {code}...")
                raw = fetch_history(code, is_etf_mode)
                if not raw.empty:
                    if QuantEngine.check_signal(QuantEngine.get_indicators(raw), strat, is_etf_mode):
                        df_src = etfs_df if is_etf_mode else stocks_df
                        name = df_src[df_src['代码'] == code]['名称'].values[0]
                        amount = df_src[df_src['代码'] == code]['成交额'].values[0]
                        hits.append({"代码": code, "名称": name, "价格": raw['收盘'].iloc[-1], "成交额(万)": round(amount/10000, 2)})
                time.sleep(0.05)
                pbar.progress((i + 1) / len(targets))
            
            status_msg.empty()
            st.session_state.scan_res = pd.DataFrame(hits)
            st.session_state.is_etf_mode = is_etf_mode

    if 'scan_res' in st.session_state and not st.session_state.scan_res.empty:
        with c2:
            st.success(f"✅ 扫描完成！在成交前 {limit} 名中发现 {len(st.session_state.scan_res)} 个机会")
            st.dataframe(st.session_state.scan_res, use_container_width=True)
            sel_name = st.selectbox("🎯 选择标的查看技术面详情", st.session_state.scan_res['名称'].tolist())
            sel_code = st.session_state.scan_res[st.session_state.scan_res['名称'] == sel_name]['代码'].values[0]
            st.plotly_chart(plot_res(fetch_history(sel_code, st.session_state.is_etf_mode), sel_name), use_container_width=True)

with tab2:
    st.header("🧪 策略历史回测报告")
    bc1, bc2 = st.columns([1, 3])
    with bc1:
        target_code = st.text_input("输入回测代码 (如 510300)", value="510300")
        days = st.slider("历史数据长度 (天)", 100, 1000, 500)
        run_bt = st.button("📈 运行多策略回测")
        st.write("---")
        st.caption("回测说明：模拟过去 N 天内，如果每次信号触发都持有 5 天并设置 5% 止损的最终收益率。")

    if run_bt and target_code:
        with bc2:
            is_etf_bt = target_code.startswith(('5', '1'))
            df_history = fetch_history(target_code, is_etf_bt).tail(days)
            if not df_history.empty:
                bt_data = []
                for s_name in ["放量金叉", "RSI抄底", "乖离率超跌"]:
                    wr, tr, cnt = QuantEngine.backtest(df_history, s_name, is_etf=is_etf_bt)
                    bt_data.append({"策略名称": s_name, "信号次数": cnt, "含损胜率(%)": f"{wr*100:.1f}%", "累计收益(%)": f"{tr*100:.1f}%"})
                st.subheader(f"📊 {target_code} 回测明细")
                st.table(pd.DataFrame(bt_data))
                st.plotly_chart(plot_res(df_history, target_code), use_container_width=True)
            else:
                st.error("❌ 获取数据失败，请确认代码是否正确上市。")