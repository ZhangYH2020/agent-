# mcp_server_finance.py
from mcp.server.fastmcp import FastMCP
import yfinance as yf

# 初始化一个名为 finance 的 MCP Server
mcp = FastMCP("finance")


@mcp.tool()
def get_stock_market_data(symbol: str) -> dict:
    """
    获取指定美股的实时市场数据、关键统计信息和近期新闻。
    传入标准的股票代码，例如 'AAPL', 'NVDA'。
    """
    try:
        ticker = yf.Ticker(symbol)
        info = ticker.info

        # 为了节省 Token，只返回大模型在分析时最需要的数据
        return {
            "symbol": symbol,
            "company_name": info.get("shortName"),
            "sector": info.get("sector"),
            "current_price": info.get("currentPrice"),
            "previous_close": info.get("previousClose"),
            "day_high": info.get("dayHigh"),
            "day_low": info.get("dayLow"),
            "volume": info.get("volume"),
            "average_volume_10days": info.get("averageVolume10days"),
            "market_cap": info.get("marketCap"),
            "52_week_high": info.get("fiftyTwoWeekHigh"),
            "52_week_low": info.get("fiftyTwoWeekLow"),
            "recommendation_key": info.get("recommendationKey"),  # 华尔街平均评级
            "news": [{"title": n.get("title"), "link": n.get("link"), "publisher": n.get("publisher")} for n in ticker.news[:5]]  # 最新5条新闻
        }
    except Exception as e:
        return {"error": f"获取 {symbol} 数据失败: {str(e)}"}


@mcp.tool()
def get_stock_history(symbol: str, period: str = "1mo") -> dict:
    """
    获取股票的历史价格数据，用于计算 MA 或 RSI 等技术指标。
    period 可选值: '5d', '1mo', '3mo', '6mo', '1y'
    """
    try:
        ticker = yf.Ticker(symbol)
        hist = ticker.history(period=period)
        # 将 DataFrame 转换为字典格式返回
        return {
            "symbol": symbol,
            "period": period,
            "historical_data": hist[['Open', 'High', 'Low', 'Close', 'Volume']].to_dict(orient='index')
        }
    except Exception as e:
        return {"error": f"获取 {symbol} 历史数据失败: {str(e)}"}


if __name__ == "__main__":
    # 以 stdio 模式运行 MCP server，供客户端调用
    mcp.run()