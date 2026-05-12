# stock_research_system.py
import os
import re
import uuid
import logging
import asyncio
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from enum import Enum
from datetime import datetime

from dotenv import load_dotenv
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.prebuilt import create_react_agent

from langchain_community.chat_models import ChatZhipuAI


from logging_config import (
    setup_logging,
    session_id_ctx,
    agent_id_ctx,
)
from prompts import (
    get_stock_finder_prompt,
    get_market_data_prompt,
    get_news_analyst_prompt,
    get_recommendation_prompt,
)

load_dotenv()

setup_logging()

logger = logging.getLogger(__name__)


class StockAction(Enum):
    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"


class NewsSentiment(Enum):
    POSITIVE = "POSITIVE"
    NEGATIVE = "NEGATIVE"
    NEUTRAL = "NEUTRAL"


@dataclass
class StockRecommendation:
    symbol: str
    company_name: str
    current_price: float
    action: StockAction
    target_price: float
    confidence: str
    reasoning: str
    technical_indicators: Dict[str, Any]
    news_sentiment: NewsSentiment
    volume_analysis: str


@dataclass
class MarketData:
    symbol: str
    current_price: float
    previous_close: float
    volume: int
    price_change_pct: float
    rsi: Optional[float]
    moving_avg_50: Optional[float]
    moving_avg_200: Optional[float]
    trend_7d: str
    trend_30d: str


class StockResearchSystem:
    def __init__(self, openai_api_key: str):
        self.openai_api_key = openai_api_key
        self.client = None
        self.workflow = None

    async def initialize(self):
        """Initialize the MCP client"""
        logger.info("Initializing StockResearchSystem")

        logger.info("Creating MCP client")

        research_dir = os.path.abspath("./research_reports")
        if not os.path.exists(research_dir):
            os.makedirs(research_dir)

        self.client = MultiServerMCPClient(
            {
                # 1. Fetch 服务器 (Python 生态)
                "fetch": {
                    "command": "python",  # 这里不再是 npx，而是直接调 python
                    "args": ["-m", "mcp_server_fetch"],  # 运行对应的 Python 模块
                    "transport": "stdio",
                },
                # 2. Filesystem 服务器 (Node.js 生态)
                "files": {
                    "command": "npx",
                    "args": ["-y", "@modelcontextprotocol/server-filesystem", research_dir],
                    "transport": "stdio",
                }
            }
        )

        logger.info("Fetching MCP tools")
        tools = await self.client.get_tools()
        fetch_tools = [t for t in tools if "fetch" in getattr(t, "name", str(t))]
        file_tools = [t for t in tools if "file" in getattr(t, "name", str(t)) or "dir" in getattr(t, "name", str(t))]
        logger.info("Tools loaded", extra={"tool_count": len(tools)})

        logger.info("Initializing LLM model")
        model = ChatZhipuAI(
            model=os.getenv("MODEL_NAME", "glm-4"),
            api_key=os.getenv("ZHIPUAI_API_KEY"),
            temperature=float(os.getenv("MODEL_TEMPERATURE", 0.3)),
        )

        logger.info("Loading prompts")
        stock_finder_prompt = get_stock_finder_prompt()
        market_data_prompt = get_market_data_prompt()
        news_analyst_prompt = get_news_analyst_prompt()
        recommendation_prompt = get_recommendation_prompt()

        # Create specialized agents
        logger.info("Creating stock_finder_agent")
        stock_finder_agent = self._create_stock_finder_agent(
            model, fetch_tools, stock_finder_prompt
        )

        logger.info("Creating market_data_agent")
        market_data_agent = self._create_market_data_agent(
            model, fetch_tools, market_data_prompt
        )

        logger.info("Creating news_analyst_agent")
        news_analyst_agent = self._create_news_analyst_agent(
            model, fetch_tools, news_analyst_prompt
        )

        logger.info("Creating recommendation_agent")
        recommendation_agent = self._create_recommendation_agent(
            model, file_tools, recommendation_prompt
        )

        logger.info("Creating sequential workflow")
        workflow = StateGraph(MessagesState)

        async def run_finder(state: MessagesState):
            agent_id_ctx.set("stock_finder_agent")
            result = await stock_finder_agent.ainvoke(state)
            return {"messages": result["messages"]}

        async def run_market(state: MessagesState):
            agent_id_ctx.set("market_data_agent")
            result = await market_data_agent.ainvoke(state)
            return {"messages": result["messages"]}

        async def run_news(state: MessagesState):
            agent_id_ctx.set("news_analyst_agent")
            result = await news_analyst_agent.ainvoke(state)
            return {"messages": result["messages"]}

        async def run_recommendation(state: MessagesState):
            agent_id_ctx.set("recommendation_agent")
            result = await recommendation_agent.ainvoke(state)
            return {"messages": result["messages"]}

        workflow.add_node("stock_finder", run_finder)
        workflow.add_node("market_data", run_market)
        workflow.add_node("news_analyst", run_news)
        workflow.add_node("recommendation", run_recommendation)

        # Define sequential edges
        workflow.add_edge(START, "stock_finder")
        workflow.add_edge("stock_finder", "market_data")
        workflow.add_edge("market_data", "news_analyst")
        workflow.add_edge("news_analyst", "recommendation")
        workflow.add_edge("recommendation", END)

        self.workflow = workflow.compile()

        logger.info("StockResearchSystem initialized ✅")

    def _get_tool_name(self, tool: Any) -> str:
        """Safely extract a tool's name for logging and prompts."""
        return getattr(tool, "name", str(tool))

    def _augment_prompt_with_tools(self, base_prompt: str, tools: Any) -> str:
        """
        Append available tool names with STRICT instructions to prevent hallucination.
        """
        if not tools:
            return (
                    base_prompt + "\n\n" + "=" * 80 + "\n"
                                                      "重要：无任何外部工具可用\n" + "=" * 80 + "\n"
                                                                                               "你必须**仅使用自身知识**回答问题！\n"
                                                                                               "禁止尝试调用任何工具或函数！\n"
                                                                                               "禁止使用任何工具调用语法！\n"
                                                                                               "仅根据你的训练数据直接给出答案！\n" + "=" * 80
            )

        tool_names = sorted({self._get_tool_name(t) for t in tools})
        tool_list_text = "\n".join(
            f"  {i + 1}. {name}" for i, name in enumerate(tool_names)
        )

        return (
                base_prompt + "\n\n" + "=" * 80 + "\n"
                                                  "🔧 可用工具列表（严格限制）\n" + "=" * 80 + "\n"
                                                                                            f"{tool_list_text}\n\n"
                                                                                            "⚠️  工具使用铁律：\n"
                                                                                            "1. 只能使用上方列出的**精确工具名称**\n"
                                                                                            "2. 禁止编造、猜测、修改工具名称\n"
                                                                                            "3. 禁止调用列表外的任何工具\n"
                                                                                            "4. 若需要列表外的能力，直接回答，禁止调用工具\n"
                                                                                            "5. 绝对禁止使用未列出的工具调用语法\n"
                                                                                            "6. 如有疑问，直接回答，不要尝试调用工具\n\n"
                                                                                            "若调用不存在的工具，你的响应将会失败！\n"
                + "="
                * 80
        )

    def _create_stock_finder_agent(self, model, tools, prompt):
        agent_id_ctx.set("stock_finder_agent")
        return create_react_agent(
            model,
            tools,
            prompt=self._augment_prompt_with_tools(prompt, tools),
            name="stock_finder_agent",
        )

    def _create_market_data_agent(self, model, tools, prompt):
        agent_id_ctx.set("market_data_agent")
        return create_react_agent(
            model,
            tools,
            prompt=self._augment_prompt_with_tools(prompt, tools),
            name="market_data_agent",
        )

    def _create_news_analyst_agent(self, model, tools, prompt):
        agent_id_ctx.set("news_analyst_agent")
        return create_react_agent(
            model,
            tools,
            prompt=self._augment_prompt_with_tools(prompt, tools),
            name="news_analyst_agent",
        )

    def _create_recommendation_agent(self, model, tools, prompt):
        agent_id_ctx.set("recommendation_agent")
        return create_react_agent(
            model,
            tools,
            prompt=self._augment_prompt_with_tools(prompt, tools),
            name="recommendation_agent",
        )

    async def analyze_stocks(self, user_query: str = None) -> Dict[str, Any]:
        """Main method to run the complete stock analysis workflow"""
        # Session-level context
        session_id = str(uuid.uuid4())
        session_id_ctx.set(session_id)
        agent_id_ctx.set("workflow")

        logger.info("Starting stock analysis session")

        if self.workflow is None:
            await self.initialize()

        if not user_query:
            user_query = """
                        请使用 fetch 工具读取雅虎财经的文章：https://finance.yahoo.com/news,
                        提取其中提到的美股代码和市场情绪，然后生成一份短线交易建议,
                        并使用 files 工具将最终的研报保存为 ./research_reports/today_report.md
                        """

        try:
            logger.info("Starting workflow execution")
            # Store all messages for processing
            all_messages = []

            async for chunk in self.workflow.astream(
                    {"messages": [{"role": "user", "content": user_query}]}
            ):
                all_messages.append(chunk)

            logger.info(
                "Workflow execution completed ✅",
                extra={"total_chunks": len(all_messages)},
            )
        except Exception:
            logger.exception("Stock analysis failed")
            raise

        # Extract final results
        final_chunk = all_messages[-1] if all_messages else {}
        final_messages = final_chunk.get("recommendation", {}).get("messages", [])

        logger.info(
            "Stock analysis completed successfully ✅",
            extra={"message_count": len(final_messages)},
        )

        return {
            "status": "completed",
            "timestamp": datetime.now().isoformat(),
            "messages": final_messages,
            "raw_output": all_messages,
        }

    def format_results_for_display(self, results: Dict[str, Any]) -> str:
        """Format the analysis results for better display"""
        if not results.get("messages"):
            return "No analysis results available."

        # Extract the final message content
        final_messages = results["messages"]
        if not final_messages:
            return "Analysis completed but no recommendations generated."

        # Get the last assistant message which should contain recommendations
        for message in reversed(final_messages):
            if hasattr(message, "content") and message.content:
                return str(message.content)
            elif isinstance(message, dict) and message.get("content"):
                return str(message["content"])

        return "Analysis completed. Please check the detailed output."


# Utility functions for the Streamlit app
def pretty_print_message(message, indent=False):
    """Pretty print a single message"""
    if hasattr(message, "pretty_repr"):
        pretty_message = message.pretty_repr(html=True)
    else:
        pretty_message = str(message)

    if indent:
        indented = "\n".join("\t" + line for line in pretty_message.split("\n"))
        return indented
    return pretty_message


def extract_recommendations(final_messages) -> List[Dict[str, Any]]:
    """从大模型的中文格式输出中提取结构化推荐"""
    recommendations = []

    for message in final_messages:
        content = ""
        if hasattr(message, "content"):
            content = str(message.content)
        elif isinstance(message, dict) and message.get("content"):
            content = str(message["content"])

        # 检查是否包含我们 Prompt 里的关键词
        if "操作建议：" in content and "目标价：" in content:
            # 按照股票分割区块（匹配 "XXX - 公司名" 的格式）
            # 假设股票代码都是全大写字母
            blocks = re.split(r'\n(?=[A-Z]{1,5}\s*-)', content)

            for block in blocks:
                if "操作建议：" not in block:
                    continue

                rec = {}

                # 提取股票代码 (匹配 "AAPL - Apple" 里的 AAPL)
                symbol_match = re.search(r'^([A-Z]{1,5})\s*-', block.strip())
                if symbol_match:
                    rec["symbol"] = symbol_match.group(1)

                # 提取操作建议
                action_match = re.search(r'操作建议：.*?(买入|卖出|持有|BUY|SELL|HOLD)', block)
                if action_match:
                    action_raw = action_match.group(1).upper()
                    # 统一转换为英文动作，方便后续处理
                    if "买入" in action_raw:
                        rec["action"] = "BUY"
                    elif "卖出" in action_raw:
                        rec["action"] = "SELL"
                    elif "持有" in action_raw:
                        rec["action"] = "HOLD"
                    else:
                        rec["action"] = action_raw

                # 提取目标价
                target_match = re.search(r'目标价：\s*\$?([0-9,]+\.?[0-9]*)', block)
                if target_match:
                    try:
                        rec["target_price"] = float(target_match.group(1).replace(',', ''))
                    except:
                        rec["target_price"] = target_match.group(1)

                # 提取当前价格
                current_match = re.search(r'当前价格：\s*\$?([0-9,]+\.?[0-9]*)', block)
                if current_match:
                    try:
                        rec["current_price"] = float(current_match.group(1).replace(',', ''))
                    except:
                        rec["current_price"] = current_match.group(1)

                if "symbol" in rec and "action" in rec:
                    recommendations.append(rec)

    return recommendations


if __name__ == "__main__":
    GROQ_TOKEN = os.getenv("ZHIPUAI_API_KEY")

    system = StockResearchSystem(GROQ_TOKEN)
    results = asyncio.run(system.analyze_stocks())

    print("*" * 80)
    print("*" * 80)
    print("*" * 80)

    recommendations = extract_recommendations(results["messages"])
    print(recommendations)

    print(results)
