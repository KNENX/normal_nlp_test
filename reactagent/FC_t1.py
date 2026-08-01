"""
Function Calling (函数调用) 演示代码 —— 面向初学者

核心思想:
    让大模型在"协议层"直接输出结构化的工具调用请求 (tool_calls),
    而不是输出需要我们用正则去抠的自然语言文本。

运行流程 (循环最多 max_turns 轮):
    1. 把对话历史 messages + 工具描述 tools 一起发给模型
    2. 模型返回:
       - 要么携带 tool_calls  -> 说明它要用工具,我们去执行并把结果回填,进入下一轮
       - 要么只有 content     -> 这是最终答案,结束
"""
import os
import json
from openai import OpenAI
from dotenv import load_dotenv

# 1. 加载 .env 中的 API_KEY / BASE_URL, 初始化客户端
load_dotenv()
client = OpenAI(
    api_key=os.environ.get("API_KEY"),
    base_url=os.environ.get("BASE_URL")
)


# 2. 定义 Agent 可以使用的本地工具 (普通的 Python 函数)
def calculate(expression: str) -> str:
    """计算数学表达式的值。

    注意: 这里用 eval 仅为演示。生产环境不要用 eval 处理来自模型的字符串,
    应换成安全的数学解析库 (如 numexpr / simpleeval), 防止代码注入。
    """
    try:
        return str(eval(expression.strip()))
    except Exception as e:
        return f"error: {e}"


def what_weather(city_name: str) -> str:
    """模拟获取城市天气信息 (实际项目里可换成真实天气 API)。"""
    weather_dict = {
        "南京": "晴,25°C",
        "北京": "多云,20°C",
        "上海": "小雨,22°C"
    }
    city = city_name.strip()
    if city in weather_dict:
        return f"{city}的天气是: {weather_dict[city]}"
    return f"未找到 {city} 的天气信息。"


# 工具名 -> 函数 的映射, 后面根据模型给出的工具名在这里查到对应函数来执行
available_tools = {
    "calculate": calculate,
    "what_weather": what_weather,
}


# 3. 把工具描述成 JSON Schema —— 这是 FC 的关键
#    模型只看这份 schema 来决定"有哪些工具可用、每个工具怎么调"
tools_schema = [
    {
        "type": "function",
        "function": {
            "name": "what_weather",
            "description": "获取指定城市的天气信息",
            "parameters": {
                "type": "object",
                "properties": {
                    "city_name": {
                        "type": "string",
                        "description": "城市名称, 例如: 南京、北京、上海"
                    }
                },
                "required": ["city_name"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "计算数学表达式的值",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "需要计算的数学表达式, 例如: 123*456, 9*9"
                    }
                },
                "required": ["expression"]
            }
        }
    }
]

SYSTEM_PROMPT = (
    "你是一个具备逻辑推理能力的智能助理。"
    "如果遇到需要外部信息或计算的情况, 请调用提供的工具。"
    "你可以多次调用工具, 直到得出最终结论。"
)


def run_fc_agent(user_query: str):
    """Function Calling Agent 主循环"""
    print(f"用户提问: {user_query}\n")
    print("------------------------------------------")

    # 对话历史: 初始放 system 提示词 + 用户问题
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_query}
    ]

    max_turns = 5  # 最大思考轮数, 防止死循环

    for turn in range(max_turns):
        print(f"开始第 {turn + 1} 轮推理")

        # (1) 把历史 + 工具描述发给模型, tool_choice="auto" 让模型自行决定是否调工具
        response = client.chat.completions.create(
            model="qwen3.7-flash",
            messages=messages,
            tools=tools_schema,
            tool_choice="auto",
            temperature=0
        )

        assistant_message = response.choices[0].message

        # 把模型这一轮的回复加入历史 (它可能含 content 和/或 tool_calls)
        messages.append(assistant_message)

        # (2) 判断模型是否要调用工具
        if assistant_message.tool_calls:
            # 模型可能一次请求调用多个工具, 逐个处理并回填结果
            for tool_call in assistant_message.tool_calls:
                tool_name = tool_call.function.name

                # 参数是 JSON 字符串, 解析成字典; 解析失败则回填错误让模型重试
                try:
                    tool_args = json.loads(tool_call.function.arguments)
                except json.JSONDecodeError:
                    tool_args = {}
                    print(f"模型请求调用工具: [{tool_name}], 但参数 JSON 解析失败")
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "name": tool_name,
                        "content": "错误: 参数 JSON 格式不正确, 请重新调用。"
                    })
                    continue

                print(f"模型请求调用工具: [{tool_name}], 参数: {tool_args}")

                # 执行本地真实函数, 拿到观察结果
                if tool_name in available_tools:
                    observation = available_tools[tool_name](**tool_args)
                else:
                    observation = f"系统不存在名为 {tool_name} 的工具。"

                print(f"真实观察结果 (Observation): {observation}\n")

                # (3) 关键步骤: 用 role="tool" 消息把结果回填, 携带 tool_call_id 关联请求
                #     模型下一轮会读到这个结果, 据此继续推理或给出最终答案
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "name": tool_name,
                    "content": observation
                })
            print("------------------------------------------")

        else:
            # 模型没有调用工具 -> 这就是最终答案
            # 注意: content 可能为 None (如空回复), 做个兜底避免 .strip() 报错
            final = (assistant_message.content or "").strip()
            print(f"模型最终输出:\n{final}")
            print("\n任务结束!")
            break

    else:
        # for...else: 循环正常跑完 (没 break) 说明达到最大轮数仍未结束
        print("\n达到最大思考轮数。")


if __name__ == "__main__":
    test_query = "我想知道上海的天气怎样, 并且计算 9*9。"
    run_fc_agent(test_query)
