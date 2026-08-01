import os
import re
from openai import OpenAI
from dotenv import load_dotenv, find_dotenv  
load_dotenv(find_dotenv())

client = OpenAI(
    api_key=os.environ.get("API_KEY"),
    base_url=os.environ.get("BASE_URL")
)

def calculate(expression):
    """计算数学表达式的值"""
    try:
        clean_expression = expression.strip()
        return str(eval(clean_expression))
    except Exception as e:
        return f"error: {e}"


def what_weather(city_name: str) -> str:
    """模拟获取城市天气信息"""
    weather_dict = {
        "南京": "晴，25°C",
        "北京": "多云，20°C",
        "上海": "小雨，22°C"
    }
    clean_city_name = city_name.strip()
    if clean_city_name in weather_dict:
        return f'{clean_city_name}的天气是：{weather_dict[clean_city_name]}'
    else:
        return f'未找到 {clean_city_name} 的天气信息。'

available_tools = {
    "calculate": calculate,
    "what_weather": what_weather
}

SYSTEM_PROMPT = """
你是一个具备逻辑推理和工具调用能力的智能助理。
请严格按照以下格式解决用户的问题。你可以进行多次循环，直到找到答案。

Thought: 分析你当前已知的信息，以及下一步需要做的事情。
Action: 调用工具。格式必须为 工具名: 参数
Observation: 工具的执行结果（这一步由系统自动返回，绝对不要自己写 Observation 的内容！）

你可以使用的工具只有以下两个：
1. what_weather: 传入一个城市名，返回天气信息。例如 -> Action: what_weather: 南京
2. calculate: 传入一个数学表达式，返回计算结果。例如 -> Action: calculate: 123*456

如果你已经得出了最终结论，请输出：
Final Answer: 你的最终回答
"""

def run_react_agent(user_query: str):
    print(f"用户提问: {user_query}\n")
    print("------------------------------------------")
    
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_query}
    ]
    
    max_turns = 5
    
    for turn in range(max_turns):
        print(f"开始第 {turn + 1} 轮推理")
        
        response = client.chat.completions.create(
            model="qwen2.5-omni-7b", 
            messages=messages,
            temperature=0,
            stop=["Observation:", "Observation"]
        )
        
        agent_output = response.choices[0].message.content.strip()
        print(f"模型输出:\n{agent_output}")
        
        messages.append({"role": "assistant", "content": agent_output})
        
        if "Final Answer:" in agent_output:
            print("\n 任务圆满结束！")
            break
            
        action_match = re.search(r"Action:\s*(\w+):\s*(.*)", agent_output)
        
        if action_match:
            tool_name = action_match.group(1).strip()
            tool_args = action_match.group(2).strip()
            
            print(f" 拦截到action -> 准备调用工具: [{tool_name}], 参数: [{tool_args}]")
            
            if tool_name in available_tools:
                observation = available_tools[tool_name](tool_args)
            else:
                observation = f"错误：系统不存在名为 '{tool_name}' 的工具，请检查拼写。"
                
            print(f"真实观察结果 (Observation): {observation}\n")
            print("------------------------------------------")
            
            messages.append({"role": "user", "content": f"Observation: {observation}"})
            
        else:
            error_msg = "错误：未解析到有效的 Action 格式，请严格按照 'Action: 工具名: 参数' 的格式输出。"
            print(f" {error_msg}\n")
            messages.append({"role": "user", "content": f"Observation: {error_msg}"})
            
    else:
        print("\n 达到最大思考轮数。")

if __name__ == "__main__":
    test_query = "我想知道上海的天气怎样，并且计算9*9。"
    run_react_agent(test_query)