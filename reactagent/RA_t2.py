import os
import re
from openai import OpenAI
import datetime

client = OpenAI(api_key=os.getenv("API_KEY"), base_url=os.getenv("BASE_URL"))

def get_date_info() -> str:
    """获取当前日期信息"""
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def calculate(expression): 
    try:
        return str(eval(expression))
    except Exception as e:
        return f"error: {e}"

tools = {
    "get_date_info": get_date_info,
    "calculate": calculate
}

system_prompt = """

你是一个ReAct Agent。

你可以使用以下工具：

1. calculator
用途：
数学计算

输入格式：
数字表达式

例如：
Action:
calculator

Action Input:
123*456


2. get_time
用途：
获取当前时间

输入为空


你必须严格按照以下格式思考：

Thought:
你的思考

Action:
工具名称

Action Input:
工具输入


如果不需要工具，
直接输出：

Answer:
你的答案


"""

