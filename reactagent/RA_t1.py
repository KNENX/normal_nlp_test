import os
import re
from openai import OpenAI

# 1. 初始化客户端
# 请确保你在终端配置了环境变量: export OPENAI_API_KEY="your-key"
client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

# 2. 定义 Agent 可以使用的本地工具（Tools）
def get_planet_mass(planet_name: str) -> str:
    """获取太阳系特定行星的质量（模拟数据库查询）"""
    mass_dict = {
        "地球": "5.97 × 10^24 kg",
        "木星": "1.898 × 10^27 kg",
        "火星": "6.39 × 10^23 kg"
    }
    return mass_dict.get(planet_name, "未找到该行星的数据。")

def calculate_ratio(mass_a_str: str, mass_b_str: str) -> str:
    """计算两个科学计数法数值的比值（模拟计算工具）"""
    # 这里为了 Demo 简化，直接针对木星和地球的硬编码简化计算逻辑
    if "1.898" in mass_a_str and "5.97" in mass_b_str:
        return "木星质量大约是地球的 318 倍。"
    return "计算逻辑太复杂，工具罢工了。"

# 工具映射字典，方便后续代码根据大模型的输出进行动态调用
available_tools = {
    "get_planet_mass": get_planet_mass,
    "calculate_ratio": calculate_ratio
}

# 3. 编写强力的 ReAct 系统提示词（System Prompt）
# 这个提示词是给大模型定死“思考-行动-观察”规范的关键
SYSTEM_PROMPT = """
你是一个具备推理和工具调用能力的 AI 助理。你必须通过以下固定的循环步骤来回答用户的问题：

Thought: 思考你当前需要做什么，下一步需要获取什么信息。
Action: 执行某个工具。格式必须是 tool_name: 参数。你只能使用以下可用的工具：
    - get_planet_mass: 参数为行星名称（字符串）。例如：get_planet_mass: 木星
    - calculate_ratio: 参数为两个质量字符串，用逗号隔开。例如：calculate_ratio: 1.898, 5.97
Observation: 这里的工具运行结果会由系统自动反馈给你。
... (上述循环可以重复多次)
Final Answer: 当你获得了足够的信息后，用这句话输出给用户的最终答案。

每一次输出，你只能写到 Action: 或者 Final Answer: 为止，不要自己脑补 Observation: 的内容。

开始！
"""

# 4. Agent 主循环核心逻辑
def run_react_agent(user_query: str):
    print(f"🚀 用户提问: {user_query}\n")
    
    # 初始化对话历史
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_query}
    ]
    
    max_turns = 5  # 防止死循环，设置最大思考轮数
    
    for turn in range(max_turns):
        print(f"--- 🧠 第 {turn + 1} 轮思考 ---")
        
        # 调用大模型（将温度设为0，保证逻辑严密不瞎编）
        response = client.chat.completions.create(
            model="gpt-4o-mini", # 或者使用 gpt-4o 等其他模型
            messages=messages,
            temperature=0
        )
        
        agent_output = response.choices[0].message.content
        print(agent_output)
        
        # 将模型的思考过程记录到上下文中
        messages.append({"role": "assistant", "content": agent_output})
        
        # 检查模型是否给出了最终答案
        if "Final Answer:" in agent_output:
            print("\n🎉 任务圆满完成！")
            break
            
        # 解析模型给出的 Action 行 (使用正则表达式提取工具名和参数)
        action_match = re.search(r"Action:\s*(\w+):\s*(.*)", agent_output)
        if action_match:
            tool_name = action_match.group(1)
            tool_args = action_match.group(2).strip()
            
            print(f"\n⚙️ 拦截到 Action，系统正在自动调用本地工具: [{tool_name}]，参数为: [{tool_args}]")
            
            # 执行本地函数
            if tool_name in available_tools:
                if "," in tool_args: # 处理多个参数的情况
                    args = [a.strip() for a in tool_args.split(",")]
                    observation = available_tools[tool_name](*args)
                else:
                    observation = available_tools[tool_name](tool_args)
            else:
                observation = f"错误：工具 {tool_name} 不可用。"
                
            print(f"📊 工具返回结果 (Observation): {observation}\n")
            
            # 关键步骤：把本地工具跑出来的 Observation 伪装成系统提示，重新喂回给大模型
            messages.append({"role": "user", "content": f"Observation: {observation}"})
        else:
            print("\n❌ 模型未给出合法的 Action 或 Final Answer，逻辑中断。")
            break
    else:
        print("\n⏳ 达到了最大思考轮数，Agent 未能完成任务。")

# 5. 测试运行
if __name__ == "__main__":
    # 这个问题迫使大模型必须先查木星质量，再查地球质量，最后调用比例计算工具，完美触发 ReAct 链条
    query = "请帮我查一下木星的质量和地球的质量，并告诉我木星大约是地球的多少倍？"
    run_react_agent(query)