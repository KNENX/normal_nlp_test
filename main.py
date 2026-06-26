import json
import os
from datetime import datetime
import csv
import time
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

API_KEY = os.environ.get("API_KEY")
API_BASE = os.environ.get("BASE_URL")

if not API_KEY:
    raise ValueError("请先在 .env 文件中设置 API_KEY")

client = OpenAI(
    api_key=API_KEY,
    base_url=API_BASE
)

# 下方更改prompt文件地址
PROMPT_FILE = "prompts/prompt_v2.txt"

with open(PROMPT_FILE, "r", encoding="utf-8") as f:
    SYSTEM_PROMPT = f.read()

current_time = datetime.now().strftime("%Y-%m-%d")
SYSTEM_PROMPT = SYSTEM_PROMPT.replace("{{CURRENT_TIME}}", current_time)

with open("test_input.txt","r",encoding="utf-8") as f:
    test_sentences = [line.strip() for line in f if line.strip()]

results = []
for idx, sentence in enumerate(test_sentences):
    print(f"正在处理第 {idx+1} 条：{sentence}")
    
    try:
        response = client.chat.completions.create(
            model="qwen2.5-omni-7b",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": sentence}
            ],
            temperature=0.0,
            response_format={"type": "json_object"}
        ) 
        raw_output = response.choices[0].message.content
        results.append({
            "原始输入": sentence,
            "llm输出": raw_output
        })
    except Exception as e:
        print(f"请求失败：{e}")
        results.append({
            "原始输入": sentence,
            "llm输出": f"ERROR: {e}"
        })
    time.sleep(0.5)

with open("output.csv", "w", encoding="utf-8-sig",newline="") as f:
    fieldnames = ["原始输入", "llm输出"]
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(results)

print("处理完成，结果已保存到 output.csv")