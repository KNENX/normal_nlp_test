# 地理信息语义提取（Prompt Engineering）

从自然语言查询中提取结构化地理信息（时间、空间、专题）。

## 核心文件

| 文件             | 作用                                                        |
| ---------------- | ----------------------------------------------------------- |
| `main.py`        | 批量处理 `test_input.txt` 中的查询，结果输出到 `output.csv` |
| `quick_test.py`  | 交互式单条测试脚本，运行时输入 API Key、模型和查询语句      |
| `test_input.txt` | 批量测试用例文件（30条示例查询）                            |
| `.env.example`   | 环境变量模板，复制为 `.env` 后填入 API Key                  |
| `prompts`        | 存放提示词的文件夹                                          |

## 配置方法

1. 复制环境变量模板：

   ```bash
   cp .env.example .env
   ```

2. 编辑 `.env` 文件，填入你的 API Key：

   ```bash
   API_KEY=你的_api_key
   ```

3. （可选）修改 `BASE_URL` 为其他兼容 OpenAI 格式的 API 地址

## 测试流程

### 方式一：快速单条测试

适合调试提示词效果，直接修改文件中的占位符后运行：

```bash
python quick_test.py
```

使用前需修改 `quick_test.py` 中的四个占位符：

- `api_key`：填入你的 API Key
- `base_url`：API 地址（默认 SiliconFlow）
- `model`：模型名称
- `user content`：测试查询语句

### 方式二：批量测试

适合评估提示词在大量用例上的表现：

```bash
python main.py
```

程序会：

1. 读取 `test_input.txt` 中的查询列表
2. 逐条调用 LLM 进行语义提取
3. 将原始输入和 LLM 输出保存到 `output.csv`

## 依赖安装

```bash
pip install openai python-dotenv
```

## 提示词说明

- `SYSTEM_PROMPT` 中定义了完整的时间、空间、专题三维提取规则
- 支持时间类型判定：多期 / 时间段 / 单期 / 未指定
- 支持空间类型判定：多区域并列 / 包含参照对象 / 单一区域 / 未指定
- 支持 {{CURRENT_TIME}} 模板替换

## .gitignore 建议

确保已添加：

```
.env
output.csv
__pycache__/
*.pyc
```
