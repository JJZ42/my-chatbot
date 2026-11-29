# 🤖 my-chatbot — DeepSeek 智能问答机器人四阶段实践

> 从一行 API 调用到文档知识库问答，记录我在 AI 应用上的完整学习轨迹

![Python](https://img.shields.io/badge/Python-3.12-3776ab?style=flat-square&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-ff4b4b?style=flat-square&logo=streamlit&logoColor=white)
![DeepSeek](https://img.shields.io/badge/LLM-DeepSeek--V3_/_R1-4d6bfe?style=flat-square)
![RAG](https://img.shields.io/badge/RAG-ChromaDB_/_TF--IDF-f59e0b?style=flat-square)

---

## 📖 这个仓库是什么

这不是一份「作品」，是**一条学习路径的四个快照**。同一个问题——
「怎么让 LLM 回答得又准又有用」——我在四个阶段给出了四种不同深度的答案：

| 阶段 | 文件 | 形态 | 解决的问题 |
|:--:|---|---|---|
| **① CLI** | `chatbot_basic.py` | 终端交互循环 | 跑通 DeepSeek API，理解 messages / system prompt / temperature |
| **② Web** | `chatbot_web.py` | Streamlit 网页 | 做出别人能用的界面，加模型切换与人格切换 |
| **③ RAG** | `chatbot_rag.py` | ChromaDB 向量检索 | 让模型回答「它本来不知道的知识」，理解向量数据库与余弦相似度 |
| **④ 文档问答** | `app.py` | TF-IDF + PDF/Word 解析 | 让知识库从「写死的几条文本」变成「用户上传的任意文档」 |

第一阶段是大一写的，第四阶段是后来的。**把它们放在一起，是想让人看到我理解的变化过程**，
而不只是最终结果。仓库里的 `前后对比差异报告.md` 记录了阶段之间的具体差异。

---

## ✨ 各阶段能力

### ① chatbot_basic.py — 最小可用

- `ask_ai(question)` 单函数封装 DeepSeek 调用
- System Prompt 设定为「编程助手」，要求回答简洁、代码完整可运行
- `temperature=0.7`、`max_tokens=2048`（注释里写明了 DeepSeek 不指定会截断，是踩过的坑）
- 终端交互循环，`q` / `quit` / `退出` 均可结束，空输入自动跳过

### ② chatbot_web.py — 可交互的 Web 版

- `st.cache_resource` 缓存 OpenAI 客户端，避免每次交互重建连接
- **模型切换**：`deepseek-chat`（V3，通用对话）/ `deepseek-reasoner`（R1，推理增强）
- **5 种人格**，每种对应一套独立 System Prompt：

  | 人格 | 行为约束 |
  |---|---|
  | 编程导师 👨‍💻 | 通俗解释概念，必须给可运行代码，指出新手常见错误 |
  | 英语老师 📚 | 中英双语回答，纠正语法，给出更地道的表达 |
  | 通用助手 🤖 | 中性回答 |
  | 段子手 😂 | 幽默风格 |
  | C 语言专家 🔧 | 专注 C 语言细节 |

  这个阶段我最大的收获是理解：**人格不是换个名字，是换一套输出约束。**

### ③ chatbot_rag.py — 检索增强生成

- `chromadb.Client()` 内存模式（关程序即释放，适合演示）
- `create_knowledge_base(texts)` 把文本列表灌入 collection `my_docs`
- `metadata={"hnsw:space": "cosine"}` 指定余弦相似度
- 创建前先尝试 `delete_collection` 清理同名旧库，用 `try/except` 吞掉「不存在」的异常
- 检索 top-k 相关片段拼进 Prompt，再交给 DeepSeek 生成答案

### ④ app.py — 文档知识库问答（当前主力版本）

- **文档解析**：`PyPDF2.PdfReader` 读 PDF，`python-docx.Document` 读 Word
- **检索**：`sklearn.TfidfVectorizer` + `cosine_similarity` + numpy
- **界面**：Streamlit + 大量自定义 CSS（渐变背景、Logo 浮动动画 `float`、辉光动画 `glow`）
- 用户上传文档 → 分块 → 建 TF-IDF 索引 → 提问检索 → LLM 生成答案

**为什么第 ④ 阶段用 TF-IDF 而不是继续用向量模型？**
因为文档量不大时，TF-IDF 零模型依赖、零 API 成本、启动快，
而关键词匹配在中文技术文档上的召回其实够用。
这是我在做完第 ③ 阶段之后才想明白的取舍——**先有能跑的方案，再谈要不要上重武器。**

---

## 📂 项目结构

```
my-chatbot/
├── chatbot_basic.py            ① CLI 交互版
├── chatbot_web.py              ② Streamlit Web 版（模型 + 人格切换）
├── chatbot_rag.py              ③ ChromaDB 向量检索 RAG 版
├── app.py                      ④ 文档知识库问答（TF-IDF + PDF/Word）
├── test_env.py                 环境自检脚本
├── requirements.txt            依赖清单
├── runtime.txt                 Python 3.12（Streamlit Cloud 部署用）
├── 功能报告.md                  功能说明文档
├── 前后对比差异报告.md           各阶段差异对比
└── 智能问答机器人完整项目.md      完整项目记录
```

---

## 🚀 快速开始

```bash
git clone https://github.com/JJZ42/my-chatbot.git
cd my-chatbot
pip install -r requirements.txt

# 配置密钥
echo "DEEPSEEK_API_KEY=sk-your-key" > .env

# ① CLI 版
python chatbot_basic.py

# ② Web 版
streamlit run chatbot_web.py

# ③ RAG 版（需额外安装 chromadb，见下方「已知问题」）
pip install chromadb
streamlit run chatbot_rag.py

# ④ 文档知识库问答（主力版本）
streamlit run app.py
```

---

## ⚠️ 已知问题

- **`chatbot_rag.py` 导入了 `chromadb`，但 `requirements.txt` 里没有这一项。**
  直接 `pip install -r requirements.txt` 后运行第 ③ 阶段会 `ModuleNotFoundError`，
  需要手动 `pip install chromadb`。这是个真实的疏漏，留着提醒自己写依赖要跑一遍干净环境。
- **ChromaDB 用的是内存模式**，进程退出即丢失，不能用于持久化场景。
  应改为 `chromadb.PersistentClient(path=...)`。
- **TF-IDF 分词按空格切**，对中文需要先接 `jieba` 分词，否则中文文档的检索效果会明显下降。
- **`app.py` 单文件 4 万多字符**，样式、逻辑、检索全堆在一起，应该拆分模块。

---

## 🔗 后续演进

这个项目里学到的东西，后来用在了两个更完整的项目上：

- **[briefing-tool](https://github.com/JJZ42/briefing-tool)** — 把「System Prompt 约束输出风格」
  用到国企公文生成，Flask + SQLite 持久化
- **[bidscope](https://github.com/JJZ42/bidscope)** — 把「检索 + LLM 结构化提取」
  用到招投标信息聚合，加上异步爬虫、语义去重、定时调度、飞书推送

---

## 📄 License

[MIT](LICENSE)
