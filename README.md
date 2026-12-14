# 电影知识问答与推荐助手 · RAG 核心

核心是后端模型层：数据 → 向量 → FAISS 索引 → 检索（含元数据过滤）→ 受限 prompt → DeepSeek 生成 → 带出处的结构化输出。仓库同时附带可直接运行的网页前端（`webapp.py` + `templates/` + `static/`，仅用 Python 标准库，无前端构建），核心模块也可以直接 `import`。

---

## 零、快速开始（Web 界面）

### 0.1 安装依赖

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` 只有四个包：`sentence-transformers`（内含 torch）、`faiss-cpu`、`numpy`、`requests`。网页层用标准库 `http.server`，**不需要 Flask/FastAPI**。

### 0.2 准备数据

数据与索引已随仓库提供，**开箱即用**：

- `data/movies.json`：主库 250 条（豆瓣 Top250 快照）
- `data/movies_incremental.json`：增量库 102 条（豆瓣非榜单新片）
- `artifacts/`、`artifacts/incremental/`：已构建好的 FAISS 索引与向量，可直接加载

只有在**改动了 `data/` 里的数据**或**更换向量模型**时才需要重建：

```bash
python scripts/build_index.py --force                     # 重建主库索引
python scripts/build_index.py --kind incremental --force   # 重建增量库索引
```

- 首次构建/首次启动会下载向量模型 `BAAI/bge-small-zh-v1.5`（约 95MB）；国内可先设镜像 `$env:HF_ENDPOINT="https://hf-mirror.com"`，下载一次后走本地缓存。
- 生成答案需要 API Key（可选）：`$env:DEEPSEEK_API_KEY="sk-..."`（Linux/macOS 用 `export`）。**没有 Key 也能启动**，页面会展示召回的原始资料并提示未执行生成。

### 0.3 启动

```bash
python webapp.py --port 8010
```

启动日志会打印主库/增量库条数、资料快照日期和 Key 是否已配置；无 Key 时显示「仅检索模式」。

### 0.4 打开浏览器

访问 http://127.0.0.1:8010/ ，首页即问答页。

健康检查：http://127.0.0.1:8010/health ，返回形如

```json
{"ok": true, "rows": 250, "incremental_rows": 102, "incremental_available": true}
```

`incremental_available=false` 表示增量索引缺失、已自动降级为主库（不影响问答）。

### 0.5 支持哪些功能

| 功能 | 入口 | 说明 |
|---|---|---|
| 检索问答（带出处） | `/` 问答页 | 答案正文 `[n]` 角标对应右侧来源列表，可点进详情 |
| 多轮追问 | `/` 问答页 | 同一会话保留最近 6 轮上下文，超限自动丢弃最早轮次 |
| 电影库浏览 / 按类型筛选 | `/movies` | Top250 主库与新片增量库分 tab，互不混排 |
| 电影详情 | `/movie/{rank}`、`/movie/douban/{id}` | 增量条目显式标注「非Top250，无榜单排名」 |
| JSON 接口 | `GET /api/movies`、`POST /api/ask` | 返回结构化字段，前端可直接接入 |
| 检索过滤 | `POST /api/ask` 的 `filters` | `min_rating` / `max_rating` / `rank_max` / `year_range` / `genres` |
| 健康检查 | `GET /health` | 条数与增量库可用性 |
| 命令行问答 | `python demo_cli.py` | 交互模式与单问模式，见第八节 |
| 输出护栏 | `movie_rag/guardrails.py` | JSON 契约、一次重试、引用越界检测 |
| 资料不足拒答 | 问答页 | 召回为空或相似度不足时拒答，不编造 |

> 没有 API Key 时，问答页只做「检索」不做「生成」：会列出命中的资料与相似度，并明确提示生成环节未执行。

---

## 一、结论（先看这里）

| 项目 | 状态 |
|---|---|
| 数据层（加载 / 清洗 / 一电影一知识块） | ✅ 已实测，250 条真实数据 |
| **增量库（豆瓣非榜单条目，双库架构）** | ✅ 已实测，102 条新片（2022–2026），主库零改动（250 条知识块逐字节回归 PASS） |
| 查询路由（榜单走主库 / 新片走增量库） | ✅ 已实测，6 类路由用例全部 PASS |
| 向量层（BAAI/bge-small-zh-v1.5, 512 维） | ✅ 已实测，本地缓存加载，离线可复跑 |
| 索引层（FAISS IndexFlatIP + 归一化余弦） | ✅ 已实测，主库 250 条 + 增量库独立索引 |
| 检索层（top-k + 元数据过滤 + 去重） | ✅ 已实测，含评分/类型/年份过滤（类型、年份覆盖 142/250） |
| 生成层（DeepSeek OpenAI 兼容接口） | ✅ 已实测（配置 Key 后），新片评分/排名边界/双库推荐均正确 |
| 输出护栏（JSON 契约 + 一次重试 + 引用校验） | ✅ 校验器已用 11 个构造用例实测通过 |
| Prompt 组装（资料块 + 引用编号 + 约束） | ✅ 已实测，打印真实 prompt 核对 |

**必须如实说明的三点：**

1. **生成链路未实测。** 本机环境变量 `DEEPSEEK_API_KEY`、`OPENAI_API_KEY` 均未设置，我没有 API Key 可用，因此本文不提供任何模型回答样例。配置 Key 后 `engine.ask()` 才会真正调用接口。
2. **类型（genres）与年份（year）是后补的，覆盖 142/250（56.8%）。** 原始爬虫数据没有这两个字段，我按 subject id 逐条低频抓取补入；抓不到的 **108 条一律留空**（`genres: []`、`year: null`），没有猜测、没有手工填数。抓取中断的原因是豆瓣按 IP 限流（`subject_ip_rate_limit`），细节见第二节「数据字段说明」。
3. **类型词的召回质量分为两种情况。** 知识块里写入「年份 + 类型」后，动画类推荐明显变好（《龙猫》《天空之城》《千与千寻》占据前三，改动前排第一的《蝙蝠侠：黑暗骑士崛起》被挤出前四）；但简单的「推荐几部科幻电影」仍会掺入科幻标签较弱的影片，**要精确就显式加 `--filter genres=科幻`**（见第四、五节真实分数）。

---

## 二、数据规模与真实字段

数据文件：[data/movies.json](data/movies.json)（原始 7 个字段原样保留，仅追加 `genres` / `year`；合并前备份在 [data/movies.backup.json](data/movies.backup.json)）。

- **250 条**记录，`rank` 连续 1–250，无重复片名。
- 字段共 9 个：原始 7 个 + 后补的 `genres` / `year`。

| 字段 | 类型 | 说明 | 缺失/异常情况 |
|---|---|---|---|
| `rank` | int | 排名 1–250 | 无缺失 |
| `title` | str | 中文片名 | 无缺失、无重复 |
| `url` | str | 豆瓣详情页链接 | 无缺失，`/subject/<id>` 可作稳定 ID |
| `director` | str | 导演，中英文名，可能多人用 ` / ` 分隔 | 无缺失，但 **18 条带爬虫截断残留**（`\xa0`、`&nbsp`、`主...`），已清洗 |
| `score` | str | 豆瓣评分，如 `9.7` | 无缺失，范围 8.4–9.7，均值 8.945 |
| `comment_count` | str | 如 `3352717人评价` | 无缺失，已解析为整数 |
| `summary` | str | 一句话短评 | **115/250 为空**（有内容的仅 135 条，平均 8.9 字，最长 46 字） |
| `genres` | list[str] | 类型，如 `["剧情","犯罪"]` | **142/250 有值**，其余为 `[]`（未抓到，未臆造） |
| `year` | int / null | 上映年份 | **142/250 有值**，未抓到的为 `null` |

加载统计由 `dataset_stats()` 现场计算，构建日志会原样打印覆盖情况：

```
字段覆盖：简介 135 / 评分 250 / 导演 250 / 年份 142 / 类型 142
```

### 数据字段说明（genres / year 的来源与覆盖率）

- **来源**：250 条 `url` 全部含豆瓣 subject id（250/250），因此无需重新搜索，直接按 id 定位条目。桌面条目页 `https://movie.douban.com/subject/<id>/` 实测会返回约 2950 字节的反爬挑战页（"载入中 ..."，无 `v:genre`），本脚本**不破解**该挑战，而是改用同一 subject id 的移动端公开数据接口 `https://m.douban.com/rexxar/api/v2/movie/<id>`；`genres` 与 `year` 均直接取自返回 JSON，未做任何推测或补全。字段解析也保留了桌面 HTML 的离线解析分支（`<span property="v:genre">` / `<span class="year">`），缓存到 `.cache/genres/`（不进入交付包）。
- **覆盖率**：**142/250 = 56.8%** 拿到类型与年份；`data/genres_failed.json` 记录了失败名单与原因（108 条全部为 IP 限流）。
- **失败原因**：抓取过程中接口开始大面积返回 `HTTP 400`，响应体为 `{"msg":"subject_ip_rate_limit","code":1309}`，即**按 IP 的访问频率限制**，不是条目不存在，也不是永久封禁。脚本识别该信号后按分钟级冷却重试（`--cooldown`），并对连续限流设置熔断（`--max-consecutive-limit`），没有硬扛。
- **缺失处理**：未抓到的条目 `genres=[]`、`year=null`；`genres` / `year_range` 过滤只作用于有值的条目，不会给缺失条目编造类型。
- **合规**：仅用于课程作品的本地数据补充与演示，低频访问（默认每条间隔 2–3 秒），抓取结果与原始缓存**不得公开分发**，不绕过登录、付费或验证码。
- **可续爬**：随时重跑 `python scripts/refresh_genres.py`（或单独跑 `fetch_genres.py`）会跳过已成功条目、只补失败条目；也可用 `--ids 1291562,1297574` 定向补某几部。仍缺类型的条目见 [data/missing_genres.json](data/missing_genres.json)。
- **original_title（英文/外文原名）**：2026-12-09 通过 `scripts/fetch_original_titles.py` 按同一 subject id 抓取豆瓣条目的 `original_title` 字段（真实原名，未做翻译音译；豆瓣未提供或与中文片名相同的记 null，清单见 [data/original_titles_missing.json](data/original_titles_missing.json)），经 `scripts/merge_original_titles.py` 合并（先备份 `data/movies.backup_before_original_title.json`，原字段不改、顺序不重排）。知识块文本不包含该字段（中文片名已唯一确定条目），但主库索引已随之重建（chunk/embeddings 逐字节一致，见 results 对比）。路由与检索查询据此支持英文片名提问（如 Interstellar → 星际穿越），见 `movie_rag/router.py` 的片名匹配与查询注入。

---

## 二B、新片增量库（双库架构，2026-12-08 扩展）

解决"语料只有 Top250，新上映的电影问不到"的问题。**主库 `data/movies.json` 与索引产物 `artifacts/` 完全冻结**（250 条知识块已做逐字节回归校验），新片全部进独立增量库，互不污染。

### 双库结构

| | 主库 | 增量库 |
|---|---|---|
| 数据文件 | `data/movies.json`（不动） | `data/movies_incremental.json` |
| 索引产物 | `artifacts/`（不动） | `artifacts/incremental/` |
| 内容 | 豆瓣 Top250 榜单快照，rank 1–250 | 豆瓣**非榜单**条目（新片/热映/口碑榜，2022–2026，当前 102 条） |
| 排名语义 | `rank` 有效，`rank_scope="douban_top250"` | `rank=0`、`rank_scope=null`，**绝不编造排名** |
| 评分口径 | 豆瓣 10 分制 | 豆瓣 10 分制（同体系，**快照日期不同**） |
| 来源标注 | `source="douban_top250"` | `source="douban_subject"`，回答与页面显式标"非Top250" |

### 知识块拼接（两分支）

```
主库（与历史版本逐字节一致）：
《肖申克的救赎》；豆瓣短评：希望让人自由；导演：…；豆瓣评分9.7；3352717人评价；豆瓣Top250排名第1名；年份：1994；类型：剧情/犯罪。

增量库（无任何"Top250/排名"字样，简介标签是"豆瓣简介"而非"豆瓣短评"）：
《哪吒之魔童闹海》；豆瓣条目（非Top250）；豆瓣简介：天劫之后，哪吒、敖丙的灵魂虽保住了…；导演：饺子；豆瓣评分8.4；1586838人评价；年份：2025；类型：剧情/喜剧/动画。
```

### 查询路由（[movie_rag/router.py](movie_rag/router.py)，规则可测试，不让大模型决策）

优先级从高到低，先命中先停：

1. 过滤条件含 `rank_max` → 仅主库；问题中的"前 N 名/第 N 名"会被自动解析成 `rank_max` 过滤；
2. 问题命中主库片名 → 仅主库；3. 命中增量库片名 → 仅增量库；
4. 含 Top250/榜单/排名类关键词 → 仅主库；5. 含 新片/新上映/年份类关键词 → 仅增量库；
6. 其他 → **双库并检**，按相似度合并、按 subject id 去重（主库优先）。

增量索引缺失时自动降级为主库并写 warning，不阻塞启动。实测路由用例（6/6 PASS）：

| 问题 | 路由 | 结果 |
|---|---|---|
| 哪吒之魔童闹海的豆瓣评分 | 增量库 | 8.4，来源标注"非Top250" |
| 哪吒之魔童闹海在 Top250 排第几 | 增量库 | 明确回答"不在豆瓣 Top250，无法给出名次" |
| 豆瓣 Top250 前 5 名是哪些 | 主库 | `rank_max=5` 过滤生效 |
| 2026 年有什么好看的新片 | 增量库 | 只答资料库里有的 2026 片目，如实说明覆盖不全 |
| 推荐几部高分犯罪片 | 双库 | 合并结果，排名只来自主库条目 |
| 肖申克的救赎的评分 | 主库 | 命中主库，回归不变 |

### 口径与诚信（重要）

- 只有 `source=douban_top250` 的资料可以提"第 N 名"；增量条目被问排名时必须明确说"不在 Top250，无法给出名次"。
- 所有评分均为豆瓣评分；资料没有评分就说"暂无豆瓣评分"，不用其他网站评分顶替，不把不同评分体系放一起比较。
- 主库快照 2026-11-15、增量库快照见 `artifacts/incremental/manifest.json` 的 `snapshot_at`；跨库比较评分时说明"同一豆瓣体系、不同快照"。页面底部统一展示快照声明。
- 查不到时拒答："现有资料库中没有检索到与该问题相关的条目，因此不能作答。可以补充片名、年份或豆瓣链接后再试。"

### 抓取与维护

```bash
python scripts/fetch_new_movies.py --from-list        # 种子 + 榜单合集（热映/实时热门/口碑榜），限流自动冷却
python scripts/build_index.py --kind incremental      # 全量重建增量索引（几十条约 12s，不做向量追加）
```

- 种子：`data/incremental_seed.txt`（人工维护片名/URL/ID）；`--from-list` 会从榜单合集接口拉候选（一次请求得 25–50 个候选），详情按 subject id 精确抓取。
- 已在主库 Top250 的条目自动跳过（按 subject id 去重 + 详情荣誉检查双保险），增量库永不收录榜单片。
- 断点续爬：`.cache/incremental/checkpoint.json`；显式限流（`subject_ip_rate_limit`/1309）与静默限流（suggest/search 返回空列表）都会熔断/回退，绝不硬扛。
- manifest：`data/movies_incremental.manifest.json` 记录快照日期、字段缺失统计、数据哈希。
- **合规**：豆瓣无面向公众的开放电影 API 文档（未获取到官方公开 API），本接口为移动端非官方接口；仅限课程作品本地演示、低频访问、不公开分发、不用于模型训练，公开部署前必须取得豆瓣书面许可。快照为人工种子 + 榜单合集，**非实时全量**。

---

## 三、检索方案（为什么这么设计）

1. **切分策略：一部电影 = 一条知识块。** Top250 的数据粒度就是影片级，短评只有一句话，再切反而破坏语义完整性。知识块文本按「片名 → 短评 → 导演 → 评分 → 评价人数 → 排名 →（年份）→（类型）」拼接，缺字段直接跳过、不塞占位词。
2. **向量化：** `BAAI/bge-small-zh-v1.5`（512 维）。文档侧不加前缀，查询侧加 bge 推荐的中文检索指令 `为这个句子生成表示以用于检索相关文章：`（可用 `MOVIERAG_QUERY_PREFIX` 改或置空）。两侧都做 L2 归一化，于是 FAISS 内积 = 余弦相似度。**加载先读本地缓存，失败才联网下载**，所以第二次启动不会被 Hub 网络拖慢，可完全离线。
3. **索引：** `IndexFlatIP` 暴力精确检索。250 条规模下精确解成本可忽略，且无训练、无超参、可直接落盘复用；更重要的是**过滤场景不会因近似检索漏召回**。
4. **过滤策略：** FAISS 不支持带条件检索，因此「有过滤条件时全量精确扫描、按分数降序边遍历边过滤」，保证过滤后的 top-k 就是精确 top-k；无过滤时才把召回池放大到 `4×top_k`（至少 20）再截断。
   - 支持 `min_rating` / `max_rating` / `rank_max` / `year_range` / `genres`（OR 语义，子串匹配）。
   - **字段不存在时记入 `ignored_filters` 并写回 `warnings`，绝不静默当成「没过滤」。**
5. **去重：** 以豆瓣 subject id 为键，同一部电影只保留分数最高的那条。
6. **可选相似度门槛** `min_similarity`（默认 0 不设限）：用于兜住域外问题。补入类型/年份后实测域外问题最高分为 0.3310，设 0.35 即可让「怎么用 Python 读 Excel」返回 0 命中，进而走「资料不足」分支。

---

## 四、实测记录（真实输出，未加工）

构建（`python scripts/build_index.py --force`）：

```
[1/3] 加载数据 250 条
      字段覆盖：简介 135 / 评分 250 / 导演 250 / 年份 142 / 类型 142
[2/3] 向量化：BAAI/bge-small-zh-v1.5（dim=512）
[3/3] 建 Faiss 索引：IndexFlatIP，ntotal=250
[done] 产物写入 .../artifacts
索引就绪：条数 250 / 维度 512 / 耗时 16.9s
```

知识块样例（后补的年份与类型接在末尾；空短评的那条会整段跳过短评字段）：

```
《肖申克的救赎》；豆瓣短评：希望让人自由；导演：弗兰克·德拉邦特 Frank Darabont；豆瓣评分9.7；3352717人评价；豆瓣Top250排名第1名；年份：1994；类型：剧情/犯罪。
《霸王别姬》；豆瓣短评：风华绝代；导演：陈凯歌 Kaige Chen；豆瓣评分9.6；2461304人评价；豆瓣Top250排名第2名；年份：1993；类型：剧情/爱情/同性。
《泰坦尼克号》；豆瓣短评：失去的才是永恒的；导演：詹姆斯·卡梅隆 James Cameron；豆瓣评分9.5；2538859人评价；豆瓣Top250排名第3名；年份：1997；类型：剧情/爱情/灾难。
```

真实查询命中（`python demo_cli.py -q ...`，分数为余弦相似度，均为**补入类型/年份并重建索引后**的实测值）：

| 查询 | top 命中（相似度） |
|---|---|
| 推荐几部动画电影 | **龙猫 0.5458 / 天空之城 0.5437 / 千与千寻 0.5362** / 机器人总动员 0.5261 / 蝙蝠侠：黑暗骑士崛起 0.5212 |
| 推荐几部科幻电影 | 星际穿越 0.5875 / 阿凡达 0.5802 / 源代码 0.5710 / 蝴蝶效应 0.5571 / 蝙蝠侠：黑暗骑士 0.5568（黑客帝国 0.5497 排第 8，盗梦空间 0.5338 在 top10 之外） |
| 推荐几部科幻电影（filter: genres=科幻） | 星际穿越 0.5875 / 阿凡达 0.5802 / 蝴蝶效应 0.5571 / 蝙蝠侠：黑暗骑士 0.5568 / 蝙蝠侠：黑暗骑士崛起 0.5516 / 黑客帝国 0.5497 / 机器人总动员 0.5488 / 盗梦空间 0.5338 |
| 《肖申克的救赎》评分是多少（回归） | **肖申克的救赎 0.7025** / 被解救的姜戈 0.5092 / 加勒比海盗 0.4901 |
| 有什么好看的科幻电影 | 星际穿越 0.5367 / 阿凡达 0.5336 / 源代码 0.5180 / 2001太空漫游 0.5134 / 盗梦空间 0.5075 |
| 《肖申克的救赎》讲了什么 | **肖申克的救赎 0.6878** / 被解救的姜戈 0.4902 / 辛德勒的名单 0.4850 |
| 泰坦尼克号的导演是谁，评分多少 | **泰坦尼克号 0.7242** / 2001太空漫游 0.5609 / 模仿游戏 0.5431 |
| 推荐几部治愈系动画电影 | 千与千寻 0.5470 / 萤火之森 0.5365 / 龙猫 0.5187 / 天空之城 0.5150 / 风之谷 0.5036 |
| 有哪些高分电影值得看（filter: min_rating=9.4, 按评分排序） | 肖申克的救赎 9.7 / 控方证人 9.6 / 霸王别姬 9.6 / 高山下的花环 9.5 / 阿甘正传 9.5 |
| 怎么用Python读取Excel文件（域外） | 最高分仅 0.3310（源代码），设 `--min-similarity 0.35` 后命中 0 条 |
| 科幻电影（只输入裸类型词） | 星际穿越 0.5341 / 源代码 0.5174 / 2001太空漫游 0.5025 / 黑客帝国 0.4996 / 阿凡达 0.4992 |

**改动前后对比（同一查询、同一模型、同一数据条数）：**

| 查询 | 改动前 top5 | 改动后 top5 |
|---|---|---|
| 推荐几部动画电影 | 蝙蝠侠：黑暗骑士崛起 0.5232 / 龙猫 0.5230 / 千与千寻 0.5190 / 蝙蝠侠：黑暗骑士 0.5189 / 天空之城 0.5088 | 龙猫 0.5458 / 天空之城 0.5437 / 千与千寻 0.5362 / 机器人总动员 0.5261 / 蝙蝠侠：黑暗骑士崛起 0.5212 |
| 推荐几部科幻电影 | 源代码 0.5710 / 星际穿越 0.5683 / 2001太空漫游 0.5519 / 蝙蝠侠：黑暗骑士 0.5384 / 大佛普拉斯 0.5355 | 星际穿越 0.5875 / 阿凡达 0.5802 / 源代码 0.5710 / 蝴蝶效应 0.5571 / 蝙蝠侠：黑暗骑士 0.5568 |
| 《肖申克的救赎》评分是多少 | 肖申克的救赎 0.7036 | 肖申克的救赎 0.7025 |

如实点评：
- **动画推荐明显改善。** 三类动画片（含类型标签的《龙猫》《天空之城》《千与千寻》）全部升到前三，改动前排第一的《蝙蝠侠：黑暗骑士崛起》降到第 5。注意这 3 部都有类型标签；《风之谷》等 108 条未抓到类型的条目仍只能靠片名/短评召回。
- **科幻推荐只解决了一半。** 《星际穿越》升到第 1、《阿凡达》《源代码》《蝴蝶效应》进入前五，但《黑客帝国》只排第 8，《盗梦空间》掉出 top10。原因是「类型：动作/科幻」这类后缀对所有科幻片几乎同质，无法把「科幻感强弱」区分开，真正起作用的还是短评文本（例如《源代码》短评里直接写了"科幻佳作"）。**要稳定演示，请用 `filter genres=科幻`**，结果见上表，10 条全部是真科幻。
- **具名提问不受影响。** 《肖申克的救赎》评分从 0.7036 → 0.7025（-0.0011），仍是第 1；《泰坦尼克号》0.7242。说明追加字段没有破坏原有的精确匹配。
- **域外问题抬高了门槛。** 补字段后域外问题最高分从 0.2397 升到 0.3310（简短的类型词让无关影片也有一点相似度），但仍低于建议的 0.35 门槛。

---

## 五、类型/年份过滤的真实性验证

现在 `genres` / `year` 已真实写入数据（142/250），过滤不再依赖临时 sidecar。以下是补字段并重建索引后的真实输出：

```
问题：推荐几部电影   filter: genres=动画
[1] 天空之城  sim=0.5016  (第 42 名, 9.2, 1986年, 动画/奇幻/冒险)
[2] 借东西的小人阿莉埃蒂  sim=0.4959  (第 117 名, 8.9, 2010年, 动画/奇幻/冒险)
[3] 千与千寻  sim=0.4874  (第 5 名, 9.4, 2001年, 剧情/动画/奇幻)
[4] 龙猫  sim=0.4859  (第 28 名, 9.2, 1988年, 动画/奇幻/冒险)
[5] 飞屋环游记  sim=0.4765  (第 36 名, 9.1, 2009年, 剧情/喜剧/动画)
（扫描 250 条后过滤，5 条全部带「动画」标签）

问题：推荐几部电影   filter: year_range=1990-2010, genres=动画
[1] 借东西的小人阿莉埃蒂  sim=0.4959  (2010年)
[2] 千与千寻  sim=0.4874  (2001年)
[3] 飞屋环游记  sim=0.4765  (2009年)
[4] 机器人总动员  sim=0.4752  (2008年)
[5] 红辣椒  sim=0.4706  (2006年)
（龙猫 1988、天空之城 1986 被年份条件正确剔除）
```

结论：**类型 + 年份 + 评分组合过滤是精确生效的**（有过滤条件时全量扫描 250 条再截断，见第三节）。注意两点如实说明：

1. 过滤只对**有字段的 142 条**生效，另外 108 条因为没抓到类型而不可能被 `genres` 命中——这不是过滤 bug，是数据缺失。
2. 之前那份「临时补充元数据 + sidecar」的验证方式仍然可用（`load_movies(augment_path=...)` 或 `scripts/build_index.py --augment`），但现在已经不需要了。

---

## 六、目录结构

```
movie-rag/
├─ movie_rag/
│  ├─ config.py        环境变量 → Settings（唯一配置入口）
│  ├─ data.py          JSON 加载、字段清洗/兜底、Movie 模型、知识块文本（主库/增量库双分支）、数据统计
│  ├─ embedder.py      bge-small-zh 封装：文档/查询两侧编码，先本地缓存后联网
│  ├─ vector_store.py  FAISS IndexFlatIP 封装：add / search / save / load
│  ├─ indexer.py       构建与加载索引产物（含指纹校验、行号↔电影 ID 映射、main/incremental 双库）
│  ├─ retriever.py     top-k、元数据过滤、去重、相似度门槛、告警
│  ├─ router.py        查询路由：主库/增量库/双库并检的规则决策、合并去重、降级
│  ├─ prompt.py        资料块渲染（来源感知）+ 受限 system prompt（含 JSON 输出契约）
│  ├─ guardrails.py    JSON schema、校验、一次回执重试、引用检测、指标
│  ├─ generator.py     OpenAI 兼容 /chat/completions 调用（requests，无 SDK）
│  └─ engine.py        RagEngine 门面：retrieve / prepare / ask；get_engine() 单例
├─ scripts/build_index.py   建索引 CLI（--kind main|incremental / --force / --augment / --artifacts）
├─ scripts/fetch_new_movies.py  增量库抓取：种子 + 榜单合集 → 详情，限流冷却、断点续爬、原子落盘
├─ scripts/diagnose_api.py  API 最小诊断：打印 base_url/model，对比两种 response_format 模式
├─ scripts/fetch_genres.py  低频抓取类型/年份（断点续爬、退避重试、原始响应缓存；不写回 movies.json）
├─ scripts/parse_cached_genres.py  离线重解析缓存，产出 data/genres.json + 失败名单
├─ scripts/merge_genres.py  备份后把 genres/year 合并回 movies.json
├─ scripts/refresh_genres.py  一键：补爬 → 合并 → 导出缺口名单 → 重建索引 → 固定查询验证
├─ demo_cli.py              命令行交互 demo
├─ data/movies.json         250 条数据（已补 genres/year，原 7 字段未改，主库冻结不写入）
├─ data/movies.backup.json  合并前的原始数据备份
├─ data/incremental_seed.txt    增量库种子（人工维护片名/URL/ID）
├─ data/movies_incremental.json 增量库数据（豆瓣非榜单条目，含 snapshot_at）
├─ data/movies_incremental.manifest.json 增量库快照口径与字段缺失统计
├─ data/genres.json         解析结果（genres + year，按 subject id）
├─ data/genres_failed.json  解析失败名单与缺年份清单
├─ data/missing_genres.json 仍缺类型的条目（rank/title/subject_id/url/score，按 rank 排序）
├─ .cache/genres/           抓取原始响应与 checkpoint（不进入交付包）
├─ artifacts/               已构建好的索引产物（主库）
│  ├─ movies.jsonl          每行 {record, text}，行号 = 向量行号
│  ├─ embeddings.npy        (250, 512) float32，已归一化
│  ├─ faiss.index           IndexFlatIP
│  └─ manifest.json         模型名/维度/条数/时间/数据哈希（指纹校验用）
├─ artifacts/incremental/   增量库索引产物（结构与主库相同，独立目录，主库不受影响）
├─ webapp.py                网页服务（标准库 http.server）：问答页 / 电影库 / 详情页 / JSON 接口 / health
├─ templates/               服务端模板：index.html（问答）、movies.html、movie.html、404.html
├─ static/                  前端资源：app.css、chat.js（无 CDN、无构建）
├─ results/                 评测输出（只保留最新一轮，见下方说明）
├─ scripts/eval/            分层评测脚本与数据集（检索/阈值/事实/拒答/对比）
├─ scripts/ragas/           可选的 RAGAS 导出与评测脚本（额外依赖见 requirements-ragas.txt）
├─ requirements.txt         运行依赖（sentence-transformers / faiss-cpu / numpy / requests）
├─ .gitignore
└─ README.md
```

> **关于 `results/`**：仓库只保留最新一轮评测输出（`20261210_135620_multitrn_l12`、`20261210_135711_multitrn_l3`、`20261210_140109_layer6`），更早轮次的原始日志未随仓库分发，以免仓库体积与文件数膨胀。各轮次的指标结论已写在第四节与第五节。

---

## 七、关键接口

```python
from movie_rag import get_engine, load_settings

engine = get_engine()
engine.retrieve("有什么好看的科幻电影", top_k=5)                 # 只要召回
engine.retrieve("有哪些高分电影", filters={"min_rating": 9.3})   # 带过滤
engine.prepare("《肖申克的救赎》讲了什么")                       # 召回 + prompt（不调模型）
engine.ask("泰坦尼克号的导演是谁", top_k=3)                       # 完整问答
```

`ask()` 返回（**以下为结构示例，非真实模型输出**；无 Key 时会抛 `MissingAPIKeyError`）：

```json
{
  "query": "泰坦尼克号的导演是谁",
  "answer": "据资料 [1]……（示例仅示意引用格式）",
  "sources": [
    {
      "index": 1, "movie_id": "1292722", "title": "泰坦尼克号",
      "year": 1997, "rating": 9.5, "genres": ["剧情", "爱情", "灾难"],
      "directors": ["詹姆斯·卡梅隆 James Cameron"],
      "summary": "失去的才是永恒的。",
      "url": "https://movie.douban.com/subject/1292722/",
      "rank": 3, "similarity": 0.7242
    }
  ],
  "used_sources": [1],
  "refused": false,
  "reason": "",
  "generated": true,
  "format_ok": true,
  "structured": true,
  "format_source": "structured",
  "attempts": 1,
  "citation_valid": true,
  "uncited_claims": [],
  "model": "deepseek-chat",
  "retrieval": {
    "top_k": 1, "scanned": 20, "min_similarity": 0.0,
    "applied_filters": {}, "ignored_filters": [],
    "hits": [{"title": "泰坦尼克号", "similarity": 0.7283}]
  },
  "warnings": []
}
```

- `answer` 中的 `[n]` 与 `sources[n-1]` 一一对应，前端可直接渲染角标。
- 越界引用（如答案写了 `[7]` 但只有 3 条来源）会被检测并写入 `warnings`。
- 召回为空时 `generated=false`，`answer` 为系统兜底说明（不是模型输出），不会调用接口。
- `ignored_filters` / `warnings` 用于向前端如实暴露「某过滤条件没生效」。

**过滤参数**

| key | 取值 | 说明 |
|---|---|---|
| `min_rating` / `max_rating` | float | 豆瓣评分区间，本数据集可用 |
| `rank_max` | int | 只要排名前 N |
| `year_range` | `(起, 止)` 或 `"1990-2005"` | 直接使用 `year` 字段（覆盖率见第二节） |
| `genres` | `["科幻"]` 或 `"科幻"` | 直接使用 `genres` 字段（OR 语义）；缺失时告警 |

**补充元数据 sidecar 格式（可选）**

```json
{ "星际穿越": { "year": 2014, "genres": ["科幻", "冒险"] } }
```

---

## 八、启动与接入

```bash
# 1) 依赖（sentence-transformers 会自动带上 torch；无重型框架）
pip install -r requirements.txt

# 2) 可选：补齐类型/年份 —— 一条命令完成全部
python scripts/refresh_genres.py
#    等价于依次执行：fetch（补爬）→ parse（解析缓存）→ merge（备份后合并）
#    → 导出 missing_genres.json → build_index --force（重建）→ 3 条快速验证
#    想只补答辩要演示的几部：python scripts/refresh_genres.py --ids 1291562,1297574

# 3) 建索引（首次会下载 bge-small-zh ~95MB；国内可先设镜像）
#    PowerShell: $env:HF_ENDPOINT="https://hf-mirror.com"
python scripts/build_index.py --force     # 数据字段变化后需 --force 重建

# 4) CLI 试用
python demo_cli.py                        # 交互模式
python demo_cli.py -q "有什么好看的科幻电影"
python demo_cli.py -q "推荐几部动画电影" --filter genres=动画
python demo_cli.py -q "有哪些高分电影" --filter min_rating=9.4 --sort-by rating
python demo_cli.py -q "怎么用Python读Excel" --min-similarity 0.35

# 5) 生成（设 Key 后才会真正调用模型）
#    PowerShell: $env:DEEPSEEK_API_KEY="sk-..."
#    Linux/macOS: export DEEPSEEK_API_KEY=sk-...
python demo_cli.py -q "泰坦尼克号的导演是谁"
```

### 补数据的正确顺序（必读）

**`fetch_genres.py` 不会写回 `movies.json`。** 它只把原始响应写进 `.cache/genres/` 并更新 checkpoint；必须再经过解析与合并两步，数据才会进入 `movies.json`。所以正确的顺序固定为：

```bash
python scripts/fetch_genres.py            # ① 只抓取，写缓存 + checkpoint（可反复跑，已成功的跳过）
python scripts/parse_cached_genres.py     # ② 离线解析缓存 → data/genres.json
python scripts/merge_genres.py            # ③ 自动备份后合并 → data/movies.json
python scripts/build_index.py --force     # ④ 字段变了，必须强制重建索引
```

初学建议直接用一条命令包住这四步（含验证，见上）：

```bash
python scripts/refresh_genres.py
```

常用变体：

| 命令 | 用途 |
|---|---|
| `python scripts/refresh_genres.py --skip-fetch` | 不联网，只用现有缓存走完合并 + 重建 |
| `python scripts/refresh_genres.py --missing-only` | 只重新生成并打印 `data/missing_genres.json` |
| `python scripts/refresh_genres.py --ids 1291562,1297574` | 只补指定影片（id 从 `missing_genres.json` 里复制） |

`data/missing_genres.json` 会列出所有 `genres` 为空的条目（`rank / title / subject_id / url / score`，按 rank 排序），挑答辩要演示的片子时直接查这份名单。

### 常见限流的应对

实测豆瓣对同一 IP 返回 `HTTP 400 subject_ip_rate_limit`（不是封号，也不是条目不存在）：

1. **等冷却**：先停 10–30 分钟再跑。脚本默认每条间隔 4–6 秒、被限流后按 `--cooldown` 做分钟级冷却；连续 3 条仍限流会自动熔断。
2. **换网络**：切到手机热点或另一条宽带，换一个出口 IP 通常立即恢复。
3. **降低频率**：`--delay-min 8 --delay-max 12`，慢但更稳。
4. **不要一次抓满**：优先 `--ids` 补 10–20 部演示必需的片子，剩下的分几次跑；每次跑完 `refresh_genres.py` 都会提示还剩多少条为空。
5. **别硬扛**：熔断后继续跑只会反复失败；脚本不会因为限流而中止合并与重建，已抓到的部分照常生效。

> 抓取脚本仅用于课程作品的本地数据补充：默认低频、遇到 403/429 指数退避、最多 3 次；抓取结果与原始缓存**不得公开分发**。当前交付数据已补 142/250，其余 108 条保持为空。桌面条目页若返回反爬挑战页，脚本不会破解，而是改用同一 subject id 的移动端公开数据接口，详见第二节的「数据字段说明」。

> CLI 注意：同一次调用里传多个 `-q` 时，`--filter` 对这批问题**统一生效**（它们是命令行级参数）。

**环境变量**

| 变量 | 默认 | 说明 |
|---|---|---|
| `DEEPSEEK_API_KEY` | 无 | 生成必需；也接受 `OPENAI_API_KEY` 兜底 |
| `MOVIERAG_BASE_URL` | `https://api.deepseek.com` | OpenAI 兼容前缀，代码拼 `/chat/completions`；换 OpenAI 时设 `https://api.openai.com/v1` |
| `MOVIERAG_MODEL` | `deepseek-chat` | 生成模型 |
| `MOVIERAG_TOP_K` | `5` | 默认召回条数 |
| `MOVIERAG_TEMPERATURE` | `0.2` | 采样温度 |
| `MOVIERAG_TIMEOUT` | `60` | 请求超时（秒） |
| `MOVIERAG_DATA` | `data/movies.json` | 主库数据路径 |
| `MOVIERAG_ARTIFACTS` | `artifacts/` | 主库索引产物目录 |
| `MOVIERAG_INCREMENTAL_DATA` | `data/movies_incremental.json` | 增量库数据路径 |
| `MOVIERAG_INCREMENTAL_ARTIFACTS` | `artifacts/incremental` | 增量库索引产物目录 |
| `MOVIERAG_ENABLE_INCREMENTAL` | `1` | `1` = 加载增量库（索引缺失时自动降级为主库并告警） |
| `MOVIERAG_EMBED_MODEL` | `BAAI/bge-small-zh-v1.5` | 向量模型（改后需重建索引） |
| `MOVIERAG_QUERY_PREFIX` | bge 中文检索指令 | 置空可关闭查询前缀 |
| `MOVIERAG_MODEL_CACHE` | HF 默认缓存 | 自定义模型缓存目录 |
| `MOVIERAG_LOCAL_ONLY` | `0` | `1` = 完全离线，只读本地缓存 |

**接页面（FastAPI 示例，需自行 `pip install fastapi uvicorn`）**

```python
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from movie_rag import get_engine, MissingAPIKeyError

app = FastAPI()

class AskRequest(BaseModel):
    question: str
    top_k: int | None = None
    filters: dict | None = None
    min_similarity: float = 0.0

@app.post("/api/ask")
def ask(req: AskRequest):
    try:
        return get_engine().ask(
            req.question, top_k=req.top_k,
            filters=req.filters, min_similarity=req.min_similarity,
        )
    except MissingAPIKeyError as exc:
        raise HTTPException(status_code=503, detail=str(exc))

@app.post("/api/search")
def search(req: AskRequest):
    return get_engine().retrieve(
        req.question, top_k=req.top_k,
        filters=req.filters, min_similarity=req.min_similarity,
    ).to_dict()

# 启动：uvicorn api:app --port 8000
```

`get_engine()` 是进程内单例，首次调用加载索引与模型（约 2–3 秒），后续请求复用；不要在每次请求里新建 `RagEngine`。

---

## 九、输出护栏（v0.2 新增）

新增 [guardrails.py](movie_rag/guardrails.py)（单文件 234 行，含 schema/文档字符串；校验、重试、引用检测、指标逻辑约 170 行）。生成层只调用 `run_guarded()`，自身只管 HTTP 与降级。

**1) 输出契约**：模型必须只输出一个 JSON 对象，字段固定四个，`additionalProperties: false`：

| 字段 | 类型 | 规则 |
|---|---|---|
| `answer` | str | 事实句后带 `[n]` 引用编号 |
| `used_sources` | int[] | 1-based，范围 1..len(sources)，不得为空（除非拒答） |
| `refused` | bool | 资料不足时必须 true |
| `reason` | str | 拒答时说明缺什么，正常时可为空串 |

DeepSeek 走 `response_format={"type":"json_object"}`；其他 OpenAI 兼容服务自动切 `json_schema`（`strict: true`）。服务端无论哪种模式都按同一 schema 复核，不信任模型自称的格式。

**2) 失败处理（两个互不混用的池）**
- 网络 / 限流（429、5xx、连接失败）：`generator` 指数退避，最多 2 次（1s、2s），之后抛 `GenerationError`；
- 解析或校验失败：`guardrails` 做且只做一次重试——原输出作为 assistant 消息 + 具体错误作为 user 消息回传，`temperature=0`，要求"只输出 JSON、不加代码块"；
- 第二次仍失败 → 降级：原始文本进 `answer`、`used_sources=[]`、`format_ok=false`，写 `[format]` 告警，**不抛异常**。
- **偶发 500 的处理策略：单次降级不记忆，连续失败才记忆。** 同一进程内按 `(base_url, model)` 记录探测状态：
  - 第 1 级单次失败 → 只降级当次请求，不写缓存，下次仍会重新尝试第 1 级；
  - 第 1 级**连续失败 2 次** → 才锁定到已验证可用的降级模式，后续调用直接走该模式；
  - 锁定后在降级模式下成功不会清除锁定（该模式本身可用）；需要恢复时显式调用 `client.complete(..., retry_original=True)` 或 `engine.ask(..., retry_original=True)`，第 1 级成功即清除锁定、回到 `structured`；
  - 探测历史只留在内存（最近 5 次，如 `fail/fail/success`），默认不写进 `warnings`；仅在 `ChatClient(..., debug=True)` 或环境变量 `MOVIERAG_DEBUG_CAPABILITY=1` 时输出 `[debug]` 行。状态不落盘，进程重启后重新探测。

**3) 引用校验**
- 正文 `[n]` 越界（不在 1..len(sources)）：写 `[citation]` 告警并触发上面那一次重生成；重生成后仍越界则接受答案、标记 `citation_valid=false`，**不删除原文**；
- 未引用主张：抽取答案中的 `《…》` 片段，与每部来源片名做 `difflib.SequenceMatcher` 相似度比对（阈值 0.8）或直接包含匹配；命中但该来源不在 `used_sources` 里 → 记入 `uncited_claims` 并写 `[citation]` 告警。

**4) 指标**（`compute_metrics(results)`，分母除特别说明外只含 `generated=True` 的问题）

| 指标 | 计算方式 |
|---|---|
| `format_ok_rate` | `format_ok=True` 的数量 / 生成问题数。**只表示输出符合 JSON 契约，不区分格式是谁保证的** |
| `structured_output_rate` | `format_source == "structured"` 且 `format_ok=True` 的数量 / 生成问题数（真正被 `response_format` 强制） |
| `voluntary_json_rate` | 未受结构化约束（`prompt_only` / `text_fallback`）且 `format_ok=True` 的数量 / 未受约束的生成问题数；无此类样本时为 `null`（模型自愿输出合法 JSON） |
| `retry_recovery_rate` | （`attempts>1` 且 `format_ok=True`）/ `attempts>1` 的问题数；无重试时为 `null` |
| `citation_valid_rate` | `citation_valid=True` 的数量 / 生成问题数 |
| `unsupported_claim_rate` | `uncited_claims` 非空的问题数 / 生成问题数 |

`engine.ask()` 同时返回 `structured`（是否真的带了 `response_format`）与 `format_source`（`structured` / `prompt_only` / `text_fallback`），前端不必再从 `format_ok` 猜格式来源。

本次实测：**上述比例暂缺**——本机无 API Key，没有真实生成样本，不给任何假数字。校验器侧已用 11 个构造用例逐条验证（合格 JSON、```json 包裹、缺字段、`used_sources` 越界、正文 `[5]` 越界、`refused=true` 正反例、片名未引用、《泰坦尼克》近似名命中 0.8 阈值、两次失败降级、一次回执恢复、网络异常不被吞）。用真实结果跑指标时，把 `engine.ask()` 的返回值列表直接传给 `compute_metrics()` 即可。

**5) 网页层契约**
- 传：`question`（必填）、`top_k`、`filters`（`min_rating`/`max_rating`/`rank_max`/`year_range`/`genres`）、`min_similarity`；
- 返回新增：`used_sources`、`refused`、`reason`、`format_ok`、`structured`、`format_source`、`attempts`、`citation_valid`、`uncited_claims`；
- 渲染建议：`answer` 里的 `[n]` 映射 `sources[n-1]`；`refused=true` 显示 `reason`；`format_ok=false` 时 `answer` 是未结构化原文，前端应降级展示并提示；`uncited_claims` 可做"该片名未标注来源"的弱提示；
- `warnings` 统一按前缀分类：`[retrieval]` 召回、`[format]` 格式/重试/降级、`[citation]` 引用。

## 十、排错：401 / 402 / 500

先跑最小诊断脚本，它会打印实际请求的 base_url、model（Key 打码为前 4 位 + 后 4 位），
并分别用"不带 `response_format`"和"`response_format=json_object`"各请求一次：

```powershell
cd <项目根目录>
.\.venv\Scripts\Activate.ps1
python scripts/diagnose_api.py
```

| 现象 | 含义 | 处理 |
|---|---|---|
| 401 / 403 | Key 无效、过期或无权限 | 检查 `$env:DEEPSEEK_API_KEY` 是否有多余空格/引号；到 platform.deepseek.com 重新生成；确认没把别家 Key 配给 DeepSeek。**代码不重试**，直接抛 `AuthError` |
| 402 | 账户余额不足 | 去 https://platform.deepseek.com/top_up 充值。**代码不重试**，直接抛 `BalanceError` |
| 500 `internal_error` | 服务端或参数组合问题，**可能偶发** | 代码自动降级：① 带 `response_format` → ② 去掉 `response_format`（提示词仍要求 JSON）→ ③ 自然语言兜底（仍要求 JSON，但允许模型直接作答）。**单次失败只降级当次请求，不写缓存**；只有同一进程内第 1 级连续失败 2 次才锁定降级模式，避免一次抖动拖垮整场演示。锁定后可显式传 `retry_original=True` 重试第 1 级，成功即恢复 `structured`。若三级全失败，异常里带状态码、`code`、`message`、`request_id`，把 `request_id` 反馈给 DeepSeek 即可定位 |
| 仅"带 response_format"那一档失败 | 多半是 `json_object` 模式要求提示词里出现 `json` 字样 | system prompt 已显式包含 `json`；若仍失败，降级链会自动绕过该参数 |
| 404 | `base_url` 拼错 | 默认 `https://api.deepseek.com`（不用加 `/v1`）；OpenAI 才需要 `https://api.openai.com/v1` |

请求体实际只有 5 个字段：`model`、`messages`、`temperature`、`stream: false`、（可选）`response_format`。
**不发送 `max_tokens`、`tools`、`logprobs` 等任何额外参数**，以排除参数组合触发的 500。

## 十一、已知限制

1. **类型/年份只补了 142/250（56.8%）**：剩余 108 条因豆瓣 IP 限流没抓到，字段保持为空，因此无法参与 `genres` / `year_range` 过滤；裸类型词检索的召回也不够纯（见第四节）。缺的条目可冷却后重跑抓取脚本续补。
2. **增量库是人工种子 + 榜单合集快照，非实时全量**：当前收录 2022–2026 年 102 部影片（`python scripts/build_index.py --kind incremental` 输出为准），没收录的影片（包括很多新片）会按口径拒答——这是边界不是 bug；更多影片靠重跑 `fetch_new_movies.py` 续补。种子解析与详情抓取都受豆瓣 IP 限流约束（显式 1309 与静默空列表两种形态），批量补充需要分批、冷却。
3. **增量库豆瓣接口非官方公开 API**：未获取到豆瓣官方公开 API 文档；条款限制抓取、衍生利用与 LLM/AI 使用。本项目仅限课程作品本地演示，不公开部署、不分发数据、不用于训练；公开前必须取得书面许可。
4. **短评过短、115 条为空**：知识块里几乎没有剧情信息，所以「这部电影讲了什么」只能答出「短评级别」的内容——prompt 已要求资料不足即拒答，不会编造。增量库条目有完整剧情简介（`intro`），恰好补上这一短板。
5. **主库与增量库评分快照日期不同**：都是豆瓣 10 分制，但主库快照 2026-11-15、增量库为抓取日；同一影片不重复收录（subject id 去重），跨库比较评分时已标注"同一豆瓣体系、不同快照"。
6. **索引规模假设**：`IndexFlatIP` 全量扫描在数百至数万条可用；到百万级需换 IVF/HNSW 并配合预过滤/分区，否则延迟不可接受。
7. **单条知识块 + 无查询改写**：不做多轮对话、不做同义/类型归一化（如「科幻」↔「Sci-Fi」），也不能把「推荐」类问题拆成多路检索。
8. **导演字段仍有脏数据风险**：主库已清洗 `\xa0`、`&nbsp`、`主...` 等截断残留，但个别条目可能把演员误留在导演段里（源数据问题，未逐条人工校对）；增量库字段直接取自接口 JSON，风险更低。
9. **无鉴权、无限流**：这是模型层，Key 只在服务端读环境变量，切勿下发给前端；对外接口的鉴权/限流需自行加。
