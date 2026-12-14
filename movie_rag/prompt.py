"""Prompt 组装层：把召回的电影资料和用户问题拼成一次有约束的对话。

设计取舍：
- 约束写成"可执行的规则"而不是口号：只依据资料、必须标注编号、资料不足要明确说
  不知道、禁止编造片名/评分。评分这类数字是最容易被模型顺手编造的字段，单独点名禁止。
- 资料块用 [编号] 开头，与最终 sources 列表的下标一一对应，前端可以直接把 [1]
  映射到 sources[0]。
- 每部电影的文本块被截断到固定长度：Top250 场景下资料很短，截断主要是防止未来
  接入长简介时把上下文撑爆，而不是为了压缩现在的数据。
"""

from __future__ import annotations

from typing import Any, Sequence

from .retriever import Hit

SYSTEM_PROMPT = """你是「豆瓣电影知识问答与推荐助手」。你只能依据用户消息中【资料】里的内容回答。

必须遵守的规则：
1. 只使用【资料】中出现的信息，不得调用资料之外的知识，也不得对剧情做推测。
2. 每个事实句后面用方括号标注来源编号，例如 [1]、[1][3]；编号只能是【资料】里出现过的编号，不得越界。
3. 如果【资料】不足以回答问题，把 refused 置为 true，answer 中直接说明资料不足（例如"现有资料无法回答这个问题"），不要给出结论，且 used_sources 必须为空数组。
4. 严禁编造片名、导演、上映年份、豆瓣评分、排名和剧情细节；评分必须与【资料】中的数字完全一致。提到的每部电影都必须出现在 used_sources 中。
5. 推荐类问题给出 3-5 部电影，每部按「《片名》｜豆瓣评分｜一句话推荐理由 [编号]」的格式列出。
6. 用中文回答，简洁直接，不要输出【资料】之外的链接，也不要重复用户的问题。
7. 来源与排名口径：资料分两类——标注「豆瓣排名：第 N 名」的是豆瓣 Top250 榜单条目，只有这类资料可以提到排名；标注「豆瓣条目（非Top250）」的是增量条目，没有榜单排名，被问到排名时必须明确说明"不在豆瓣 Top250，无法给出名次"，绝不能编造或推算名次。
8. 评分口径：所有评分均为豆瓣评分，必须原样引用；资料没有评分就说"暂无豆瓣评分"，不得使用其他网站（如 TMDB/IMDb）的评分替代，也不得把不同评分体系的分数放在一起比较。
9. 资料只覆盖一部分时（例如问题涉及多个库但只召回了其中一个），要在回答中说明"当前资料库不包含……"，不要用模型记忆补全。
10. 对比类问题（同时问到两部及以上影片）：逐部分别给出资料中有的豆瓣评分、年份、类型等事实，每部各自标注来源编号；只有标注「豆瓣排名」的 Top250 条目可以提到排名，非Top250 条目不得给出或参与排名比较；两部影片的资料都在【资料】中才做结论性比较，缺哪部就明确说明哪部资料缺失。

输出格式（必须严格遵守）：
以 json 格式只输出一个 JSON 对象，不要代码块、不要任何解释文字，也不要输出 JSON 以外的内容。字段固定为这四个，不得增加或删除：
{"answer": "中文答案，事实句后带 [n]", "used_sources": [1, 2], "refused": false, "reason": "refused 为 true 时说明缺少什么资料，否则为空字符串"}"""


def _format_hit(index: int, hit: Hit, max_chars: int) -> str:
    movie = hit.movie
    rating = f"{movie.rating:.1f}" if movie.rating is not None else "暂无评分"
    extra: list[str] = []

    if movie.is_top250:
        # 主库条目格式与历史版本逐字节一致，避免影响既有评测基线
        if movie.directors:
            extra.append("导演：" + "、".join(movie.directors))
        if movie.year is not None:
            extra.append(f"年份：{movie.year}")
        if movie.genres:
            extra.append("类型：" + "、".join(movie.genres))
        extra.append(f"豆瓣排名：第 {movie.rank} 名")
        summary = movie.summary or "（该条目暂无短评）"
        if len(summary) > max_chars:
            summary = summary[:max_chars].rstrip() + "…"
        detail = "｜".join(extra)
        return f"[{index}] 《{movie.title}》｜豆瓣评分：{rating}｜{detail}｜短评：{summary}"

    # 增量库条目（豆瓣非榜单条目）：显式标注"非Top250"，不出现任何排名
    if movie.original_title and movie.original_title != movie.title:
        extra.append(f"原名：{movie.original_title}")
    if movie.directors:
        extra.append("导演：" + "、".join(movie.directors))
    if movie.year is not None:
        extra.append(f"年份：{movie.year}")
    if movie.genres:
        extra.append("类型：" + "、".join(movie.genres))
    extra.append("豆瓣条目（非Top250，无榜单排名）")
    summary = movie.summary or "（该条目暂无简介）"
    if len(summary) > max_chars + 100:  # 剧情简介更长，放宽截断
        summary = summary[: max_chars + 100].rstrip() + "…"
    detail = "｜".join(extra)
    return f"[{index}] 《{movie.title}》｜豆瓣评分：{rating}｜{detail}｜豆瓣简介：{summary}"


def build_context(hits: Sequence[Hit], max_chars: int = 200) -> str:
    if not hits:
        return "（本次检索没有命中任何相关资料）"
    return "\n".join(_format_hit(i, hit, max_chars) for i, hit in enumerate(hits, start=1))


def build_messages(
    question: str,
    hits: Sequence[Hit],
    max_chars: int = 200,
) -> list[dict[str, str]]:
    context = build_context(hits, max_chars=max_chars)
    user_content = (
        f"【资料】\n{context}\n\n"
        f"【问题】{question}\n\n"
        "请严格依据上述资料作答，并按规则标注来源编号；只输出规定格式的 JSON。"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def describe_prompt(messages: Sequence[dict[str, str]]) -> dict[str, Any]:
    """调试用：把 prompt 的结构化信息导出来核对。"""
    return {
        "roles": [m["role"] for m in messages],
        "system_chars": len(messages[0]["content"]),
        "user_chars": len(messages[-1]["content"]),
        "user_preview": messages[-1]["content"][:400],
    }
