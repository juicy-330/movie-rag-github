(function () {
  "use strict";

  var form = document.getElementById("ask-form");
  var input = document.getElementById("q");
  var button = document.getElementById("ask-btn");
  var statusEl = document.getElementById("status");
  var result = document.getElementById("result");
  var notices = document.getElementById("notices");
  var answerPanel = document.getElementById("answer-panel");
  var answerEl = document.getElementById("answer");
  var refusalPanel = document.getElementById("refusal-panel");
  var refusalReason = document.getElementById("refusal-reason");
  var refusalAnswer = document.getElementById("refusal-answer");
  var sourcesEl = document.getElementById("sources");
  var metaEl = document.getElementById("meta");
  var sessionInfo = document.getElementById("session-info");
  var SESSION_KEY = "movie_rag_session_id";

  function getSessionId() {
    var sid = "";
    try { sid = window.localStorage.getItem(SESSION_KEY) || ""; } catch (e) { sid = ""; }
    if (!sid) {
      sid = (window.crypto && window.crypto.randomUUID)
        ? window.crypto.randomUUID()
        : "s-" + Date.now() + "-" + Math.random().toString(36).slice(2, 10);
      try { window.localStorage.setItem(SESSION_KEY, sid); } catch (e) { /* 隐私模式下忽略 */ }
    }
    return sid;
  }

  function resetSession() {
    try { window.localStorage.removeItem(SESSION_KEY); } catch (e) { /* 忽略 */ }
    updateSessionBadge({ turns: 0, history_used: 0 });
  }

  function updateSessionBadge(session) {
    if (!sessionInfo) { return; }
    var turns = (session && typeof session.turns === "number") ? session.turns : 0;
    var used = (session && typeof session.history_used === "number") ? session.history_used : 0;
    sessionInfo.textContent = turns > 0
      ? "连续对话中 · 已积累 " + turns + " 轮上下文（改写使用最近 " + Math.max(used, 0) + " 轮）"
      : "新会话 · 提问后自动积累上下文，可连续追问（如“那它的导演还拍过什么”）";
  }

  function esc(value) {
    return String(value == null ? "" : value)
      .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
  }

  function srcHref(s) {
    if (s.is_top250 !== false && s.rank) { return "/movie/" + Number(s.rank); }
    if (s.source_id) { return "/movie/douban/" + s.source_id; }
    return "#";
  }

  function citationText(text, sources) {
    var byIndex = {};
    (sources || []).forEach(function (s) { byIndex[String(s.index)] = s; });
    return esc(text).replace(/\[(\d{1,2})\]/g, function (whole, num) {
      var src = byIndex[num];
      if (!src) { return whole; }
      return '<a href="' + srcHref(src) + '" title="' + esc(src.title) + '">[' + num + "]</a>";
    });
  }

  function sourceBadge(s) {
    if (s.is_top250 === false) {
      return '<span class="badge src inc">豆瓣条目（非Top250）</span>';
    }
    if (s.rank) {
      return '<span class="badge src">豆瓣Top250 第' + Number(s.rank) + "名</span>";
    }
    return "";
  }

  function renderSources(sources, used) {
    var usedSet = {};
    (used || []).forEach(function (i) { usedSet[String(i)] = true; });
    if (!sources || !sources.length) {
      sourcesEl.innerHTML = '<li class="empty">本次没有召回任何资料。</li>';
      return;
    }
    sourcesEl.innerHTML = sources.map(function (s) {
      var idx = String(s.index);
      var directors = (s.directors || []).join("、") || "源数据无导演";
      var rating = (s.rating == null) ? "源数据无评分" : Number(s.rating).toFixed(1);
      var cited = usedSet[idx];
      var badge = cited
        ? '<span class="badge cited">已引用</span>'
        : '<span class="badge">未引用</span>';
      return '<li><span class="sid">[' + esc(idx) + "]</span>" +
        '<div class="src-main"><a href="' + srcHref(s) + '">' + esc(s.title) + "</a> " +
        sourceBadge(s) + " " + badge +
        '<div class="src-meta">相似度 ' + Number(s.similarity || 0).toFixed(4) +
        " · 评分 " + esc(rating) + " · 导演 " + esc(directors) + "</div></div></li>";
    }).join("");
  }

  function addNotice(text, kind) {
    var div = document.createElement("div");
    div.className = "notice" + (kind ? " " + kind : "");
    div.textContent = text;
    notices.appendChild(div);
  }

  function reset() {
    notices.innerHTML = "";
    answerEl.textContent = "";
    refusalReason.textContent = "";
    refusalAnswer.textContent = "";
    refusalPanel.hidden = true;
    answerPanel.hidden = false;
    sourcesEl.innerHTML = "";
    metaEl.textContent = "";
  }

  function render(data) {
    reset();
    result.hidden = false;

    if (data.error) { addNotice(data.error); }
    if (data.no_key) {
      addNotice("未配置 DEEPSEEK_API_KEY：已在生成环节停下，下面是真实的召回结果；配置 Key 后重新提问即可获得答案。", "info");
    }
    if (data.generated && data.format_ok === false) {
      addNotice("本次回答未通过结构化校验（format_source: " + (data.format_source || "未知") +
        "），下面是模型返回的原始文本，可能与常规结果不一致。");
    }
    if (data.citation_valid === false) {
      addNotice("答案中的引用编号与召回资料不完全对应，请以下方资料列表为准。");
    }
    if (data.clarify) {
      addNotice("连续对话：问题里有指代但上下文中无法确定对象，系统反问澄清而不猜测。", "info");
    }
    if (data.retrieval && data.retrieval.rewritten_query &&
        data.retrieval.rewritten_query !== data.query) {
      addNotice("连续对话：已把追问改写为独立查询「" + data.retrieval.rewritten_query + "」。", "info");
    }
    if (data.generated && data.structured === false && data.format_ok !== false) {
      addNotice("本次调用没有使用 response_format，输出由提示词约束（format_source: " +
        (data.format_source || "prompt_only") + "）。", "info");
    }

    if (data.refused) {
      answerPanel.hidden = true;
      refusalPanel.hidden = false;
      refusalReason.textContent = data.reason || "资料中没有可回答该问题的信息。";
      refusalAnswer.innerHTML = data.answer ? citationText(data.answer, data.sources) : "";
    } else if (data.no_key) {
      answerPanel.hidden = true;  // 无 Key 时没有生成环节，不显示空答案框
    } else if (data.answer) {
      answerEl.innerHTML = citationText(data.answer, data.sources);
    } else {
      answerEl.textContent = "（本次没有生成答案）";
    }

    renderSources(data.sources, data.used_sources);

    var bits = [];
    if (data.model) { bits.push("模型 " + data.model); }
    if (data.format_source) { bits.push("输出模式 " + data.format_source); }
    if (typeof data.attempts === "number") { bits.push("生成调用 " + data.attempts + " 次"); }
    if (data.retrieval && data.retrieval.route && data.retrieval.route.length) {
      bits.push("路由 " + data.retrieval.route.join("+"));
    }
    if (data.retrieval && typeof data.retrieval.top_k === "number") {
      bits.push("召回 " + data.retrieval.top_k + " 条");
    }
    if (data.retrieval && typeof data.retrieval.scanned === "number") {
      bits.push("扫描 " + data.retrieval.scanned + " 条");
    }
    if (data.session && typeof data.session.turns === "number") {
      updateSessionBadge(data.session);
      bits.push("会话第 " + data.session.turns + " 轮");
    }
    metaEl.textContent = bits.join(" · ");
  }

  form.addEventListener("submit", function (event) {
    event.preventDefault();
    var question = input.value.trim();
    if (!question) { return; }
    button.disabled = true;
    statusEl.textContent = "检索并生成中……";
    notices.innerHTML = "";
    result.hidden = false;

    fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: question, session_id: getSessionId() })
    }).then(function (resp) {
      return resp.json().then(function (data) { return { ok: resp.ok, data: data }; });
    }).then(function (out) {
      if (!out.ok && !out.data.sources) {
        throw new Error(out.data.error || "请求失败");
      }
      render(out.data);
      statusEl.textContent = "已完成";
    }).catch(function (err) {
      reset();
      addNotice("请求失败：" + err.message);
      statusEl.textContent = "请求失败";
    }).then(function () {
      button.disabled = false;
    });
  });

  document.getElementById("examples").addEventListener("click", function (event) {
    var btn = event.target.closest("button[data-q]");
    if (!btn) { return; }
    input.value = btn.getAttribute("data-q");
    input.focus();
  });

  var sessionReset = document.getElementById("session-reset");
  if (sessionReset) {
    sessionReset.addEventListener("click", function () {
      resetSession();
      addNotice("已开启新会话，上下文已清空。", "info");
    });
  }

  updateSessionBadge(null);

  input.addEventListener("keydown", function (event) {
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
      form.requestSubmit();
    }
  });
})();
