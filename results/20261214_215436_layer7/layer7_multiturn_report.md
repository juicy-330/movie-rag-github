# 第 7 层：多轮追问评测报告

- 执行时间：2026-12-14T21:55:13+08:00　模型：deepseek-chat
- 规模：16 个会话 / 30 轮

## 总分

| 指标 | 结果 |
|---|---|
| 场景全通过率 | 100.00% |
| 单轮通过率 | 100.00% |
| 指代改写正确率 | 100.00%（n=14） |
| 答案正确率 | 100.00%（n=21） |
| 引用影片正确率 | 100.00%（n=21） |
| 澄清/拒答正确率 | 100.00%（澄清 n=2，拒答 n=2） |
| 单轮耗时 | 均值 1248ms，中位 714ms，P95 5642ms |

## 分类

| 类别 | 轮数 | 单轮通过率 | 改写 | 答案 | 引用 |
|---|---|---|---|---|---|
| bare_pronoun_new_session | 2 | 100.00% | — | — | — |
| compare_followup | 6 | 100.00% | 100.00% | 100.00% | 100.00% |
| oos_after_multiturn | 4 | 100.00% | 100.00% | 100.00% | 100.00% |
| pronoun_resolution | 6 | 100.00% | 100.00% | 100.00% | 100.00% |
| switch_film | 6 | 100.00% | 100.00% | 100.00% | 100.00% |
| topic_switch | 6 | 100.00% | 100.00% | 100.00% | 100.00% |

## 逐条结果

| qid | 轮 | 类别 | 改写 | 答案 | 引用 | 澄清 | 拒答 | 通过 | 耗时 |
|---|---|---|---|---|---|---|---|---|---|
| mt-001 | 1/2 | pronoun_resolution | — | ✔ | ✔ | — | — | ✔ | 13.4s |
| mt-001 | 2/2 | pronoun_resolution | ✔ | ✔ | ✔ | — | — | ✔ | 0.8s |
| mt-002 | 1/2 | pronoun_resolution | — | ✔ | ✔ | — | — | ✔ | 0.5s |
| mt-002 | 2/2 | pronoun_resolution | ✔ | ✔ | ✔ | — | — | ✔ | 0.7s |
| mt-003 | 1/2 | pronoun_resolution | — | ✔ | ✔ | — | — | ✔ | 0.6s |
| mt-003 | 2/2 | pronoun_resolution | ✔ | ✔ | ✔ | — | — | ✔ | 0.9s |
| mt-004 | 1/2 | switch_film | — | — | — | — | — | ✔ | 0.7s |
| mt-004 | 2/2 | switch_film | ✔ | ✔ | ✔ | — | — | ✔ | 0.7s |
| mt-005 | 1/2 | switch_film | — | ✔ | ✔ | — | — | ✔ | 0.4s |
| mt-005 | 2/2 | switch_film | ✔ | ✔ | ✔ | — | — | ✔ | 1.2s |
| mt-006 | 1/2 | switch_film | — | — | — | — | — | ✔ | 1.3s |
| mt-006 | 2/2 | switch_film | ✔ | ✔ | ✔ | — | — | ✔ | 0.7s |
| mt-007 | 1/1 | bare_pronoun_new_session | — | — | — | ✔ | — | ✔ | 0.0s |
| mt-008 | 1/1 | bare_pronoun_new_session | — | — | — | ✔ | — | ✔ | 0.0s |
| mt-009 | 1/2 | topic_switch | — | ✔ | ✔ | — | — | ✔ | 0.5s |
| mt-009 | 2/2 | topic_switch | ✔ | ✔ | ✔ | — | — | ✔ | 0.7s |
| mt-010 | 1/2 | topic_switch | — | ✔ | ✔ | — | — | ✔ | 0.3s |
| mt-010 | 2/2 | topic_switch | ✔ | ✔ | ✔ | — | — | ✔ | 0.8s |
| mt-011 | 1/2 | topic_switch | — | ✔ | ✔ | — | — | ✔ | 0.4s |
| mt-011 | 2/2 | topic_switch | ✔ | ✔ | ✔ | — | — | ✔ | 0.7s |
| mt-012 | 1/2 | compare_followup | — | — | — | — | — | ✔ | 0.5s |
| mt-012 | 2/2 | compare_followup | ✔ | ✔ | ✔ | — | — | ✔ | 0.9s |
| mt-013 | 1/2 | compare_followup | — | — | — | — | — | ✔ | 5.6s |
| mt-013 | 2/2 | compare_followup | ✔ | ✔ | ✔ | — | — | ✔ | 0.9s |
| mt-014 | 1/2 | compare_followup | — | — | — | — | — | ✔ | 0.5s |
| mt-014 | 2/2 | compare_followup | ✔ | ✔ | ✔ | — | — | ✔ | 1.0s |
| mt-015 | 1/2 | oos_after_multiturn | — | ✔ | ✔ | — | — | ✔ | 0.5s |
| mt-015 | 2/2 | oos_after_multiturn | ✔ | — | — | — | ✔ | ✔ | 0.9s |
| mt-016 | 1/2 | oos_after_multiturn | — | ✔ | ✔ | — | — | ✔ | 0.4s |
| mt-016 | 2/2 | oos_after_multiturn | ✔ | — | — | — | ✔ | ✔ | 0.8s |

## 失败轮次（真实返回片段）

无。