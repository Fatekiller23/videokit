# 字幕体检与重对齐

`videokit srt-check` 检查一份已有 SRT 是否对得上音频，并可以另写一份修正时间的字幕。它不改文本。文本错了，先修文本，再跑它。

## 什么时候用

- 播放器里字幕整体偏早或偏晚。
- 连续讲话段越到后面偏得越多。
- 某一段字幕卡在重复词上，人已经往下讲了。
- 想在上传前确认一份字幕没有结构性毛病。

## 用法

```powershell
videokit srt-check "D:\videos\talk.mp4" "D:\videos\talk.srt"
videokit srt-check "D:\videos\talk.mp4" "D:\videos\talk.srt" --fix "D:\videos\talk.fixed.srt"
videokit srt-check "D:\videos\talk.mp4" "D:\videos\talk.srt" --asr words.json
```

参数。

| 参数 | 作用 |
| --- | --- |
| `--asr words.json` | 复用已有的词级 ASR。省略时现场转写，并缓存到字幕旁边。 |
| `--out 目录` | 报告落点。默认落在字幕旁边。 |
| `--fix 文件.srt` | 另写一份修正时间的字幕。 |
| `--repeats null` | 可疑重复段留空，`--fix` 时跳过。默认。 |
| `--repeats interpolate` | 可疑重复段按前后邻居插值。 |
| `--model large-v3` | Whisper 模型。 |
| `--device auto` | `auto`、`cuda` 或 `cpu`。 |
| `--summary` | 只打印五行 ASCII 摘要，给 Agent 读。 |
| `--force` | 忽略 ASR 缓存，重新转写。 |

## 报告

报告写到 `<字幕名>.check.json`。摘要字段如下。

| 字段 | 含义 |
| --- | --- |
| `cue_count` | 字幕条数 |
| `word_count` | 词级 ASR 的词数 |
| `matched` | 找到音频证据的条数 |
| `unmatched` | 找不到音频证据的条数 |
| `duplicate_runs` | 连续相同文本的段 |
| `fixed_grid_runs` | 连续精确 1 秒且首尾相接的段 |
| `offset_gt_1s` | 起点偏移超过 1 秒的条数 |
| `max_offset` | 最大偏移，秒 |
| `verdict` | `pass` 或 `fail` |

每条字幕还有 `predicted_start`、`predicted_end`、`source`、`flags`、`match_ratio` 和 `offset`。

## Agent 摘要

`--summary` 只打印五行，全部是 ASCII，适合 Agent 直接读。

```
verdict=fail
fixed_grids=10 offsets_gt_1s=93 max_offset=10.68
duplicate_runs=4
unmatched=67 asr_word_loops=4
next_action=retranscribe_then_recheck
```

`next_action` 的取值。

| 值 | 下一步 |
| --- | --- |
| `deliver` | 交付 |
| `retime_then_recheck` | 用 `--fix` 重排时间，再检查 |
| `retranscribe_then_recheck` | 重转写重复段，再检查 |
| `review_repeats_then_recheck` | 看音频证据，确认真实重复后记例外，否则重转写 |
| `fix_text_then_recheck` | 修文本，不要只改时间 |
| `review_then_recheck` | 人工看报告 |

完整报告仍在 `<字幕名>.check.json`。

## 判定

`pass` 需要同时满足四条。

1. 没有重复段。
2. 没有精确 1 秒段。
3. 没有偏移超过 1 秒的条目。
4. 每条字幕都能找到音频证据。

任何一条不满足，退出码为 1。

## 怎么对齐

数据形状是一条字幕对应一段词。

1. 把字幕文本和 ASR 词都切成小写 token。
2. 先隔离连续相同文本的段。这些段不进入对齐，避免重复幻觉把后面的时间轴一起拉偏。
3. 用全局单调 DP 对齐剩下的 token 和 ASR 词。匹配得分 3，错配 -5，空位 -2。
4. 每条字幕的起点和终点取它匹配到的第一和最后一个词。
5. 没有匹配的字幕按前后邻居插值。
6. 最后做一遍单调化，保证不重叠，每条至少 0.3 秒。

DP 矩阵用 int32。int16 在约 16000 个 token 以上会静默溢出，约等于 100 分钟语音。

## 实测

Vol1，27 分钟，623 条原始字幕。

- 原始字幕：556 条匹配，67 条未匹配，4 段重复，10 段精确 1 秒，93 条偏移超过 1 秒，最大 10.68 秒。
- 修复后字幕：610 条，592 条匹配，18 条未匹配，3 段重复（保留的 `The Voxel.` 和 `Bang.`），0 段精确 1 秒，3 条偏移超过 1 秒，最大 5.14 秒。

5:11 那条 `So you guys got the basic idea.` 旧时间是 5:10.76，实际是 5:12.4。

## 限制

- 词级 ASR 自己也会错。重复音附近，`back in` 可能被放到 497.3 秒，实际在 502.5 秒。检查器会报出来，但不会替你判断哪边对。
- `--fix` 只改时间，不改文本。重复幻觉产生的文本要靠重新转写。
- 默认的 `--repeats null` 会让可疑段从修正字幕里消失。要保留完整时间轴，用 `--repeats interpolate`，并自己确认那段文本。
- 精确 1 秒检测是结构检测。它说明时间轴像被人按 1 秒切过，不证明文本错了。
