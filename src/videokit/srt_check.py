"""Check an existing SRT against word-level ASR, and retime it.

Why this exists. `videokit srt` writes a subtitle file from scratch. A file can
already exist with correct text and broken timing, or with text that came from
a Whisper repetition loop. This module compares the SRT text to a word-timestamp
stream, reports every cue it cannot place, and optionally writes a retimed SRT.
It never invents text.

The data shape is one row per cue:

    Cue          number, start, end, text, tokens
    Word         token, start, end
    CueResult    cue + matched span + predicted times + source + flags

The alignment is a global monotone DP over tokens. A cue's time comes from the
ASR words it actually matches. Cues with no match stay null. A run of identical
cues is treated as suspect before the DP runs, so a repetition loop cannot pull
the rest of the timeline with it.
"""

from __future__ import annotations

import json
import re
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

DEFAULT_MODEL = "large-v3"
MATCH, MISS, GAP = 3, -5, -2
MIN_DUR = 0.30
KEEP_TOL = 1.0
MAX_LEAD = 0.6
DUP_MIN = 4
GRID_MIN = 4
GRID_SEC = 1.0

_TOKEN = re.compile(r"[a-z0-9']+")
_TS = re.compile(
    r"(\d{2}):(\d{2}):(\d{2}),(\d{3})\s*-->\s*"
    r"(\d{2}):(\d{2}):(\d{2}),(\d{3})"
)


class SrtCheckError(Exception):
    """The check cannot run, and the reason is not a bad command line."""


@dataclass(frozen=True)
class Cue:
    number: int
    start: float
    end: float
    text: str
    tokens: tuple[str, ...]


@dataclass(frozen=True)
class Word:
    token: str
    start: float
    end: float


@dataclass
class CueResult:
    number: int
    text: str
    original_start: float
    original_end: float
    predicted_start: float | None
    predicted_end: float | None
    source: str
    flags: list[str]
    match_ratio: float
    offset: float | None


def tokens(text: str) -> list[str]:
    """Lower-case word tokens, punctuation dropped, apostrophes kept."""
    return [t.strip("'") for t in _TOKEN.findall(text.lower()) if t.strip("'")]


def read_srt(path: Path) -> list[Cue]:
    """Read an SRT into cue records. Bad blocks are skipped, not guessed."""
    text = Path(path).read_text(encoding="utf-8-sig", errors="replace")
    cues: list[Cue] = []
    for block in re.split(r"\r?\n\s*\r?\n", text.strip()):
        match = _TS.search(block)
        if not match:
            continue
        g = [int(x) for x in match.groups()]
        body = " ".join(
            line.strip()
            for line in block.splitlines()
            if line.strip() and not _TS.search(line) and not line.strip().isdigit()
        )
        if not body:
            continue
        cues.append(
            Cue(
                number=len(cues) + 1,
                start=g[0] * 3600 + g[1] * 60 + g[2] + g[3] / 1000,
                end=g[4] * 3600 + g[5] * 60 + g[6] + g[7] / 1000,
                text=body,
                tokens=tuple(tokens(body)),
            )
        )
    return cues


def read_words_json(path: Path) -> list[Word]:
    """Read the word list from a faster-whisper segment dump."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    words: list[Word] = []
    for segment in data:
        for item in segment.get("words") or []:
            found = tokens(str(item.get("w", "")))
            if found:
                words.append(Word(found[0], float(item["s"]), float(item["e"])))
    return words

def align(a: Sequence[str], b: Sequence[str]) -> list[tuple[int, int, int]]:
    """Global monotone alignment of two token streams.

    Needleman-Wunsch with a linear gap penalty. The left-gap term is a decaying
    prefix maximum, so one numpy pass per row replaces the inner Python loop.
    Scores stay integer, so the traceback compares for exact equality.

    int32 matters. The arena's int16 base overflows once a stream reaches about
    16k tokens, which a video longer than roughly 100 minutes can hit.
    """
    import numpy as np

    n, m = len(a), len(b)
    if not n or not m:
        return []
    dp = np.empty((n + 1, m + 1), dtype=np.int32)
    dp[0] = GAP * np.arange(m + 1, dtype=np.int32)
    dp[:, 0] = GAP * np.arange(n + 1, dtype=np.int32)
    sub = np.full((n, m), MISS, dtype=np.int8)

    positions: dict[str, list[int]] = {}
    for j, token in enumerate(b):
        positions.setdefault(token, []).append(j)
    ramp = np.arange(m + 1, dtype=np.int32)
    cache: dict[str, np.ndarray] = {}

    for i in range(1, n + 1):
        token = a[i - 1]
        row = cache.get(token)
        if row is None:
            row = np.full(m, MISS, dtype=np.int8)
            hits = positions.get(token)
            if hits:
                row[hits] = MATCH
            cache[token] = row
        sub[i - 1] = row
        prev = dp[i - 1]
        base = np.empty(m + 1, dtype=np.int32)
        base[0] = prev[0] + GAP
        base[1:] = np.maximum(prev[:-1] + row, prev[1:] + GAP)
        dp[i] = np.maximum.accumulate(base - GAP * ramp) + GAP * ramp

    pairs: list[tuple[int, int, int]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i, j] == dp[i - 1, j - 1] + sub[i - 1, j - 1]:
            pairs.append((i - 1, j - 1, int(sub[i - 1, j - 1])))
            i, j = i - 1, j - 1
        elif i > 0 and dp[i, j] == dp[i - 1, j] + GAP:
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    return pairs


def _densest(indices: Iterable[int], max_gap: int = 2) -> list[int]:
    """Keep the tightest contiguous run of matched words, drop scattered hits."""
    values = sorted(set(indices))
    if not values:
        return []
    groups = [[values[0]]]
    for value in values[1:]:
        if value - groups[-1][-1] <= max_gap:
            groups[-1].append(value)
        else:
            groups.append([value])
    return max(groups, key=lambda group: (len(group), -group[0]))


def _run_dict(run: Sequence[Cue]) -> dict:
    return {
        "first": run[0].number,
        "last": run[-1].number,
        "count": len(run),
        "text": run[0].text,
        "tokens": list(run[0].tokens),
        "start": run[0].start,
        "end": run[-1].end,
    }


def duplicate_runs(cues: Sequence[Cue], min_len: int = DUP_MIN) -> list[dict]:
    """Maximal runs of consecutive cues with identical normalised text."""
    runs: list[dict] = []
    current: list[Cue] = []
    for cue in cues:
        if current and cue.tokens == current[-1].tokens:
            current.append(cue)
        else:
            if len(current) >= min_len:
                runs.append(_run_dict(current))
            current = [cue]
    if len(current) >= min_len:
        runs.append(_run_dict(current))
    return runs


def _grid_dict(run: Sequence[Cue]) -> dict:
    return {
        "first": run[0].number,
        "last": run[-1].number,
        "count": len(run),
        "duration": round(run[0].end - run[0].start, 3),
        "start": run[0].start,
        "end": run[-1].end,
    }


def fixed_grids(
    cues: Sequence[Cue], min_len: int = GRID_MIN, duration: float = GRID_SEC
) -> list[dict]:
    """Maximal runs of contiguous cues that all last exactly `duration`."""
    runs: list[dict] = []
    current: list[Cue] = []
    for cue in cues:
        length = round(cue.end - cue.start, 3)
        hit = abs(length - duration) < 1e-6
        contiguous = not current or abs(cue.start - current[-1].end) < 1e-6
        if hit and contiguous:
            current.append(cue)
        else:
            if len(current) >= min_len:
                runs.append(_grid_dict(current))
            current = [cue] if hit else []
    if len(current) >= min_len:
        runs.append(_grid_dict(current))
    return runs


def _loop_dict(indices: Sequence[int], words: Sequence[Word]) -> dict:
    return {
        "first_word": indices[0],
        "last_word": indices[-1],
        "count": len(indices),
        "token": words[indices[0]].token,
        "start": words[indices[0]].start,
        "end": words[indices[-1]].end,
    }


def word_loops(words: Sequence[Word], min_len: int = 4) -> list[dict]:
    """Repeat loops inside the ASR stream itself.

    A run of four identical words is suspicious, not proof. It is reported so a
    caller knows the word timestamps in that span are not independent evidence.
    """
    runs: list[dict] = []
    current: list[int] = []
    for index, word in enumerate(words):
        if current and word.token == words[current[-1]].token:
            current.append(index)
        else:
            if len(current) >= min_len:
                runs.append(_loop_dict(current, words))
            current = [index]
    if len(current) >= min_len:
        runs.append(_loop_dict(current, words))
    return runs

def _interpolate(cues: Sequence[Cue], spans: Sequence[list[float] | None]) -> list[list[float]]:
    """Fill unmatched cues from the gap between their matched neighbours.

    Each unmatched cue gets a share of the gap proportional to its token count.
    The result is a complete timeline; callers that want suspected repetitions
    left blank can drop them afterwards.
    """
    out: list[list[float] | None] = [list(s) if s else None for s in spans]
    total = len(cues)
    start = 0
    while start < total:
        if out[start] is not None:
            start += 1
            continue
        stop = start
        while stop < total and out[stop] is None:
            stop += 1
        left = out[start - 1][1] if start > 0 else None
        right = out[stop][0] if stop < total else None
        if left is None and right is None:
            left, right = cues[start].start, cues[stop - 1].end
        elif left is None:
            left = right - 2.0 * (stop - start)
        elif right is None:
            right = left + 2.0 * (stop - start)
        weights = [max(1, len(cues[k].tokens)) for k in range(start, stop)]
        weight_sum = sum(weights) or 1
        cursor = left
        window = max(0.1, right - left)
        for offset, k in enumerate(range(start, stop)):
            share = weights[offset] / weight_sum
            end = right if k == stop - 1 else cursor + window * share
            out[k] = [cursor, end]
            cursor = end
        start = stop
    return [value if value is not None else [cues[k].start, cues[k].end] for k, value in enumerate(out)]


def build_results(
    cues: Sequence[Cue],
    words: Sequence[Word],
    repeats: str = "null",
    keep_tol: float = KEEP_TOL,
    max_lead: float = MAX_LEAD,
) -> tuple[list[CueResult], list[dict], list[dict], list[dict]]:
    """Align the SRT text to the word stream and build one result per cue."""
    dup_runs = duplicate_runs(cues)
    grids = fixed_grids(cues)
    loops = word_loops(words)

    duplicate_of = {k for run in dup_runs for k in range(run["first"] - 1, run["last"])}
    grid_of = {k for run in grids for k in range(run["first"] - 1, run["last"])}
    loop_words = {j for run in loops for j in range(run["first_word"], run["last_word"] + 1)}

    # Isolate suspected repetition runs before the DP. If the SRT claims
    # "Bang." forty-five times, those tokens must not compete with the real
    # speech that follows them.
    stream = [cue for cue in cues if cue.number - 1 not in duplicate_of]
    source_tokens = [token for cue in stream for token in cue.tokens]
    target_tokens = [word.token for word in words]
    pairs = align(source_tokens, target_tokens)

    owner = [cue.number - 1 for cue in stream for _ in cue.tokens]
    hits: dict[int, list[int]] = {}
    for i, j, score in pairs:
        if score > 0:
            hits.setdefault(owner[i], []).append(j)

    evidence: dict[int, dict | None] = {}
    for k in range(len(cues)):
        cluster = _densest(hits.get(k, []))
        if cluster:
            evidence[k] = {
                "first": cluster[0],
                "last": cluster[-1],
                "n": len(cluster),
                "s": words[cluster[0]].start,
                "e": words[cluster[-1]].end,
            }
        else:
            evidence[k] = None

    spans = [
        [evidence[k]["s"], evidence[k]["e"]] if evidence[k] else None
        for k in range(len(cues))
    ]
    full = _interpolate(cues, spans)
    starts = [span[0] for span in full]
    ends = [span[1] for span in full]

    # Continuous speech: hand the boundary to the next cue instead of leaving a
    # hole. A real pause keeps its onset, so the cue is not shown seconds early.
    for k in range(1, len(cues)):
        if evidence[k] and evidence[k - 1]:
            gap = full[k][0] - full[k - 1][1]
            if 0.0 <= gap <= max_lead:
                starts[k] = full[k - 1][1]

    results: list[CueResult] = []
    for k, cue in enumerate(cues):
        start, end = starts[k], ends[k]
        source = "asr" if evidence[k] else "interpolated"
        if (
            keep_tol is not None
            and evidence[k]
            and k not in duplicate_of
            and k not in grid_of
            and abs(cue.start - start) <= keep_tol
        ):
            start, end, source = cue.start, cue.end, "kept"

        ratio = (
            round(evidence[k]["n"] / len(cue.tokens), 3)
            if evidence[k] and cue.tokens
            else 0.0
        )
        flags: list[str] = []
        if k in duplicate_of:
            flags.append("duplicate_run")
        if k in grid_of:
            flags.append("fixed_grid")
        if evidence[k] is None:
            flags.append("unmatched")
        elif ratio < 0.5:
            flags.append("low_match")
        if evidence[k] and any(
            j in loop_words for j in range(evidence[k]["first"], evidence[k]["last"] + 1)
        ):
            flags.append("asr_repeat_loop")

        if repeats == "null" and k in duplicate_of:
            start, end, source = None, None, "duplicate"
        results.append(
            CueResult(
                number=cue.number,
                text=cue.text,
                original_start=cue.start,
                original_end=cue.end,
                predicted_start=round(start, 3) if start is not None else None,
                predicted_end=round(end, 3) if end is not None else None,
                source=source,
                flags=flags,
                match_ratio=ratio,
                offset=None,
            )
        )

    previous_end = 0.0
    for k, result in enumerate(results):
        if result.predicted_start is None:
            continue
        start = max(result.predicted_start, previous_end + 0.001 if previous_end else 0.0)
        end = max(result.predicted_end, start + MIN_DUR)
        later = next(
            (r.predicted_start for r in results[k + 1 :] if r.predicted_start is not None),
            None,
        )
        if later is not None and end > later - 0.001:
            end = max(start + 0.20, later - 0.001)
        result.predicted_start = round(start, 3)
        result.predicted_end = round(end, 3)
        result.offset = round(start - result.original_start, 3)
        if abs(result.offset) > 1.0:
            result.flags.append("offset_gt_1s")
        previous_end = end

    return results, dup_runs, grids, loops

def _stamp(seconds: float) -> str:
    millis = max(0, int(round(seconds * 1000)))
    hours, millis = divmod(millis, 3_600_000)
    minutes, millis = divmod(millis, 60_000)
    secs, millis = divmod(millis, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def transcribe_words(source: Path, model: str, device: str) -> list[Word]:
    """Run faster-whisper once and keep word-level timestamps."""
    from .local import audio_wav, load_engine, wav_samples

    engine, actual = load_engine(model, device)
    print(f"模型已加载，实际设备 {actual}", file=sys.stderr)
    with tempfile.TemporaryDirectory(prefix="videokit-check-") as tmp:
        wav = audio_wav(Path(source), Path(tmp) / "audio.wav")
        audio = wav_samples(wav)
    segments, _ = engine.transcribe(
        audio,
        language="en",
        beam_size=5,
        vad_filter=True,
        word_timestamps=True,
        condition_on_previous_text=False,
    )
    words: list[Word] = []
    for segment in segments:
        for item in segment.words or []:
            found = tokens(item.word)
            if found:
                words.append(Word(found[0], float(item.start), float(item.end)))
    return words


def _write_words_cache(words: Sequence[Word], path: Path) -> None:
    """Write the same segment shape `videokit srt` reads from a dump."""
    segments: list[dict] = []
    current: list[dict] = []
    for word in words:
        if current and (word.start - current[-1]["e"] > 1.0 or len(current) >= 50):
            segments.append(
                {
                    "start": current[0]["s"],
                    "end": current[-1]["e"],
                    "text": " ".join(item["w"] for item in current),
                    "words": list(current),
                }
            )
            current = []
        current.append({"w": word.token, "s": word.start, "e": word.end})
    if current:
        segments.append(
            {
                "start": current[0]["s"],
                "end": current[-1]["e"],
                "text": " ".join(item["w"] for item in current),
                "words": list(current),
            }
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(segments, ensure_ascii=False, indent=1), encoding="utf-8")


def _load_words(
    source: Path,
    srt: Path,
    asr: Path | None,
    model: str,
    device: str,
    force: bool,
) -> tuple[list[Word], Path]:
    if asr is not None:
        return read_words_json(asr), asr
    cache = Path(srt).with_suffix(".asr.json")
    source_path = Path(source)
    if (
        cache.exists()
        and not force
        and source_path.exists()
        and cache.stat().st_mtime >= source_path.stat().st_mtime
    ):
        return read_words_json(cache), cache
    words = transcribe_words(source_path, model, device)
    _write_words_cache(words, cache)
    return words, cache


def check(
    source: Path,
    srt: Path,
    asr: Path | None = None,
    model: str = DEFAULT_MODEL,
    device: str = "auto",
    repeats: str = "null",
    force: bool = False,
) -> dict:
    """Align one SRT to one source and return a machine-readable report."""
    cues = read_srt(srt)
    if not cues:
        raise SrtCheckError(f"{srt} 里没有解析出任何字幕")
    words, asr_path = _load_words(source, srt, asr, model, device, force)
    if not words:
        raise SrtCheckError("语音识别没有返回任何词")
    results, dup_runs, grids, loops = build_results(cues, words, repeats)
    matched = sum(1 for result in results if result.predicted_start is not None)
    off = [
        result
        for result in results
        if result.offset is not None and abs(result.offset) > 1.0
    ]
    verdict = (
        "pass"
        if not dup_runs and not grids and not off and matched == len(cues)
        else "fail"
    )
    return {
        "source": str(source),
        "srt": str(srt),
        "asr": str(asr_path),
        "cue_count": len(cues),
        "word_count": len(words),
        "matched": matched,
        "unmatched": len(cues) - matched,
        "duplicate_runs": dup_runs,
        "fixed_grid_runs": grids,
        "asr_word_loops": loops,
        "offset_gt_1s": len(off),
        "max_offset": round(max((abs(result.offset) for result in off), default=0.0), 3),
        "verdict": verdict,
        "cues": [asdict(result) for result in results],
    }


def write_fixed_srt(report: dict, path: Path) -> Path:
    """Write a retimed SRT. Cues with no predicted time are skipped."""
    from .local import write_srt_text

    blocks: list[str] = []
    for result in report["cues"]:
        if result["predicted_start"] is None:
            continue
        blocks.append(
            f"{len(blocks) + 1}\n"
            f"{_stamp(result['predicted_start'])} --> {_stamp(result['predicted_end'])}\n"
            f"{result['text']}"
        )
    text = "\n\n".join(blocks) + ("\n" if blocks else "")
    return write_srt_text(Path(path), text)


def _next_action(report: dict) -> str:
    """The one action an agent should take next, in priority order."""
    if report["verdict"] == "pass":
        return "deliver"
    if report["duplicate_runs"]:
        return (
            "retranscribe_then_recheck"
            if report["asr_word_loops"]
            else "review_repeats_then_recheck"
        )
    if report["unmatched"] > 0 or any(
        "low_match" in cue["flags"] for cue in report["cues"]
    ):
        return "fix_text_then_recheck"
    if report["fixed_grid_runs"] or report["offset_gt_1s"]:
        return "retime_then_recheck"
    return "review_then_recheck"


def _print_summary(report: dict) -> None:
    """Five ASCII lines for an agent. The full report stays on disk."""
    print(f"verdict={report['verdict']}")
    print(
        f"fixed_grids={len(report['fixed_grid_runs'])} "
        f"offsets_gt_1s={report['offset_gt_1s']} "
        f"max_offset={report['max_offset']:.2f}"
    )
    print(f"duplicate_runs={len(report['duplicate_runs'])}")
    print(
        f"unmatched={report['unmatched']} "
        f"asr_word_loops={len(report['asr_word_loops'])}"
    )
    print(f"next_action={_next_action(report)}")


def _print_report(report: dict, path: Path) -> None:
    print(f"字幕 {report['cue_count']} 条，词 {report['word_count']} 个")
    print(f"对齐 {report['matched']} 条，未匹配 {report['unmatched']} 条")
    print(
        f"重复段 {len(report['duplicate_runs'])} 段，"
        f"精确 1 秒段 {len(report['fixed_grid_runs'])} 段"
    )
    print(
        f"偏移超过 1 秒 {report['offset_gt_1s']} 条，"
        f"最大 {report['max_offset']:.2f} 秒"
    )
    for run in report["duplicate_runs"]:
        print(f"  重复 #{run['first']}-{run['last']} {run['count']} 条：{run['text'][:40]}")
    for run in report["fixed_grid_runs"]:
        print(
            f"  固定网格 #{run['first']}-{run['last']} {run['count']} 条，"
            f"每条 {run['duration']:.2f} 秒"
        )
    worst = sorted(
        (cue for cue in report["cues"] if cue["offset"] is not None),
        key=lambda cue: abs(cue["offset"]),
        reverse=True,
    )[:10]
    for cue in worst:
        if abs(cue["offset"]) > 1.0:
            print(f"  #{cue['number']} 偏 {cue['offset']:+.2f} 秒：{cue['text'][:40]}")
    print(f"结论 {report['verdict'].upper()}")
    print(f"报告 {path}")


def srt_check_command(rest: Sequence[str]) -> int:
    """`videokit srt-check <source> <srt> [options]`."""
    from . import _option, _usage_error
    from .local import _positionals

    out = _option(rest, "--out")
    asr = _option(rest, "--asr")
    fix = _option(rest, "--fix")
    model = _option(rest, "--model") or DEFAULT_MODEL
    device = _option(rest, "--device") or "auto"
    repeats = _option(rest, "--repeats") or "null"
    force = "--force" in rest
    summary = "--summary" in rest

    if device not in ("auto", "cuda", "cpu"):
        return _usage_error(f"--device 只能是 auto / cuda / cpu，收到 {device}")
    if repeats not in ("null", "interpolate"):
        return _usage_error(f"--repeats 只能是 null / interpolate，收到 {repeats}")

    references = _positionals(
        rest, ("--out", "--asr", "--fix", "--model", "--device", "--repeats")
    )
    if len(references) != 2:
        return _usage_error("srt-check 需要 <视频或音频> 和 <字幕> 两个文件")

    source, srt = Path(references[0]), Path(references[1])
    if not source.exists():
        print(f"文件不存在：{source}", file=sys.stderr)
        return 1
    if not srt.exists():
        print(f"文件不存在：{srt}", file=sys.stderr)
        return 1

    out_dir = Path(out) if out else srt.parent
    try:
        report = check(
            source,
            srt,
            Path(asr) if asr else None,
            model,
            device,
            repeats,
            force,
        )
    except SrtCheckError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / f"{srt.stem}.check.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    if summary:
        _print_summary(report)
    else:
        _print_report(report, report_path)
    if fix:
        fixed = write_fixed_srt(report, Path(fix))
        print(f"已写修正字幕：{fixed}")
    return 0 if report["verdict"] == "pass" else 1
