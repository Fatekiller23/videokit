import json
from pathlib import Path

import pytest

from videokit import srt_check as sc


def _srt(path: Path, cues: list[tuple[float, float, str]]) -> Path:
    blocks = []
    for number, (start, end, text) in enumerate(cues, 1):
        blocks.append(
            f"{number}\n{sc._stamp(start)} --> {sc._stamp(end)}\n{text}"
        )
    path.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")
    return path


def _asr(path: Path, words: list[tuple[str, float, float]]) -> Path:
    path.write_text(
        json.dumps(
            [
                {
                    "start": words[0][1] if words else 0.0,
                    "end": words[-1][2] if words else 0.0,
                    "text": " ".join(word[0] for word in words),
                    "words": [
                        {"w": word, "s": start, "e": end}
                        for word, start, end in words
                    ],
                }
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return path


def test_tokens_keep_apostrophes_and_drop_punctuation():
    assert sc.tokens("Don't stop, Kenny!") == ["don't", "stop", "kenny"]


def test_read_srt_keeps_number_time_and_text(tmp_path):
    path = _srt(tmp_path / "a.srt", [(1.0, 2.5, "Hello there")])
    cues = sc.read_srt(path)
    assert len(cues) == 1
    assert cues[0].number == 1
    assert cues[0].start == pytest.approx(1.0)
    assert cues[0].end == pytest.approx(2.5)
    assert cues[0].text == "Hello there"
    assert cues[0].tokens == ("hello", "there")


def test_duplicate_runs_need_four_identical_cues(tmp_path):
    path = _srt(
        tmp_path / "a.srt",
        [(0, 1, "Bang."), (1, 2, "Bang."), (2, 3, "Bang."), (3, 4, "Bang.")],
    )
    runs = sc.duplicate_runs(sc.read_srt(path))
    assert len(runs) == 1
    assert runs[0]["first"] == 1
    assert runs[0]["last"] == 4
    assert runs[0]["count"] == 4


def test_fixed_grid_needs_four_contiguous_one_second_cues(tmp_path):
    path = _srt(
        tmp_path / "a.srt",
        [(0, 1, "one"), (1, 2, "two"), (2, 3, "three"), (3, 4, "four")],
    )
    grids = sc.fixed_grids(sc.read_srt(path))
    assert len(grids) == 1
    assert grids[0]["count"] == 4


def test_align_maps_only_matching_tokens():
    pairs = sc.align(["hello", "there"], ["noise", "hello", "there", "more"])
    matched = [(i, j) for i, j, score in pairs if score > 0]
    assert matched == [(0, 1), (1, 2)]


def test_build_results_retimes_a_matched_cue(tmp_path):
    path = _srt(
        tmp_path / "a.srt",
        [(10.0, 11.0, "Hello there"), (12.0, 13.0, "Goodbye now")],
    )
    cues = sc.read_srt(path)
    words = [
        sc.Word("hello", 10.2, 10.5),
        sc.Word("there", 10.6, 10.9),
        sc.Word("goodbye", 12.2, 12.5),
        sc.Word("now", 12.6, 12.9),
    ]
    results, dups, grids, loops = sc.build_results(cues, words, keep_tol=0.0)
    assert not dups and not grids and not loops
    assert results[0].predicted_start == pytest.approx(10.2)
    assert results[0].predicted_end == pytest.approx(10.9)
    assert results[1].predicted_start == pytest.approx(12.2)


def test_build_results_leaves_a_duplicate_run_null(tmp_path):
    path = _srt(
        tmp_path / "a.srt",
        [
            (0, 1, "Hello"),
            (1, 2, "Bang."),
            (2, 3, "Bang."),
            (3, 4, "Bang."),
            (4, 5, "Bang."),
            (5, 6, "Goodbye"),
        ],
    )
    words = [sc.Word("hello", 0.2, 0.5), sc.Word("goodbye", 5.2, 5.5)]
    results, dups, _, _ = sc.build_results(sc.read_srt(path), words, repeats="null")
    assert len(dups) == 1
    assert results[1].predicted_start is None
    assert results[4].predicted_start is None
    assert results[5].predicted_start == pytest.approx(5.2)


def test_write_fixed_srt_skips_null_cues(tmp_path):
    report = {
        "cues": [
            {
                "number": 1,
                "text": "Hello",
                "predicted_start": 0.2,
                "predicted_end": 0.9,
            },
            {
                "number": 2,
                "text": "Bang.",
                "predicted_start": None,
                "predicted_end": None,
            },
            {
                "number": 3,
                "text": "Goodbye",
                "predicted_start": 5.2,
                "predicted_end": 5.9,
            },
        ]
    }
    path = sc.write_fixed_srt(report, tmp_path / "fixed.srt")
    text = path.read_text(encoding="utf-8-sig")
    assert "Bang." not in text
    assert text.count("-->") == 2
    assert "00:00:00,200 --> 00:00:00,900" in text


def test_check_reports_a_duplicate_run(tmp_path):
    srt = _srt(
        tmp_path / "a.srt",
        [(0, 1, "Hello"), (1, 2, "Bang."), (2, 3, "Bang."), (3, 4, "Bang."), (4, 5, "Bang.")],
    )
    asr = _asr(tmp_path / "a.asr.json", [("hello", 0.2, 0.5)])
    report = sc.check(tmp_path / "a.mp4", srt, asr=asr, repeats="null")
    assert report["verdict"] == "fail"
    assert len(report["duplicate_runs"]) == 1
    assert report["cues"][1]["predicted_start"] is None


def test_srt_check_command_rejects_a_bad_device():
    assert sc.srt_check_command(["a.mp4", "a.srt", "--device", "tpu"]) == 2


def test_summary_is_five_ascii_lines(capsys):
    report = {
        "verdict": "fail",
        "fixed_grid_runs": [{}, {}],
        "offset_gt_1s": 3,
        "max_offset": 2.5,
        "duplicate_runs": [{}],
        "unmatched": 4,
        "asr_word_loops": [{}],
        "cues": [],
    }
    sc._print_summary(report)
    out = capsys.readouterr().out
    lines = out.strip().splitlines()
    assert len(lines) == 5
    assert lines[0] == "verdict=fail"
    assert lines[-1] == "next_action=retranscribe_then_recheck"
    assert out.isascii()


def test_next_action_is_deliver_when_the_report_passes():
    assert sc._next_action({"verdict": "pass"}) == "deliver"


def test_next_action_is_retime_when_only_timing_is_broken():
    report = {
        "verdict": "fail",
        "duplicate_runs": [],
        "unmatched": 0,
        "asr_word_loops": [],
        "fixed_grid_runs": [{}],
        "offset_gt_1s": 2,
        "cues": [],
    }
    assert sc._next_action(report) == "retime_then_recheck"
