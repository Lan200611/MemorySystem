#!/usr/bin/env python3
"""Run leakage-safe OVO-Bench multiple-choice samples through VAM.

Phase 1 intentionally supports ordinary (non-Forward) samples only.  Each
sample is clipped to ``[0, realtime]`` and indexed into an isolated memory
store before the question is sent to VAM's retrieval agent.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any, Iterable


FORWARD_TASKS = {"REC", "SSR", "CRR"}
OPTION_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_FATAL_BILLING_MARKERS = (
    "402 payment required",
    "status/402",
    "error 402",
    "insufficient credits",
    "openrouter_credits",
)


class FatalAPIError(RuntimeError):
    """Raised on non-recoverable billing/credit exhaustion so workers abort cleanly."""


def is_fatal_billing_error(text: Any) -> bool:
    lowered = str(text or "").lower()
    return any(marker in lowered for marker in _FATAL_BILLING_MARKERS)


def validate_index_result(index_result: dict[str, Any]) -> None:
    report = index_result.get("filter_report") if isinstance(index_result.get("filter_report"), dict) else {}
    for failure_key in ("embed_failures", "event_finalize_failures"):
        section = report.get(failure_key) if isinstance(report.get(failure_key), dict) else {}
        for detail in section.get("details") or []:
            if not isinstance(detail, dict):
                continue
            error_text = str(detail.get("error") or "")
            if is_fatal_billing_error(error_text):
                raise FatalAPIError(f"{failure_key}: {error_text}")

    indexed_count = int(index_result.get("count") or 0)
    kept_pre_embed = int(report.get("kept_pre_embed") or 0)
    embed_fail_count = int(
        (report.get("embed_failures") or {}).get("count") or 0
        if isinstance(report.get("embed_failures"), dict)
        else 0
    )
    if indexed_count == 0 and (kept_pre_embed > 0 or embed_fail_count > 0):
        raise RuntimeError(
            f"empty index: indexed_frame_count=0 (kept_pre_embed={kept_pre_embed}, embed_failures={embed_fail_count})"
        )


def validate_query_result(final_result: dict[str, Any]) -> None:
    if not isinstance(final_result, dict):
        return
    termination_reason = str(final_result.get("termination_reason") or "").strip()
    reason = str(final_result.get("reason") or "").strip()
    if is_fatal_billing_error(reason):
        raise FatalAPIError(f"query billing error ({termination_reason}): {reason}")
    for entry in final_result.get("action_history") or []:
        if not isinstance(entry, dict):
            continue
        entry_error = str(entry.get("error") or "")
        if is_fatal_billing_error(entry_error):
            raise FatalAPIError(f"query action billing error ({entry.get('action')}): {entry_error}")
    if termination_reason == "planner_unavailable":
        raise RuntimeError(f"planner_unavailable: {reason or 'planner request failed'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run leakage-safe OVO-Bench prefix evaluation with VAM."
    )
    parser.add_argument(
        "--anno",
        type=Path,
        default=Path("/data/lanruya/datasets/OVO-Bench/ovo_bench_new.json"),
    )
    parser.add_argument(
        "--video-root",
        type=Path,
        default=Path("/data/lanruya/datasets/OVO-Bench/src_videos"),
    )
    parser.add_argument("--tasks", nargs="+", default=["EPM"])
    parser.add_argument(
        "--sample-ids",
        nargs="*",
        type=int,
        help="Optional top-level annotation IDs to run (ordinary tasks only).",
    )
    parser.add_argument("--max-videos", type=int, default=10)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/ovobench_vam_epm_debug.jsonl"),
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--tmp-dir", type=Path, default=Path("/tmp/ovobench_vam"))
    parser.add_argument("--keep-clips", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fps", type=float)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--index-timeout", type=float, default=1800.0)
    parser.add_argument("--query-timeout", type=float, default=900.0)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def load_annotations(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"annotation file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, list):
        raise ValueError("annotation JSON must contain a top-level list")
    return [item for item in payload if isinstance(item, dict)]


def select_samples(data: Iterable[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    tasks = {str(task).upper() for task in args.tasks}
    unsupported = tasks & FORWARD_TASKS
    if unsupported:
        names = ", ".join(sorted(unsupported))
        raise ValueError(f"Forward tasks are not supported in prefix mode: {names}")

    requested_ids = set(args.sample_ids) if args.sample_ids is not None else None
    selected: list[dict[str, Any]] = []
    selected_videos: set[str] = set()

    for item in data:
        if str(item.get("task") or "").upper() not in tasks:
            continue
        if requested_ids is not None and item.get("id") not in requested_ids:
            continue
        if "test_info" in item:
            raise ValueError(
                f"sample id={item.get('id')} contains test_info and requires the Forward protocol"
            )

        video = str(item.get("video") or "").strip()
        if not video:
            raise ValueError(f"sample id={item.get('id')} has no video path")
        if video not in selected_videos:
            if args.max_videos is not None and len(selected_videos) >= args.max_videos:
                continue
            selected_videos.add(video)
        selected.append(item)
        if args.max_samples is not None and len(selected) >= args.max_samples:
            break

    if requested_ids is not None:
        found_ids = {int(item["id"]) for item in selected}
        missing_ids = requested_ids - found_ids
        if missing_ids:
            raise ValueError(
                "requested sample IDs were not selected: "
                + ", ".join(str(value) for value in sorted(missing_ids))
            )
    if not selected:
        raise ValueError("no samples matched the requested filters")
    return selected


def validate_samples(samples: Iterable[dict[str, Any]], video_root: Path) -> None:
    missing: list[str] = []
    for item in samples:
        realtime = item.get("realtime")
        try:
            realtime_value = float(realtime)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"sample id={item.get('id')} has invalid realtime={realtime!r}"
            ) from exc
        if realtime_value <= 0.0:
            raise ValueError(
                f"sample id={item.get('id')} has non-positive realtime={realtime_value}"
            )
        path = video_root / str(item["video"])
        if not path.is_file():
            missing.append(str(path))
    if missing:
        preview = "\n".join(missing[:20])
        raise FileNotFoundError(f"{len(missing)} selected videos are missing:\n{preview}")


def sample_key(item: dict[str, Any]) -> str:
    return f"{item.get('task')}:{item.get('id')}"


def load_completed_keys(path: Path) -> set[str]:
    completed: set[str] = set()
    if not path.exists():
        return completed
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"invalid JSONL in {path} at line {line_number}: {exc}"
                ) from exc
            key = str(record.get("sample_key") or "").strip()
            if not key and record.get("id") is not None:
                key = f"{record.get('task')}:{record.get('id')}"
            if key:
                completed.add(key)
    return completed


def build_prompt(item: dict[str, Any]) -> str:
    options = item.get("options")
    if not isinstance(options, list) or not 2 <= len(options) <= len(OPTION_LETTERS):
        raise ValueError(f"sample id={item.get('id')} has invalid options")
    option_lines = [
        f"{OPTION_LETTERS[index]}. {str(option)}" for index, option in enumerate(options)
    ]
    option_block = "\n".join(option_lines)
    valid_letters = ", ".join(OPTION_LETTERS[: len(options)])
    return (
        f"Question:\n{str(item.get('question') or '').strip()}\n\n"
        f"Options:\n{option_block}\n\n"
        f"Return only one option letter: {valid_letters}."
    )


def parse_prediction(raw_response: str, option_count: int) -> tuple[str | None, str]:
    valid = OPTION_LETTERS[:option_count]
    text = str(raw_response or "").strip()
    if not text:
        return None, "invalid"

    exact = re.fullmatch(rf"\s*([{valid}])\s*[.):]?\s*", text, re.IGNORECASE)
    if exact:
        return exact.group(1).upper(), "ok"

    labelled = re.search(
        rf"\b(?:answer|option|choice)\s*(?:is|:|-)?\s*([{valid}])\b",
        text,
        re.IGNORECASE,
    )
    if labelled:
        return labelled.group(1).upper(), "ok"

    leading = re.match(rf"\s*([{valid}])\s*[.):]\s*", text, re.IGNORECASE)
    if leading:
        return leading.group(1).upper(), "ok"

    standalone = {
        match.upper()
        for match in re.findall(rf"(?<![A-Za-z])([{valid}])(?![A-Za-z])", text, re.IGNORECASE)
    }
    if len(standalone) == 1:
        return next(iter(standalone)), "ok"
    return None, "invalid"


def run_command(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
    )


def clip_video(input_path: Path, output_path: Path, realtime: float) -> float:
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        raise RuntimeError("ffmpeg and ffprobe must be available in PATH")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(input_path),
        "-t",
        f"{realtime:.6f}",
        "-map",
        "0:v:0",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output_path),
    ]
    completed = run_command(command)
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "ffmpeg failed").strip()
        raise RuntimeError(f"prefix clipping failed: {detail}")

    probe = run_command(
        [
            ffprobe,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(output_path),
        ]
    )
    if probe.returncode != 0:
        detail = (probe.stderr or probe.stdout or "ffprobe failed").strip()
        raise RuntimeError(f"failed to validate prefix clip: {detail}")
    try:
        duration = float(probe.stdout.strip())
    except ValueError as exc:
        raise RuntimeError(f"ffprobe returned invalid duration: {probe.stdout!r}") from exc
    # A single encoded frame can extend the container duration by roughly one
    # frame. VAM samples timestamps at or before the requested realtime, but a
    # larger overrun indicates a broken clip and must fail closed.
    if duration > realtime + 0.1:
        raise RuntimeError(
            f"prefix duration {duration:.3f}s exceeds realtime {realtime:.3f}s by more than 0.1s"
        )
    return duration


async def wait_for_index(job_id: str, timeout: float, verbose: bool) -> dict[str, Any]:
    from vam.jobs import manager as job_manager

    started = time.monotonic()
    previous = ""
    while True:
        job = job_manager.get(job_id)
        if job is None:
            raise RuntimeError(f"index job disappeared: {job_id}")
        status = f"{job.status}:{job.phase}:{job.current}/{job.total}"
        if verbose and status != previous:
            print(f"  index {status}", flush=True)
            previous = status
        if str(job.status) == "done":
            return dict(job.result or {})
        if str(job.status) in {"error", "failed"}:
            logs = "; ".join(job.logs[-10:])
            raise RuntimeError(f"index failed: {job.error}; logs={logs}")
        if time.monotonic() - started > timeout:
            raise TimeoutError(f"index timed out after {timeout:.1f}s")
        await asyncio.sleep(0.25)


async def index_prefix(
    *,
    clip_path: Path,
    store_path: Path,
    frame_id_prefix: str,
    fps: float | None,
    max_frames: int | None,
    timeout: float,
    verbose: bool,
) -> dict[str, Any]:
    from vam.config import get_settings
    from vam.video import index_video_async

    settings = get_settings()
    job_id = await index_video_async(
        tmp_path=str(clip_path),
        cleanup_temp=False,
        fps=float(fps if fps is not None else settings.video_fps),
        max_frames=max_frames if max_frames is not None else settings.video_max_frames,
        laplacian_min=float(settings.video_laplacian_min),
        diff_threshold=float(settings.video_diff_threshold),
        ssim_threshold=float(settings.video_ssim_threshold),
        hist_threshold=float(settings.video_hist_threshold),
        similarity_threshold=float(settings.video_similarity_threshold),
        frame_id_prefix=frame_id_prefix,
        video_absolute_start_time=None,
        debug=False,
        store_path=str(store_path),
    )
    return await wait_for_index(job_id, timeout, verbose)


async def ask_vam(prompt: str, store_path: Path, timeout: float) -> tuple[str, dict[str, Any]]:
    from vam.retrieval.agent_search import search_generator
    from vam.retrieval.frame_store import get_store

    store = get_store(persist_path=str(store_path))

    async def collect() -> tuple[str, dict[str, Any]]:
        raw_response = ""
        final_result: dict[str, Any] = {}
        async for event in search_generator(prompt, store, []):
            if str(event.get("type") or "") == "answer":
                raw_response = str(event.get("content") or "").strip()
            if str(event.get("type") or "") == "final":
                maybe_result = event.get("result")
                if isinstance(maybe_result, dict):
                    final_result = maybe_result
                    raw_response = str(maybe_result.get("answer") or raw_response).strip()
        if not raw_response:
            raise RuntimeError("VAM retrieval finished without an answer")
        return raw_response, final_result

    return await asyncio.wait_for(collect(), timeout=timeout)


def base_record(item: dict[str, Any]) -> dict[str, Any]:
    gt_index = int(item["gt"])
    options = list(item["options"])
    if not 0 <= gt_index < len(options):
        raise ValueError(f"sample id={item.get('id')} has invalid gt={gt_index}")
    return {
        "sample_key": sample_key(item),
        "id": item.get("id"),
        "task": item.get("task"),
        "video": item.get("video"),
        "realtime": float(item["realtime"]),
        "question": item.get("question"),
        "options": options,
        "gt_index": gt_index,
        "gt_letter": OPTION_LETTERS[gt_index],
    }


async def run_sample(item: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    record = base_record(item)
    realtime = float(record["realtime"])
    input_path = args.video_root / str(record["video"])
    work_parent = args.tmp_dir.resolve()
    work_parent.mkdir(parents=True, exist_ok=True)
    keep_dir = work_parent / "clips"

    temporary: tempfile.TemporaryDirectory[str] | None = None
    if args.keep_clips:
        sample_dir = keep_dir / f"{record['task']}_{record['id']}"
        sample_dir.mkdir(parents=True, exist_ok=True)
    else:
        temporary = tempfile.TemporaryDirectory(
            prefix=f"{record['task']}_{record['id']}_", dir=str(work_parent)
        )
        sample_dir = Path(temporary.name)

    clip_path = sample_dir / "prefix.mp4"
    store_path = sample_dir / "memory.sqlite3"
    try:
        clip_started = time.monotonic()
        clip_duration = clip_video(input_path, clip_path, realtime)
        clip_time = time.monotonic() - clip_started

        index_started = time.monotonic()
        index_result = await index_prefix(
            clip_path=clip_path,
            store_path=store_path,
            frame_id_prefix=f"ovo-{record['task'].lower()}-{record['id']}",
            fps=args.fps,
            max_frames=args.max_frames,
            timeout=args.index_timeout,
            verbose=args.verbose,
        )
        index_time = time.monotonic() - index_started
        validate_index_result(index_result)

        max_indexed_t = max(
            (float(frame.get("t") or 0.0) for frame in index_result.get("added", [])),
            default=None,
        )
        if max_indexed_t is not None and max_indexed_t > realtime + 1e-6:
            raise RuntimeError(
                f"future leakage detected: max indexed t={max_indexed_t} > realtime={realtime}"
            )

        prompt = build_prompt(item)
        query_started = time.monotonic()
        raw_response, final_result = await ask_vam(prompt, store_path, args.query_timeout)
        query_time = time.monotonic() - query_started
        validate_query_result(final_result)
        prediction, parse_status = parse_prediction(raw_response, len(record["options"]))
        filter_report = index_result.get("filter_report") if isinstance(index_result.get("filter_report"), dict) else {}
        event_finalize_failures = filter_report.get("event_finalize_failures") if isinstance(filter_report.get("event_finalize_failures"), dict) else {}

        record.update(
            {
                "prediction": prediction,
                "raw_response": raw_response,
                "correct": prediction == record["gt_letter"] if prediction else None,
                "status": "ok" if prediction else "parse_error",
                "parse_status": parse_status,
                "video_prefix": str(clip_path),
                "clip_duration_sec": clip_duration,
                "clip_time_sec": clip_time,
                "index_time_sec": index_time,
                "query_time_sec": query_time,
                "indexed_frame_count": int(index_result.get("count") or 0),
                "max_indexed_t": max_indexed_t,
                "vam_found": final_result.get("found"),
                "vam_insufficient_evidence": final_result.get("insufficient_evidence"),
                "vam_termination_reason": final_result.get("termination_reason"),
                "event_finalize_failures_count": int(event_finalize_failures.get("count") or 0),
                "error": None,
            }
        )
    except FatalAPIError:
        raise
    except Exception as exc:
        if is_fatal_billing_error(exc):
            raise FatalAPIError(f"{type(exc).__name__}: {exc}") from exc
        record.update(
            {
                "prediction": None,
                "raw_response": None,
                "correct": None,
                "status": "error",
                "parse_status": "not_run",
                "video_prefix": str(clip_path),
                "error": f"{type(exc).__name__}: {exc}",
            }
        )
        if args.verbose:
            record["traceback"] = traceback.format_exc()
    finally:
        if temporary is not None:
            temporary.cleanup()
    return record


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


async def async_main(args: argparse.Namespace) -> int:
    # The batch runner requires the same activated environment and sourced .env
    # as vam-tui.  Fail early with an actionable message when that setup is absent.
    if not os.environ.get("CONDA_PREFIX", "").endswith("/envs/vamenv"):
        print("warning: vamenv does not appear to be active", file=sys.stderr)

    data = load_annotations(args.anno.resolve())
    samples = select_samples(data, args)
    args.video_root = args.video_root.resolve()
    args.output = args.output.resolve()
    validate_samples(samples, args.video_root)

    if args.output.exists() and not args.resume:
        raise FileExistsError(
            f"output already exists: {args.output}; pass --resume or choose another path"
        )
    completed = load_completed_keys(args.output) if args.resume else set()
    pending = [item for item in samples if sample_key(item) not in completed]
    print(
        f"selected={len(samples)} completed={len(completed & {sample_key(x) for x in samples})} "
        f"pending={len(pending)} output={args.output}",
        flush=True,
    )

    for index, item in enumerate(pending, start=1):
        print(
            f"[{index}/{len(pending)}] {sample_key(item)} "
            f"realtime={float(item['realtime']):.3f}s video={item['video']}",
            flush=True,
        )
        try:
            record = await run_sample(item, args)
        except FatalAPIError as exc:
            print(
                f"FATAL BILLING/CREDIT ERROR on {sample_key(item)}: {exc}\n"
                "Aborting worker cleanly without writing an incomplete record; "
                "top up credits and re-run with --resume.",
                file=sys.stderr,
                flush=True,
            )
            return 42
        append_jsonl(args.output, record)
        print(
            f"  status={record['status']} prediction={record.get('prediction')} "
            f"gt={record['gt_letter']} error={record.get('error')}",
            flush=True,
        )
    return 0


def main() -> int:
    args = parse_args()
    try:
        return asyncio.run(async_main(args))
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"fatal: {type(exc).__name__}: {exc}", file=sys.stderr)
        if getattr(args, "verbose", False):
            traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
