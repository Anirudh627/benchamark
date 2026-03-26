#!/usr/bin/env python3
"""
16 RTSP pipelines -> 4 windows (4 streams per window, 2x2 tile)
CPU + system RAM + process RAM utilization (no NVIDIA required).

You provide ONLY 4 RTSP URLs; the script replicates them 4x to create 16 pipelines.

Usage:
  python rtsp_multistream_infer.py --network yolov8n-coco

Headless:
  DISPLAY=none python rtsp_multistream_infer.py --network yolov8n-coco
"""

import argparse
import os
import threading
import time
from typing import Dict, List

import numpy as np

from axelera.app import config, display, logging_utils
from axelera.app.stream import create_inference_stream

NUM_STREAMS = 16
WINDOWS = 4
PER_WINDOW = 4
STATS_INTERVAL_S = 1.0
DEFAULT_RENDER_HZ = 15.0  # limit UI load


# ---- Provide 4 RTSP inputs here (replicated 4x => 16 pipelines) ----
BASE_RTSP_URLS = [
    "rtsp://admin:admin@192.168.1.115:554/ch0_1.264",  # Trueview
    "rtsp://admin:cctv8686@192.168.1.64:554/ch0_1.264",  # Hikvision 8 mp
    "rtsp://admin:Admin123@192.168.1.2:554/ch0_0.264",
    "rtsp://admin:Wgtech321@192.168.1.104:554/ch0_1.264" 
]
 

# Replicate to 16
RTSP_URLS = (BASE_RTSP_URLS * 4)[:NUM_STREAMS]


def parse_args():
    p = argparse.ArgumentParser(description="16x RTSP (from 4 base URLs) -> 4 windows (4 streams each)")

    p.add_argument(
        "--network",
        required=True,
        help="Voyager network name (e.g. yolov8n-coco). Must exist in your SDK installation.",
    )

    config.HardwareCaps.add_to_argparser(p)
    config.add_display_arguments(p)
    logging_utils.add_logging_args(p)

    p.add_argument("--rtsp-latency", type=int, default=200, help="RTSP latency (ms), default: 200")
    p.add_argument(
        "--allow-hardware-codec",
        action="store_true",
        help="Allow hardware codec usage (default: False).",
    )
    p.add_argument(
        "--render-hz",
        type=float,
        default=DEFAULT_RENDER_HZ,
        help=f"Max composite refresh rate per window (default: {DEFAULT_RENDER_HZ}).",
    )

    return p.parse_args()


def validate_urls():
    if len(BASE_RTSP_URLS) != 4:
        raise SystemExit(f"BASE_RTSP_URLS must contain exactly 4 URLs, got {len(BASE_RTSP_URLS)}")
    if len(RTSP_URLS) != NUM_STREAMS:
        raise SystemExit(f"RTSP_URLS must contain exactly {NUM_STREAMS} URLs, got {len(RTSP_URLS)}")


def stats_thread(stop_event: threading.Event):
    try:
        import psutil  # type: ignore
    except Exception:
        print(
            "[util] psutil not installed -> CPU/RAM stats disabled. Install with: pip install psutil",
            flush=True,
        )
        return

    proc = psutil.Process(os.getpid())
    psutil.cpu_percent(interval=None)  # prime

    while not stop_event.is_set():
        cpu = psutil.cpu_percent(interval=None)
        vm = psutil.virtual_memory()
        rss = proc.memory_info().rss

        ram_used_gb = vm.used / (1024**3)
        ram_total_gb = vm.total / (1024**3)
        proc_rss_gb = rss / (1024**3)

        print(
            f"[util] CPU {cpu:5.1f}% | RAM {ram_used_gb:5.1f}/{ram_total_gb:5.1f} GB | PROC_RSS {proc_rss_gb:5.2f} GB",
            flush=True,
        )

        stop_event.wait(STATS_INTERVAL_S)


def make_blank_like(img: np.ndarray) -> np.ndarray:
    return np.zeros_like(img)


def tile_2x2(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Combine 4 equally-sized images into a 2x2 tile."""
    top = np.hstack((a, b))
    bot = np.hstack((c, d))
    return np.vstack((top, bot))


def group_indices() -> List[List[int]]:
    """
    Map stream index (0..15) to windows:
      win0: 0..3
      win1: 4..7
      win2: 8..11
      win3: 12..15
    """
    return [list(range(w * PER_WINDOW, (w + 1) * PER_WINDOW)) for w in range(WINDOWS)]


def main():
    args = parse_args()
    validate_urls()

    stop_event = threading.Event()
    threading.Thread(target=stats_thread, args=(stop_event,), daemon=True, name="UtilStats").start()

    hwcaps = config.HardwareCaps.from_parsed_args(args)

    stream = create_inference_stream(
        logging_config=logging_utils.get_config_from_args(args),
        hardware_caps=hwcaps,
    )

    # Create 16 pipelines (one per RTSP URL)
    for url in RTSP_URLS:
        stream.add_pipeline(
            network=args.network,
            sources=[url],
            pipe_type="gst",
            rtsp_latency=args.rtsp_latency,
            allow_hardware_codec=args.allow_hardware_codec,
        )

    # Best-effort mapping: ordered by stream_id once available
    ordered_stream_ids: List[int] = []

    # Latest frame per stream_id
    latest_frame: Dict[int, np.ndarray] = {}

    # Rate-limiting composite rendering
    min_dt = 1.0 / max(float(args.render_hz), 0.1)
    last_draw_t = [0.0] * WINDOWS

    try:
        with display.App(
            renderer=args.display,
            opengl=stream.hardware_caps.opengl,
            buffering=not stream.is_single_image(),
        ) as app:
            windows = [app.create_window(f"Group {i}", args.window_size) for i in range(WINDOWS)]
            groups = group_indices()

            def refresh_mapping_and_titles():
                nonlocal ordered_stream_ids
                try:
                    items = sorted(stream.sources.items(), key=lambda kv: kv[0])  # (stream_id, Source)
                    if len(items) >= NUM_STREAMS:
                        ordered_stream_ids = [sid for sid, _ in items[:NUM_STREAMS]]
                        for idx, (sid, src) in enumerate(items[:NUM_STREAMS]):
                            win_idx = idx // PER_WINDOW
                            # show which base URL index this pipeline corresponds to
                            base_idx = idx % 4
                            windows[win_idx].options(
                                sid,
                                title=f"{idx:02d} (base{base_idx}) sid={sid} {src.location}",
                            )
                except Exception:
                    pass

            refresh_mapping_and_titles()

            for frame_result in stream:
                if frame_result.image is None:
                    continue

                latest_frame[frame_result.stream_id] = frame_result.image

                if len(ordered_stream_ids) < NUM_STREAMS:
                    refresh_mapping_and_titles()

                now = time.time()

                # Draw composites for each window
                for wi, idxs in enumerate(groups):
                    if now - last_draw_t[wi] < min_dt:
                        continue
                    last_draw_t[wi] = now

                    if len(ordered_stream_ids) < NUM_STREAMS:
                        continue

                    sids = [ordered_stream_ids[i] for i in idxs]
                    imgs: List[np.ndarray] = []

                    for sid in sids:
                        img = latest_frame.get(sid)
                        if img is None:
                            if latest_frame:
                                img = make_blank_like(next(iter(latest_frame.values())))
                            else:
                                break
                        imgs.append(img)

                    if len(imgs) != 4:
                        continue

                    composite = tile_2x2(imgs[0], imgs[1], imgs[2], imgs[3])

                    # use wi as the display stream_id for the composite
                    windows[wi].show(composite, {}, wi)

                if any(w.is_closed for w in windows):
                    break

            app.run()

    finally:
        stream.stop()
        stop_event.set()

   
