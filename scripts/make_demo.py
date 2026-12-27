"""README'deki demoyu ornek klipten uretir: GIF, web icin mp4 ve kapak karesi.

Klip `examples/maltepe.mp4`, ayar `configs/maltepe.yaml`, yani komut satirinin
yaptigi isin aynisi. Farki yalnizca gorunum: guven degeri ve bilgi paneli
kapali, cunku kucuk boyda okunmuyor ve kare hizi yuk altinda yaniltici.

Kullanim:
    python scripts/make_demo.py
    python scripts/make_demo.py --web ../site/assets/img/otonomarac
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from perception.config import Config  # noqa: E402
from perception.pipeline import PerceptionPipeline  # noqa: E402
from perception.video_io import VideoReader  # noqa: E402


def ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--clip", type=Path, default=ROOT / "examples" / "maltepe.mp4")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "maltepe.yaml")
    parser.add_argument("--gif", type=Path, default=ROOT / "docs" / "assets" / "demo.gif")
    parser.add_argument("--web", type=Path, default=None,
                        help="Verilirse <web>-demo.mp4 ve <web>-poster.jpg de yazilir")
    parser.add_argument("--poster", type=float, default=2.0, help="Kapak karesinin saniyesi")
    args = parser.parse_args(argv)

    config = Config.load(args.config)
    config.detection = replace(config.detection, device="cpu")
    config.visualize = replace(config.visualize, show_conf=False, show_hud=False, font_scale=0.6)
    pipeline = PerceptionPipeline(config)

    with tempfile.TemporaryDirectory() as folder:
        with VideoReader(args.clip, resize_width=config.video.resize_width) as reader:
            fps = reader.output_meta.fps
            pipeline.tracker.configure_for_fps(fps)
            for frame in reader:
                result = pipeline.process_frame(frame)
                cv2.imwrite(f"{folder}/{frame.index:05d}.png", pipeline.render(result))
                for det in result.objects:
                    if det.ttc is not None and det.risk != "yok":
                        print(f"{frame.timestamp:5.2f}s  #{det.track_id} {det.cls_name} "
                              f"{det.distance_m or 0:.0f}m  TTC {det.ttc:.1f}s  {det.risk}")

        frames = ["-framerate", f"{fps:g}", "-i", f"{folder}/%05d.png"]
        ffmpeg(*frames, "-vf", "fps=10,scale=680:-1:flags=area,split[a][b];[a]palettegen=max_colors=128"
               "[p];[b][p]paletteuse=dither=bayer:bayer_scale=4", str(args.gif))
        print(f"-> {args.gif} ({args.gif.stat().st_size / 1e6:.1f} MB)")
        if args.web:
            video = args.web.with_name(args.web.name + "-demo.mp4")
            ffmpeg(*frames, "-vf", "fps=15,scale=840:-2:flags=area", "-c:v", "libx264", "-crf", "27",
                   "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(video))
            image = cv2.imread(f"{folder}/{round(args.poster * fps):05d}.png")
            size = (840, round(image.shape[0] * 840 / image.shape[1]))
            poster = args.web.with_name(args.web.name + "-poster.jpg")
            cv2.imwrite(str(poster), cv2.resize(image, size, interpolation=cv2.INTER_AREA),
                        [cv2.IMWRITE_JPEG_QUALITY, 82])
            print(f"-> {video} ({video.stat().st_size / 1e3:.0f} KB), {poster}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
