import asyncio
import math
from collections.abc import Awaitable, Callable
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFont
from bot.audio_beat import run_cmd

ProgressCallback = Callable[[int, str], Awaitable[None]]


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _ease_out_cubic(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return 1.0 - (1.0 - x) ** 3


def _ease_in_out_sine(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return -(math.cos(math.pi * x) - 1.0) / 2.0


@lru_cache(maxsize=48)
def _cached_warp_maps(
    width: int,
    height: int,
    strength_q: int,
    mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    strength = strength_q / 100.0
    y_idx, x_idx = np.indices((height, width), dtype=np.float32)
    cx, cy = width * 0.5, height * 0.5
    nx = (x_idx - cx) / max(cx, 1.0)
    ny = (y_idx - cy) / max(cy, 1.0)

    if mode == "wave_h":
        wave = np.sin(ny * math.pi * 6.0 + strength * 8.0) * (14.0 * strength)
        map_x = np.clip(x_idx + wave, 0, width - 1).astype(np.float32)
        map_y = np.clip(y_idx + np.cos(nx * math.pi * 4.0) * (6.0 * strength), 0, height - 1).astype(np.float32)
        return map_x, map_y

    if mode == "scan_tear":
        band = np.floor(y_idx / 12.0)
        shift = np.sin(band * 1.7 + strength * 12.0) * (22.0 * strength)
        map_x = np.clip(x_idx + shift, 0, width - 1).astype(np.float32)
        map_y = y_idx.astype(np.float32)
        return map_x, map_y

    r2 = nx * nx + ny * ny
    k = strength if mode == "pinch" else -strength
    factor = 1.0 + k * r2
    map_x = np.clip(cx + nx * factor * cx, 0, width - 1).astype(np.float32)
    map_y = np.clip(cy + ny * factor * cy, 0, height - 1).astype(np.float32)
    return map_x, map_y


def build_lens_maps(width: int, height: int, strength: float, mode: str = "pinch") -> tuple[np.ndarray, np.ndarray]:
    return _cached_warp_maps(width, height, int(round(strength * 100)), mode)


def prepare_base_canvas(img_path: Path, width: int, height: int, mode: str = "insane_edit") -> np.ndarray:
    with Image.open(img_path) as im:
        im = im.convert("RGB")
        # Ограничиваем входное фото перед ресайзом, чтобы не тратить память на гигантские картинки
        im.thumbnail((1600, 1600), Image.Resampling.BILINEAR)

        if mode == "insane_edit":
            im = ImageEnhance.Contrast(im).enhance(1.55)
            im = ImageEnhance.Sharpness(im).enhance(1.35)

        bg_ratio = max(width / im.width, height / im.height)
        bg = im.resize(
            (max(1, int(im.width * bg_ratio)), max(1, int(im.height * bg_ratio))),
            Image.Resampling.BILINEAR,
        )
        left_bg = (bg.width - width) // 2
        top_bg = (bg.height - height) // 2
        bg = bg.crop((left_bg, top_bg, left_bg + width, top_bg + height))

        bg_dark = 0.22 if mode == "insane_edit" else 0.62
        bg_np = cv2.GaussianBlur(np.array(bg), (25, 25), 0)
        bg_np = np.clip(bg_np.astype(np.float32) * bg_dark, 0, 255).astype(np.uint8)

        overscan = 1.24 if mode == "insane_edit" else 1.16
        fg_ratio = min((width * overscan) / im.width, (height * overscan) / im.height)
        new_w = max(1, int(im.width * fg_ratio))
        new_h = max(1, int(im.height * fg_ratio))
        fg = im.resize((new_w, new_h), Image.Resampling.BILINEAR)
        fg_np = np.array(fg)

        canvas = bg_np
        x0 = (width - new_w) // 2
        y0 = (height - new_h) // 2

        src_x0 = max(0, -x0)
        src_y0 = max(0, -y0)
        dst_x0 = max(0, x0)
        dst_y0 = max(0, y0)
        copy_w = min(new_w - src_x0, width - dst_x0)
        copy_h = min(new_h - src_y0, height - dst_y0)

        if copy_w > 0 and copy_h > 0:
            canvas[dst_y0 : dst_y0 + copy_h, dst_x0 : dst_x0 + copy_w] = fg_np[
                src_y0 : src_y0 + copy_h, src_x0 : src_x0 + copy_w
            ]

        return canvas


def apply_perspective_card(
    img_rgb: np.ndarray,
    progress: float,
    yaw_deg: float,
    pitch_deg: float,
    zoom: float,
    dx: float,
    dy: float,
) -> np.ndarray:
    h, w, _ = img_rgb.shape
    ease = _ease_out_cubic(progress)

    cur_yaw = yaw_deg * (1.0 - ease)
    cur_pitch = pitch_deg * (1.0 - ease)
    cur_zoom = zoom * (0.92 + 0.14 * ease)

    margin_x = w * (1.0 - 1.0 / max(cur_zoom, 0.5)) * 0.5
    margin_y = h * (1.0 - 1.0 / max(cur_zoom, 0.5)) * 0.5

    src_pts = np.float32([
        [margin_x + dx, margin_y + dy],
        [w - margin_x + dx, margin_y + dy],
        [w - margin_x + dx, h - margin_y + dy],
        [margin_x + dx, h - margin_y + dy],
    ])

    yaw_offset = math.tan(math.radians(max(-35.0, min(35.0, cur_yaw)))) * (w * 0.22)
    pitch_offset = math.tan(math.radians(max(-35.0, min(35.0, cur_pitch)))) * (h * 0.16)

    dst_pts = np.float32([
        [margin_x + max(0.0, yaw_offset), margin_y + max(0.0, pitch_offset)],
        [w - margin_x - max(0.0, -yaw_offset), margin_y + max(0.0, -pitch_offset)],
        [w - margin_x - max(0.0, -yaw_offset), h - margin_y - max(0.0, -pitch_offset)],
        [margin_x + max(0.0, yaw_offset), h - margin_y - max(0.0, pitch_offset)],
    ])

    matrix = cv2.getPerspectiveTransform(src_pts, dst_pts)
    return cv2.warpPerspective(
        img_rgb,
        matrix,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )


def apply_circle_mask_transition(
    img_rgb: np.ndarray,
    prev_rgb: np.ndarray,
    local_t: float,
    seg_dur: float,
) -> np.ndarray:
    h, w, _ = img_rgb.shape
    span = min(0.28, max(0.10, seg_dur * 0.65))
    t_norm = min(1.0, max(0.0, local_t / span))
    radius_ratio = 0.16 + 1.15 * _ease_out_cubic(t_norm)
    max_r = math.hypot(w * 0.5, h * 0.5) * radius_ratio

    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(mask, (w // 2, h // 2), int(max_r), 255, -1)

    mask_blur = cv2.GaussianBlur(mask, (11, 11), 0).astype(np.float32) / 255.0
    mask_3c = mask_blur[:, :, None]

    out = img_rgb.astype(np.float32) * mask_3c + prev_rgb.astype(np.float32) * (1.0 - mask_3c)
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_segment_frame(
    base_rgb: np.ndarray,
    prev_rgb: np.ndarray | None,
    local_t: float,
    seg_dur: float,
    effect_idx: int,
    mode: str,
    is_beat_hit: bool,
    caption_text: str | None,
) -> np.ndarray:
    h, w, _ = base_rgb.shape
    progress = min(1.0, max(0.0, local_t / max(seg_dur, 1e-4)))
    pattern = effect_idx % 6

    frame = base_rgb

    if pattern == 0:
        punch = math.exp(-local_t * 15.0) * 0.16 if mode != "smooth_flow" else 0.0
        frame = apply_perspective_card(
            frame,
            progress=progress,
            yaw_deg=24.0 if effect_idx % 12 == 0 else -24.0,
            pitch_deg=6.0,
            zoom=1.06 + punch,
            dx=-14.0 * progress,
            dy=0.0,
        )
    elif pattern == 1 and prev_rgb is not None and mode != "smooth_flow":
        zoom_in = 1.02 + 0.10 * _ease_out_cubic(progress)
        center = (w / 2.0, h / 2.0)
        mat = cv2.getRotationMatrix2D(center, 0.0, zoom_in)
        zoomed = cv2.warpAffine(frame, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        frame = apply_circle_mask_transition(zoomed, prev_rgb, local_t, seg_dur)
    elif pattern == 2 and mode in {"insane_edit", "hard_cuts"}:
        amp = max(0.0, 1.0 - local_t / 0.24)
        if amp > 0.01:
            warp_kind = "scan_tear" if (effect_idx // 6) % 2 == 0 else "wave_h"
            mx, my = build_lens_maps(w, h, strength=amp, mode=warp_kind)
            frame = cv2.remap(frame, mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    elif pattern == 3 and mode in {"insane_edit", "tiktok_punch"}:
        pulse = math.sin(min(1.0, local_t / 0.22) * math.pi) * 0.35
        if pulse > 0.01:
            lens_mode = "pinch" if (effect_idx // 6) % 2 == 0 else "bulge"
            mx, my = build_lens_maps(w, h, strength=pulse, mode=lens_mode)
            frame = cv2.remap(frame, mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    elif pattern == 4:
        frame = apply_perspective_card(
            frame,
            progress=progress,
            yaw_deg=-18.0,
            pitch_deg=-14.0,
            zoom=1.14 - 0.08 * _ease_in_out_sine(progress),
            dx=16.0 * (0.5 - progress),
            dy=-14.0 * (0.5 - progress),
        )
    else:
        punch = math.exp(-local_t * 14.0) * 0.14 if mode != "smooth_flow" else 0.0
        scale = 1.05 + punch + 0.07 * progress
        tx = -18.0 * (1.0 - progress)
        ty = 12.0 * (0.5 - progress)
        angle = 2.0 * math.sin(progress * math.pi)
        center = (w / 2.0, h / 2.0)
        mat = cv2.getRotationMatrix2D(center, angle, scale)
        mat[0, 2] += tx
        mat[1, 2] += ty
        frame = cv2.warpAffine(frame, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    flash_alpha = 0.0
    if local_t < 0.085 and mode != "smooth_flow":
        decay = 1.0 - (local_t / 0.085)
        flash_power = 0.36 if mode == "insane_edit" else (0.25 if mode == "hard_cuts" or is_beat_hit else 0.12)
        flash_alpha = flash_power * decay

        shake_amp = (10.0 if mode == "insane_edit" else 6.0) * decay
        sx = math.sin(local_t * 155.0) * shake_amp
        sy = math.cos(local_t * 175.0) * shake_amp
        s_mat = np.float32([[1, 0, sx], [0, 1, sy]])
        frame = cv2.warpAffine(frame, s_mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    if flash_alpha > 0.005:
        white = np.full_like(frame, 255, dtype=np.uint8)
        frame = cv2.addWeighted(frame, 1.0 - flash_alpha, white, flash_alpha, 0)

    if caption_text:
        pil_img = Image.fromarray(frame)
        draw = ImageDraw.Draw(pil_img)
        font = _load_font(44)
        bbox = draw.textbbox((0, 0), caption_text, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        x_text = (w - tw) // 2
        y_text = int(h * 0.78) - th // 2

        for dx_o in (-2, 0, 2):
            for dy_o in (-2, 0, 2):
                if dx_o or dy_o:
                    draw.text((x_text + dx_o, y_text + dy_o), caption_text, font=font, fill=(0, 0, 0))
        draw.text((x_text, y_text), caption_text, font=font, fill=(255, 255, 255))
        frame = np.array(pil_img)

    return frame


def _render_all_frames_to_file(
    prepared_bases: list[np.ndarray],
    cuts: list[float],
    beat_times: list[float],
    temp_silent_mp4: Path,
    width: int,
    height: int,
    fps: int,
    mode: str,
    caption_text: str | None,
    total_frames: int,
) -> None:
    """Рендерит все кадры в одном потоке напрямую в ffmpeg."""
    import subprocess

    ff_proc = subprocess.Popen(
        [
            "ffmpeg", "-y",
            "-threads", "2",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-s", f"{width}x{height}",
            "-pix_fmt", "rgb24",
            "-r", str(fps),
            "-i", "-",
            "-c:v", "libx264",
            "-preset", "ultrafast",
            "-crf", "23",
            "-pix_fmt", "yuv420p",
            str(temp_silent_mp4),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )

    seg_idx = 0
    num_segs = len(cuts) - 1
    beat_set = set(round(b, 1) for b in beat_times)
    prev_frame: np.ndarray | None = None

    try:
        assert ff_proc.stdin is not None
        for frame_i in range(total_frames):
            t = frame_i / fps
            while seg_idx < num_segs - 1 and t >= cuts[seg_idx + 1]:
                seg_idx += 1

            seg_start = cuts[seg_idx]
            seg_end = cuts[seg_idx + 1]
            seg_dur = max(0.05, seg_end - seg_start)
            local_t = max(0.0, t - seg_start)

            img_canvas = prepared_bases[seg_idx % len(prepared_bases)]
            is_beat_hit = round(seg_start, 1) in beat_set

            frame_rgb = apply_segment_frame(
                img_canvas,
                prev_frame,
                local_t,
                seg_dur,
                seg_idx,
                mode,
                is_beat_hit,
                caption_text,
            )

            ff_proc.stdin.write(frame_rgb.tobytes())

            if frame_i + 1 < total_frames and ((frame_i + 1) / fps) >= cuts[min(seg_idx + 1, num_segs)]:
                prev_frame = frame_rgb.copy()

        ff_proc.stdin.close()
        _, ff_err = ff_proc.communicate(timeout=180)
        if ff_proc.returncode != 0:
            err_txt = (ff_err or b"").decode(errors="ignore")[-400:]
            raise RuntimeError(f"Ошибка кодирования видео ffmpeg: {err_txt}")
    except Exception:
        ff_proc.kill()
        ff_proc.wait()
        raise


async def render_beat_edit(
    image_paths: list[Path],
    audio_path: Path,
    cuts: list[float],
    beat_times: list[float],
    out_video_path: Path,
    width: int = 720,
    height: int = 1280,
    fps: int = 24,
    mode: str = "insane_edit",
    caption_text: str | None = None,
    progress_cb: ProgressCallback | None = None,
) -> None:
    if not image_paths:
        raise ValueError("Нет изображений для рендера эдита.")

    if progress_cb:
        await progress_cb(15, "Готовлю фото и эффекты...")

    prepared_bases = await asyncio.to_thread(
        lambda: [prepare_base_canvas(p, width, height, mode=mode) for p in image_paths]
    )
    total_duration = cuts[-1]
    total_frames = max(1, int(round(total_duration * fps)))
    temp_silent_mp4 = out_video_path.with_name("silent_edit.mp4")

    if progress_cb:
        await progress_cb(35, f"Рендерю {total_frames} кадров...")

    ticker_stop = asyncio.Event()

    async def _progress_ticker() -> None:
        pct = 40
        while not ticker_stop.is_set() and pct < 85:
            await asyncio.sleep(3.0)
            if ticker_stop.is_set():
                break
            if progress_cb:
                await progress_cb(pct, "Считаю переходы и кадры...")
            pct += 10

    ticker_task = asyncio.create_task(_progress_ticker())
    try:
        await asyncio.to_thread(
            _render_all_frames_to_file,
            prepared_bases,
            cuts,
            beat_times,
            temp_silent_mp4,
            width,
            height,
            fps,
            mode,
            caption_text,
            total_frames,
        )
    finally:
        ticker_stop.set()
        await ticker_task

    try:
        if progress_cb:
            await progress_cb(90, "Склеиваю видео со звуком...")

        mux_code, _, mux_err = await run_cmd([
            "ffmpeg", "-y",
            "-i", str(temp_silent_mp4),
            "-i", str(audio_path),
            "-map", "0:v:0",
            "-map", "1:a:0",
            "-c:v", "copy",
            "-c:a", "aac",
            "-b:a", "160k",
            "-shortest",
            "-movflags", "+faststart",
            str(out_video_path),
        ])
        if mux_code != 0:
            raise RuntimeError(f"Ошибка склейки со звуком: {mux_err[-400:]}")

        if progress_cb:
            await progress_cb(100, "Готово, отправляю видео...")
    finally:
        if temp_silent_mp4.exists():
            temp_silent_mp4.unlink(missing_ok=True)
