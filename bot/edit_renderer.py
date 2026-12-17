import asyncio
import math
import subprocess
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFont
from bot.audio_beat import run_cmd


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _ease_out(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return 1.0 - (1.0 - x) ** 3


def prepare_canvas(img_path: Path, width: int, height: int, mode: str) -> np.ndarray:
    """Готовит кадр 9:16 в формате BGR (для быстрой работы OpenCV)."""
    with Image.open(img_path) as im:
        im = im.convert("RGB")
        im.thumbnail((1080, 1080), Image.Resampling.BILINEAR)

        if mode == "insane_edit":
            im = ImageEnhance.Contrast(im).enhance(1.35)
            im = ImageEnhance.Sharpness(im).enhance(1.25)

        # Размытый фон
        bg_ratio = max(width / im.width, height / im.height)
        bg = im.resize(
            (max(1, int(im.width * bg_ratio)), max(1, int(im.height * bg_ratio))),
            Image.Resampling.BILINEAR,
        )
        l_bg = (bg.width - width) // 2
        t_bg = (bg.height - height) // 2
        bg = bg.crop((l_bg, t_bg, l_bg + width, t_bg + height))
        bg_np = cv2.GaussianBlur(np.array(bg), (21, 21), 0)
        bg_dark = 0.25 if mode == "insane_edit" else 0.55
        canvas = np.clip(bg_np.astype(np.float32) * bg_dark, 0, 255).astype(np.uint8)

        # Основная картинка с запасом под зум и повороты
        overscan = 1.18
        fg_ratio = min((width * overscan) / im.width, (height * overscan) / im.height)
        nw = max(1, int(im.width * fg_ratio))
        nh = max(1, int(im.height * fg_ratio))
        fg = im.resize((nw, nh), Image.Resampling.BILINEAR)
        fg_np = np.array(fg)

        x0 = (width - nw) // 2
        y0 = (height - nh) // 2
        sx0 = max(0, -x0)
        sy0 = max(0, -y0)
        dx0 = max(0, x0)
        dy0 = max(0, y0)
        cw = min(nw - sx0, width - dx0)
        ch = min(nh - sy0, height - dy0)
        if cw > 0 and ch > 0:
            canvas[dy0 : dy0 + ch, dx0 : dx0 + cw] = fg_np[sy0 : sy0 + ch, sx0 : sx0 + cw]

        return cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)


def make_frame(
    base_bgr: np.ndarray,
    prev_bgr: np.ndarray | None,
    local_t: float,
    seg_dur: float,
    seg_idx: int,
    mode: str,
    is_beat: bool,
    caption: str | None,
) -> np.ndarray:
    h, w, _ = base_bgr.shape
    prog = min(1.0, max(0.0, local_t / max(seg_dur, 1e-4)))
    ease = _ease_out(prog)
    pat = seg_idx % 5

    if pat == 0:
        # Резкий зум-панч с лёгким наклоном
        punch = math.exp(-local_t * 14.0) * 0.16 if mode != "smooth_flow" else 0.0
        scale = 1.04 + punch + 0.08 * ease
        angle = 2.5 * (1.0 - ease) * (1 if seg_idx % 2 == 0 else -1)
        mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, scale)
        frame = cv2.warpAffine(base_bgr, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    elif pat == 1 and prev_bgr is not None and mode != "smooth_flow":
        # Раскрывающийся круглый переход
        r_ratio = 0.15 + 1.2 * _ease_out(min(1.0, local_t / max(0.12, seg_dur * 0.6)))
        max_r = int(math.hypot(w * 0.5, h * 0.5) * r_ratio)
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(mask, (w // 2, h // 2), max_r, 255, -1)
        frame = np.where(mask[:, :, None] == 255, base_bgr, prev_bgr)
    elif pat == 2:
        # 3D-перспективный наклон (карточка)
        yaw = (22.0 if seg_idx % 2 == 0 else -22.0) * (1.0 - ease)
        off = math.tan(math.radians(yaw)) * (w * 0.18)
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        dst = np.float32([
            [max(0.0, off), max(0.0, abs(off) * 0.2)],
            [w - max(0.0, -off), max(0.0, abs(off) * 0.2)],
            [w - max(0.0, -off), h - max(0.0, abs(off) * 0.2)],
            [max(0.0, off), h - max(0.0, abs(off) * 0.2)],
        ])
        M = cv2.getPerspectiveTransform(src, dst)
        frame = cv2.warpPerspective(base_bgr, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    elif pat == 3:
        # Отъезд с боковым сдвигом (slide)
        scale = 1.15 - 0.10 * ease
        tx = (1.0 - ease) * (35.0 if seg_idx % 2 == 0 else -35.0)
        mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), 0.0, scale)
        mat[0, 2] += tx
        frame = cv2.warpAffine(base_bgr, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    else:
        # Пульсация
        pulse = abs(math.sin(prog * math.pi)) * (0.10 if mode != "smooth_flow" else 0.04)
        scale = 1.04 + pulse
        mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), 0.0, scale)
        frame = cv2.warpAffine(base_bgr, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    # Быстрый шейк и вспышка в первые 80 мс удара
    if local_t < 0.08 and mode != "smooth_flow":
        decay = 1.0 - (local_t / 0.08)
        amp = (9.0 if mode == "insane_edit" else 5.0) * decay
        sx = math.sin(local_t * 160.0) * amp
        sy = math.cos(local_t * 180.0) * amp
        s_mat = np.float32([[1, 0, sx], [0, 1, sy]])
        frame = cv2.warpAffine(frame, s_mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

        if is_beat or mode in {"insane_edit", "hard_cuts"}:
            alpha = (0.30 if mode == "insane_edit" else 0.18) * decay
            frame = cv2.convertScaleAbs(frame, alpha=1.0, beta=int(255 * alpha))

    if caption:
        pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil)
        font = _load_font(34)
        bbox = draw.textbbox((0, 0), caption, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        x, y = (w - tw) // 2, int(h * 0.78) - th // 2
        for dx, dy in ((-2, 0), (2, 0), (0, -2), (0, 2)):
            draw.text((x + dx, y + dy), caption, font=font, fill=(0, 0, 0))
        draw.text((x, y), caption, font=font, fill=(255, 255, 255))
        frame = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

    return frame


def _encode_video_sync(
    bases: list[np.ndarray],
    cuts: list[float],
    beat_times: list[float],
    out_silent: Path,
    width: int,
    height: int,
    fps: int,
    mode: str,
    caption: str | None,
) -> int:
    total_dur = cuts[-1]
    total_frames = max(1, int(round(total_dur * fps)))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_silent), fourcc, float(fps), (width, height))
    if not writer.isOpened():
        raise RuntimeError("Не удалось открыть VideoWriter для записи кадров.")

    seg_idx = 0
    num_segs = len(cuts) - 1
    beat_set = set(round(b, 1) for b in beat_times)
    prev_frame: np.ndarray | None = None

    try:
        for i in range(total_frames):
            t = i / fps
            while seg_idx < num_segs - 1 and t >= cuts[seg_idx + 1]:
                seg_idx += 1

            seg_start = cuts[seg_idx]
            seg_end = cuts[seg_idx + 1]
            seg_dur = max(0.05, seg_end - seg_start)
            local_t = max(0.0, t - seg_start)

            frame_bgr = make_frame(
                base_bgr=bases[seg_idx % len(bases)],
                prev_bgr=prev_frame,
                local_t=local_t,
                seg_dur=seg_dur,
                seg_idx=seg_idx,
                mode=mode,
                is_beat=round(seg_start, 1) in beat_set,
                caption=caption,
            )
            writer.write(frame_bgr)

            if i + 1 < total_frames and ((i + 1) / fps) >= cuts[min(seg_idx + 1, num_segs)]:
                prev_frame = frame_bgr
    finally:
        writer.release()

    return total_frames


async def render_beat_edit(
    image_paths: list[Path],
    audio_path: Path,
    cuts: list[float],
    beat_times: list[float],
    out_video_path: Path,
    width: int = 540,
    height: int = 960,
    fps: int = 24,
    mode: str = "insane_edit",
    caption_text: str | None = None,
    progress_cb=None,
) -> None:
    if not image_paths:
        raise ValueError("Нет изображений для рендера.")

    if progress_cb:
        await progress_cb(15, "Готовлю картинки...")

    bases = await asyncio.to_thread(
        lambda: [prepare_canvas(p, width, height, mode) for p in image_paths]
    )

    temp_silent = out_video_path.with_name("silent_tmp.mp4")

    if progress_cb:
        await progress_cb(40, "Рендерю видео и переходы...")

    await asyncio.to_thread(
        _encode_video_sync,
        bases,
        cuts,
        beat_times,
        temp_silent,
        width,
        height,
        fps,
        mode,
        caption_text,
    )

    try:
        if progress_cb:
            await progress_cb(85, "Сжимаю в H.264 и накладываю звук...")

        code, _, err = await run_cmd([
            "ffmpeg", "-y",
            "-i", str(temp_silent),
            "-i", str(audio_path),
            "-map", "0:v:0",
            "-map", "1:a:0",
            "-c:v", "libx264",
            "-preset", "ultrafast",
            "-crf", "24",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-b:a", "128k",
            "-shortest",
            "-movflags", "+faststart",
            str(out_video_path),
        ])
        if code != 0:
            raise RuntimeError(f"ffmpeg ошибка: {err[-300:]}")

        if progress_cb:
            await progress_cb(100, "Готово, отправляю!")
    finally:
        if temp_silent.exists():
            temp_silent.unlink(missing_ok=True)
