import asyncio
import math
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
    """Готовит кадр 9:16 в BGR с акцентом на контраст и чёрный фон как в референсах."""
    with Image.open(img_path) as im:
        im = im.convert("RGB")
        im.thumbnail((1080, 1080), Image.Resampling.BILINEAR)

        if mode in {"insane_edit", "hard_cuts"}:
            im = ImageEnhance.Contrast(im).enhance(1.55)
            im = ImageEnhance.Sharpness(im).enhance(1.3)

        # Глубокий тёмный фон в стиле эдитов из референсов
        bg_ratio = max(width / im.width, height / im.height)
        bg = im.resize(
            (max(1, int(im.width * bg_ratio)), max(1, int(im.height * bg_ratio))),
            Image.Resampling.BILINEAR,
        )
        l_bg = (bg.width - width) // 2
        t_bg = (bg.height - height) // 2
        bg = bg.crop((l_bg, t_bg, l_bg + width, t_bg + height))
        bg_np = cv2.GaussianBlur(np.array(bg), (19, 19), 0)
        bg_dark = 0.12 if mode == "insane_edit" else 0.45
        canvas = np.clip(bg_np.astype(np.float32) * bg_dark, 0, 255).astype(np.uint8)

        # Основной кадр с запасом под трансформации
        overscan = 1.15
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


def _row_streak_effect(img_bgr: np.ndarray, strength: float, phase: float) -> np.ndarray:
    """Быстрый горизонтальный смаз/волна по полосам (как на 00:09 в video_3)."""
    h, w, _ = img_bgr.shape
    out = img_bgr.copy()
    band_h = 8
    num_bands = h // band_h
    for b in range(num_bands):
        y0 = b * band_h
        y1 = min(h, y0 + band_h)
        shift = int(math.sin(b * 0.65 + phase) * 28.0 * strength)
        if shift != 0:
            out[y0:y1] = np.roll(out[y0:y1], shift, axis=1)
    return out


def _perspective_card_effect(img_bgr: np.ndarray, ease: float, sign: float) -> np.ndarray:
    """3D-наклон карточки на чёрном фоне (как на 00:04-00:05, 00:14, 00:18 в video_3)."""
    h, w, _ = img_bgr.shape
    tilt = (1.0 - ease) * sign
    pad_x = w * 0.12
    pad_y = h * 0.10

    src = np.float32([
        [pad_x, pad_y],
        [w - pad_x, pad_y],
        [w - pad_x, h - pad_y],
        [pad_x, h - pad_y],
    ])

    y_shift = tilt * (h * 0.14)
    x_in = abs(tilt) * (w * 0.08)

    if sign >= 0:
        dst = np.float32([
            [pad_x + x_in, pad_y + max(0.0, y_shift)],
            [w - pad_x, pad_y + max(0.0, -y_shift)],
            [w - pad_x, h - pad_y - max(0.0, -y_shift)],
            [pad_x + x_in, h - pad_y - max(0.0, y_shift)],
        ])
    else:
        dst = np.float32([
            [pad_x, pad_y + max(0.0, -y_shift)],
            [w - pad_x - x_in, pad_y + max(0.0, y_shift)],
            [w - pad_x - x_in, h - pad_y - max(0.0, y_shift)],
            [pad_x, h - pad_y - max(0.0, -y_shift)],
        ])

    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(
        img_bgr,
        M,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )


def _circle_medallion_effect(
    cur_bgr: np.ndarray,
    prev_bgr: np.ndarray | None,
    ease: float,
    seg_idx: int,
) -> np.ndarray:
    """Круглый акцентный медальон по центру поверх затемнённого предыдущего кадра (как 00:12/00:17 в video_3)."""
    h, w, _ = cur_bgr.shape
    bg = (
        np.clip(prev_bgr.astype(np.float32) * 0.45, 0, 255).astype(np.uint8)
        if prev_bgr is not None
        else np.zeros_like(cur_bgr)
    )

    zoom = 1.08 + 0.14 * ease
    mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), 3.0 * (1.0 - ease) * (1 if seg_idx % 2 == 0 else -1), zoom)
    zoomed = cv2.warpAffine(cur_bgr, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    radius = int(min(w, h) * (0.24 + 0.14 * ease))
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(mask, (w // 2, h // 2), radius, 255, -1)
    return np.where(mask[:, :, None] == 255, zoomed, bg)


def _split_top_bottom_effect(cur_bgr: np.ndarray, prev_bgr: np.ndarray | None, ease: float) -> np.ndarray:
    """Горизонтальный сплит на два кадра (как на 00:10 в video_2 и 00:13 в video_3)."""
    h, w, _ = cur_bgr.shape
    mid = h // 2
    top_part = cur_bgr[:mid]
    bot_part = prev_bgr[mid:] if prev_bgr is not None else np.zeros_like(cur_bgr[mid:])

    shift_t = int((1.0 - ease) * 24)
    if shift_t != 0:
        top_part = np.roll(top_part, shift_t, axis=1)

    return np.vstack([top_part, bot_part])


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
    pat = seg_idx % 6

    if pat == 0:
        # 3D-карточка вправо/влево
        sign = 1.0 if (seg_idx // 6) % 2 == 0 else -1.0
        frame = _perspective_card_effect(base_bgr, ease, sign)
    elif pat == 1:
        # Круглый медальон на фоне предыдущего кадра
        frame = _circle_medallion_effect(base_bgr, prev_bgr, ease, seg_idx)
    elif pat == 2:
        # Горизонтальный смаз/полосы на старте + зум-панч
        punch = math.exp(-local_t * 14.0) * 0.16 if mode != "smooth_flow" else 0.0
        mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), 0.0, 1.05 + punch + 0.06 * ease)
        frame = cv2.warpAffine(base_bgr, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        if local_t < 0.22 and mode != "smooth_flow":
            streak_str = max(0.0, 1.0 - local_t / 0.22)
            frame = _row_streak_effect(frame, streak_str, local_t * 35.0)
    elif pat == 3:
        # Сплит верх/низ
        frame = _split_top_bottom_effect(base_bgr, prev_bgr, ease)
    elif pat == 4:
        # Обратный 3D-наклон + отъезд
        sign = -1.0 if (seg_idx // 6) % 2 == 0 else 1.0
        frame = _perspective_card_effect(base_bgr, ease, sign)
    else:
        # Резкий зум-панч + боковой сдвиг
        punch = math.exp(-local_t * 15.0) * 0.18 if mode != "smooth_flow" else 0.0
        scale = 1.04 + punch + 0.08 * ease
        tx = (1.0 - ease) * (28.0 if seg_idx % 2 == 0 else -28.0)
        mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), 2.0 * (1.0 - ease), scale)
        mat[0, 2] += tx
        frame = cv2.warpAffine(base_bgr, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    # Микро-шейк и вспышка в первые 75 мс удара
    if local_t < 0.075 and mode != "smooth_flow":
        decay = 1.0 - (local_t / 0.075)
        amp = (10.0 if mode == "insane_edit" else 5.0) * decay
        sx = math.sin(local_t * 165.0) * amp
        sy = math.cos(local_t * 185.0) * amp
        s_mat = np.float32([[1, 0, sx], [0, 1, sy]])
        frame = cv2.warpAffine(frame, s_mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

        if is_beat or mode in {"insane_edit", "hard_cuts"}:
            alpha = (0.32 if mode == "insane_edit" else 0.16) * decay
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
    step_log = max(1, total_frames // 4)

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

            if (i + 1) % step_log == 0 or (i + 1) == total_frames:
                print(f"[renderer] frame {i + 1}/{total_frames}", flush=True)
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
        await progress_cb(40, "Рендерю переходы (3D, круг, полосы, сплит)...")

    ticker_stop = asyncio.Event()

    async def _progress_ticker() -> None:
        pct = 45
        while not ticker_stop.is_set() and pct < 85:
            await asyncio.sleep(3.0)
            if ticker_stop.is_set():
                break
            if progress_cb:
                await progress_cb(pct, "Рендерю кадры и переходы...")
            pct += 10

    ticker_task = asyncio.create_task(_progress_ticker())
    try:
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
    finally:
        ticker_stop.set()
        await ticker_task

    try:
        if progress_cb:
            await progress_cb(90, "Сжимаю в H.264 и накладываю звук...")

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
