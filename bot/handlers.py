import asyncio
from aiogram import F, Router
from aiogram.filters import Command, CommandStart
from aiogram.types import CallbackQuery, FSInputFile, InlineKeyboardButton, InlineKeyboardMarkup, Message

from bot.audio_beat import analyze_beats_and_cuts, extract_audio_from_video, get_media_duration
from bot.config import settings
from bot.edit_renderer import render_beat_edit
from bot.states import SessionManager

router = Router()
sessions = SessionManager(settings.work_dir)


def build_controls_kb(mode: str, img_count: int, has_audio: bool) -> InlineKeyboardMarkup:
    modes = [
        ("insane_edit", "🤯 Insane Warp"),
        ("tiktok_punch", "🔥 TikTok Punch"),
        ("hard_cuts", "⚡ Hard Cuts"),
        ("smooth_flow", "🌊 Smooth Flow"),
    ]
    mode_row_1 = [
        InlineKeyboardButton(
            text=("✅ " if key == mode else "") + label,
            callback_data=f"mode:{key}",
        )
        for key, label in modes[:2]
    ]
    mode_row_2 = [
        InlineKeyboardButton(
            text=("✅ " if key == mode else "") + label,
            callback_data=f"mode:{key}",
        )
        for key, label in modes[2:]
    ]
    action_row = [
        InlineKeyboardButton(
            text=f"🎬 Собрать эдит ({img_count} фото)" if has_audio else "⚠️ Сначала скинь видео со звуком",
            callback_data="render_edit",
        ),
        InlineKeyboardButton(text="🗑 Сброс", callback_data="reset_session"),
    ]
    return InlineKeyboardMarkup(inline_keyboard=[mode_row_1, mode_row_2, action_row])


@router.message(CommandStart())
async def cmd_start(message: Message) -> None:
    sessions.reset(message.from_user.id)
    await message.answer(
        "Привет! Я делаю **эдиты из картинок под ритм звука из видео** 🎬\n\n"
        "Порядок действий:\n"
        "1. Скинь **видео** со звуком/битом.\n"
        "2. Скинь **фото/картинки** (альбомом или по одной).\n"
        "3. Выбери стиль и нажми **«Собрать эдит»**.\n\n"
        "Команды:\n"
        "• `/text фраза` — текст поверх кадра (`/text off` — убрать)\n"
        "• `/make` — запустить сборку\n"
        "• `/reset` — сбросить сессию"
    )


@router.message(Command("reset"))
async def cmd_reset(message: Message) -> None:
    sessions.reset(message.from_user.id)
    await message.answer("Сессия очищена. Скинь видео со звуком и новые картинки.")


@router.message(Command("text"))
async def cmd_text(message: Message) -> None:
    session = sessions.get_or_create(message.from_user.id)
    parts = (message.text or "").split(maxsplit=1)
    if len(parts) < 2 or parts[1].strip().lower() in {"off", "clear", "нет"}:
        session.caption_text = None
        await message.answer("Текст поверх кадра отключён.")
        return
    session.caption_text = parts[1].strip()[:40]
    await message.answer(f"Установлен текст: <b>{session.caption_text}</b>", parse_mode="HTML")


@router.message(F.video | F.animation | F.document)
async def handle_video_input(message: Message) -> None:
    user_id = message.from_user.id
    session = sessions.get_or_create(user_id)

    file_id = None
    ext = ".mp4"
    if message.video:
        file_id = message.video.file_id
    elif message.animation:
        file_id = message.animation.file_id
    elif message.document and (message.document.mime_type or "").startswith("video/"):
        file_id = message.document.file_id
        if message.document.file_name and "." in message.document.file_name:
            ext = "." + message.document.file_name.rsplit(".", 1)[-1].lower()

    if not file_id:
        return

    status_msg = await message.answer("🎧 Анализирую звук и ритм из видео...")
    try:
        video_path = session.session_dir / f"ref_video{ext}"
        wav_path = session.session_dir / "ref_audio.wav"
        aac_path = session.session_dir / "ref_audio.m4a"

        tg_file = await message.bot.get_file(file_id)
        await message.bot.download_file(tg_file.file_path, destination=video_path)

        dur = await get_media_duration(video_path)
        await extract_audio_from_video(video_path, wav_path, aac_path)

        bpm, cuts, beats = await asyncio.to_thread(
            analyze_beats_and_cuts,
            wav_path,
            settings.max_duration_sec,
            session.effect_mode,
        )

        session.audio_wav = wav_path
        session.audio_src = aac_path
        session.duration_sec = min(dur, settings.max_duration_sec)
        session.bpm = bpm
        session.cut_times = cuts
        session.beat_times = beats

        await status_msg.edit_text(
            f"Звук готов! Нашёл <b>{bpm} BPM</b>, длительность: <b>{session.duration_sec:.1f} сек</b>, "
            f"точек ритма/склеек: <b>{len(cuts) - 1}</b>.\n\n"
            f"Теперь скидывай картинки (загружено фото: <b>{len(session.images)}</b>).",
            parse_mode="HTML",
            reply_markup=build_controls_kb(session.effect_mode, len(session.images), True),
        )
    except Exception as e:
        await status_msg.edit_text(f"Не удалось обработать видео: <code>{e}</code>", parse_mode="HTML")


async def _flush_album_notice(message: Message, user_id: int, group_id: str) -> None:
    await asyncio.sleep(0.8)
    session = sessions.get_or_create(user_id)
    session.album_tasks.pop(group_id, None)
    await message.answer(
        f"Добавил фото в эдит. Всего картинок: <b>{len(session.images)}</b>.",
        parse_mode="HTML",
        reply_markup=build_controls_kb(
            session.effect_mode,
            len(session.images),
            session.audio_src is not None,
        ),
    )


@router.message(F.photo)
async def handle_photo_input(message: Message) -> None:
    user_id = message.from_user.id
    session = sessions.get_or_create(user_id)

    if len(session.images) >= settings.max_images_per_edit:
        await message.answer(f"Достигнут лимит {settings.max_images_per_edit} фото на один эдит.")
        return

    photo = message.photo[-1]
    img_path = session.session_dir / f"img_{len(session.images) + 1:03d}.jpg"
    tg_file = await message.bot.get_file(photo.file_id)
    await message.bot.download_file(tg_file.file_path, destination=img_path)
    session.images.append(img_path)

    if message.media_group_id:
        gid = str(message.media_group_id)
        if gid in session.album_tasks and not session.album_tasks[gid].done():
            session.album_tasks[gid].cancel()
        session.album_tasks[gid] = asyncio.create_task(_flush_album_notice(message, user_id, gid))
    else:
        await message.answer(
            f"Фото сохранено ({len(session.images)} шт.).",
            reply_markup=build_controls_kb(
                session.effect_mode,
                len(session.images),
                session.audio_src is not None,
            ),
        )


@router.callback_query(F.data.startswith("mode:"))
async def cb_change_mode(callback: CallbackQuery) -> None:
    user_id = callback.from_user.id
    session = sessions.get_or_create(user_id)
    new_mode = callback.data.split(":", 1)[1]
    session.effect_mode = new_mode

    if session.audio_wav and session.audio_wav.exists():
        _, cuts, beats = await asyncio.to_thread(
            analyze_beats_and_cuts,
            session.audio_wav,
            settings.max_duration_sec,
            session.effect_mode,
        )
        session.cut_times = cuts
        session.beat_times = beats

    await callback.message.edit_reply_markup(
        reply_markup=build_controls_kb(
            session.effect_mode,
            len(session.images),
            session.audio_src is not None,
        )
    )
    await callback.answer(f"Режим: {new_mode}")


@router.callback_query(F.data == "reset_session")
async def cb_reset(callback: CallbackQuery) -> None:
    sessions.reset(callback.from_user.id)
    await callback.message.edit_text("Сессия сброшена. Скинь видео со звуком и новые фото.")
    await callback.answer()


async def _run_render(message: Message, user_id: int) -> None:
    session = sessions.get_or_create(user_id)
    if not session.audio_src or not session.audio_src.exists():
        await message.answer("Сначала скинь видео, из которого нужно взять звук.")
        return
    if not session.images:
        await message.answer("Сначала скинь хотя бы одно фото.")
        return

    status = await message.answer("🛠 Ставлю сборку эдита в очередь (0%)...")
    out_mp4 = session.session_dir / "final_edit.mp4"

    async def on_progress(pct: int, stage: str) -> None:
        try:
            await status.edit_text(f"🛠 <b>{pct}%</b> — {stage}", parse_mode="HTML")
        except Exception:
            pass

    try:
        await render_beat_edit(
            image_paths=session.images,
            audio_path=session.audio_src,
            cuts=session.cut_times,
            beat_times=session.beat_times,
            out_video_path=out_mp4,
            width=settings.target_width,
            height=settings.target_height,
            fps=settings.fps,
            mode=session.effect_mode,
            caption_text=session.caption_text,
            progress_cb=on_progress,
        )

        await status.delete()
        await message.answer_video(
            video=FSInputFile(out_mp4),
            caption=(
                f"Готово! Стиль: <code>{session.effect_mode}</code> | "
                f"BPM: <b>{session.bpm}</b> | Фото: <b>{len(session.images)}</b>"
            ),
            parse_mode="HTML",
        )
    except Exception as e:
        try:
            await status.edit_text(f"❌ Ошибка при сборке видео: <code>{e}</code>", parse_mode="HTML")
        except Exception:
            await message.answer(f"❌ Ошибка при сборке видео: <code>{e}</code>", parse_mode="HTML")


@router.callback_query(F.data == "render_edit")
async def cb_render(callback: CallbackQuery) -> None:
    await callback.answer()
    await _run_render(callback.message, callback.from_user.id)


@router.message(Command("make"))
async def cmd_make(message: Message) -> None:
    await _run_render(message, message.from_user.id)
