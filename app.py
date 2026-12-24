import asyncio
import base64
import binascii
import logging
import os
import tempfile
import time
import uuid
import sys
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from faster_whisper import WhisperModel


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
    force=True,
)
# Ẩn log rác của thư viện
for name in ("httpx", "httpx2", "faster_whisper"):
    logging.getLogger(name).setLevel(logging.WARNING)
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
logger = logging.getLogger("app")

BASE_DIR = Path(__file__).resolve().parent
HOST = "127.0.0.1"
PORT = 8000
MAX_AUDIO_BYTES = 25 * 1024 * 1024
MODEL_NAME = os.getenv("WHISPER_MODEL", "small")


@lru_cache(maxsize=1)
def get_model() -> WhisperModel:
    logger.info("Đang tải model '%s' (lần đầu có thể lâu)...", MODEL_NAME)
    start = time.perf_counter()
    model = WhisperModel(
        MODEL_NAME,
        device="cpu",
        compute_type="int8",
        download_root=str(Path(sys.prefix) / "models"),
    )
    logger.info("Model sẵn sàng sau %.1fs", time.perf_counter() - start)
    return model


@asynccontextmanager
async def lifespan(_: FastAPI):
    await asyncio.to_thread(get_model)
    logger.info("Server sẵn sàng: http://%s:%d", HOST, PORT)
    yield
    logger.info("Server đã dừng")


app = FastAPI(title="Speech to Text", lifespan=lifespan)


def transcribe_audio(
    audio_bytes: bytes, language: str | None, rid: str
) -> tuple[str, str]:
    audio_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".webm", delete=False) as audio_file:
            audio_path = audio_file.name
            audio_file.write(audio_bytes)

        logger.info("[%s] 3/4 Đang nhận dạng...", rid)
        start = time.perf_counter()
        segments, info = get_model().transcribe(
            audio_path, language=language, vad_filter=True
        )
        logger.info(
            "[%s]     Audio dài %.1fs, ngôn ngữ: %s", rid, info.duration, info.language
        )

        parts = []
        for segment in segments:
            part = segment.text.strip()
            logger.info(
                "[%s]     %.1fs-%.1fs: %s", rid, segment.start, segment.end, part
            )
            parts.append(part)

        logger.info("[%s]     Xử lý xong sau %.1fs", rid, time.perf_counter() - start)
        return " ".join(parts).strip(), info.language
    finally:
        if audio_path is not None:
            os.unlink(audio_path)


async def send_json(websocket: WebSocket, rid: str, payload: dict) -> None:
    if "error" in payload:
        logger.warning("[%s] Trả lỗi: %s", rid, payload["error"])
    else:
        logger.info("[%s] 4/4 Gửi JSON: %s", rid, payload)
    await websocket.send_json(payload)


@app.get("/")
async def home() -> FileResponse:
    logger.info("Trình duyệt mở trang chủ")
    return FileResponse(BASE_DIR / "static" / "index.html")


@app.websocket("/ws/transcribe")
async def transcribe_socket(websocket: WebSocket) -> None:
    rid = uuid.uuid4().hex[:6]
    await websocket.accept()
    logger.info("[%s] Client đã kết nối, chờ dữ liệu...", rid)
    try:
        request = await websocket.receive_json()
        encoded_audio = request.get("audio_base64", "")
        language = request.get("language", "vi")

        if not isinstance(encoded_audio, str) or not encoded_audio:
            await send_json(websocket, rid, {"error": "Không nhận được dữ liệu âm thanh."})
            return
        logger.info(
            "[%s] 1/4 Nhận JSON: language=%s, base64=%.1f KB",
            rid, language, len(encoded_audio) / 1024,
        )
        if len(encoded_audio) > (MAX_AUDIO_BYTES * 4 // 3) + 8:
            await send_json(websocket, rid, {"error": "Bản ghi vượt quá giới hạn 25 MB."})
            return

        try:
            audio_bytes = base64.b64decode(encoded_audio, validate=True)
        except (binascii.Error, ValueError):
            await send_json(websocket, rid, {"error": "Dữ liệu âm thanh không hợp lệ."})
            return

        if not audio_bytes or len(audio_bytes) > MAX_AUDIO_BYTES:
            await send_json(
                websocket, rid, {"error": "Bản ghi rỗng hoặc vượt quá giới hạn 25 MB."}
            )
            return
        logger.info("[%s] 2/4 Giải mã base64: %.1f KB", rid, len(audio_bytes) / 1024)

        if language == "auto":
            language = None
        elif not isinstance(language, str):
            await send_json(websocket, rid, {"error": "Ngôn ngữ không hợp lệ."})
            return

        text, detected_language = await asyncio.to_thread(
            transcribe_audio, audio_bytes, language, rid
        )
        await send_json(websocket, rid, {"text": text, "language": detected_language})
    except WebSocketDisconnect:
        logger.info("[%s] Client ngắt kết nối", rid)
    except Exception:
        logger.exception("[%s] Xử lý thất bại", rid)
        try:
            await send_json(
                websocket, rid, {"error": "Không thể xử lý bản ghi. Hãy thử lại."}
            )
        except (WebSocketDisconnect, RuntimeError):
            pass


if __name__ == "__main__":
    import subprocess
    import sys

    try:
        subprocess.run(
            [
                sys.executable, "-m", "uvicorn", "app:app", "--reload",
                "--host", HOST, "--port", str(PORT),
                "--log-level", "warning", "--no-access-log",
            ],
            cwd=BASE_DIR,
        )
    except KeyboardInterrupt:
        pass