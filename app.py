from __future__ import annotations

import logging
import os
import re
import shutil
import threading
import time
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import yt_dlp
import uvicorn
from fastapi import FastAPI, HTTPException, Query
from yt_dlp import YoutubeDL
from yt_dlp.utils import DownloadError


# ============================================================
# LOGGING
# ============================================================

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("media-api")


# ============================================================
# CONFIGURATION
# ============================================================

APP_NAME = "Media Extraction API"
APP_VERSION = "2.1.0"

PORT = int(os.getenv("SERVER_PORT", os.getenv("PORT", "2043")))

CACHE_DIR = Path(os.getenv("YTDLP_CACHE_DIR", "/tmp/yt-dlp-cache"))
COOKIE_FILE = Path(os.getenv("YOUTUBE_COOKIE_FILE", "/tmp/youtube-cookies.txt"))

# Keep this short: YouTube stream URLs are signed and can expire.
RESULT_CACHE_TTL = max(0, int(os.getenv("RESULT_CACHE_TTL", "15")))
RESULT_CACHE_MAX_ITEMS = max(1, int(os.getenv("RESULT_CACHE_MAX_ITEMS", "128")))

# A single yt-dlp extraction at a time is a safe default for a 1-vCPU instance.
# Increase only after load testing memory, CPU and YouTube rate limits.
MAX_CONCURRENT_EXTRACTIONS = max(
    1, int(os.getenv("MAX_CONCURRENT_EXTRACTIONS", "1"))
)
EXTRACTION_SEMAPHORE = threading.BoundedSemaphore(
    MAX_CONCURRENT_EXTRACTIONS
)

# The default follows the requested fast-client strategy. You can override it
# in Vercel Environment Variables if a client stops returning usable formats.
PLAYER_CLIENTS = os.getenv("YT_PLAYER_CLIENTS", "android,ios").strip()
SOCKET_TIMEOUT = max(5, int(os.getenv("YTDLP_SOCKET_TIMEOUT", "12")))

# Node must be installed during the build/deployment, not downloaded at runtime.
# yt-dlp needs a supported JS runtime for full YouTube signature support.
NODE_PATH = os.getenv("NODE_PATH") or shutil.which("node")
NODE_READY = bool(NODE_PATH and Path(NODE_PATH).exists())

CACHE_LOCK = threading.Lock()
RESULT_CACHE: OrderedDict[str, tuple[float, dict]] = OrderedDict()


# ============================================================
# URL AND CACHE HELPERS
# ============================================================

def extract_video_id(url: str) -> str | None:
    """Return a stable YouTube video ID for supported URL shapes."""
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()

    if host == "youtu.be" or host.endswith(".youtu.be"):
        return parsed.path.strip("/").split("/")[0] or None

    if host == "youtube.com" or host.endswith(".youtube.com"):
        if parsed.path == "/watch":
            return parse_qs(parsed.query).get("v", [None])[0]

        match = re.match(r"^/(?:shorts|embed|live)/([^/?]+)", parsed.path)
        if match:
            return match.group(1)

    return None


def validate_url(url: str) -> str:
    try:
        parsed = urlparse(url)
        host = (parsed.hostname or "").lower()

        valid_host = (
            host == "youtube.com"
            or host.endswith(".youtube.com")
            or host == "youtu.be"
            or host.endswith(".youtu.be")
        )

        if parsed.scheme not in ("http", "https") or not valid_host:
            raise ValueError

        video_id = extract_video_id(url)
        if not video_id:
            raise ValueError

        return video_id

    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail="Only valid YouTube video URLs are supported.",
        ) from exc


def get_cached_result(video_id: str) -> dict | None:
    if RESULT_CACHE_TTL <= 0:
        return None

    now = time.monotonic()
    with CACHE_LOCK:
        item = RESULT_CACHE.get(video_id)
        if not item:
            return None

        created_at, payload = item
        if now - created_at > RESULT_CACHE_TTL:
            RESULT_CACHE.pop(video_id, None)
            return None

        RESULT_CACHE.move_to_end(video_id)
        # Return a shallow copy so the endpoint can add cache metadata safely.
        return dict(payload)


def put_cached_result(video_id: str, payload: dict) -> None:
    if RESULT_CACHE_TTL <= 0:
        return

    with CACHE_LOCK:
        RESULT_CACHE[video_id] = (time.monotonic(), dict(payload))
        RESULT_CACHE.move_to_end(video_id)

        while len(RESULT_CACHE) > RESULT_CACHE_MAX_ITEMS:
            RESULT_CACHE.popitem(last=False)


# ============================================================
# COOKIES
# ============================================================

def get_cookie_file() -> str | None:
    """
    Read Netscape-format cookies from YOUTUBE_COOKIES.
    Never hardcode account cookies in source code.
    """
    cookie_data = os.getenv("YOUTUBE_COOKIES", "").strip()

    if not cookie_data:
        try:
            COOKIE_FILE.unlink(missing_ok=True)
        except OSError:
            pass
        return None

    if not cookie_data.startswith(
        ("# Netscape HTTP Cookie File", "# HTTP Cookie File")
    ):
        raise HTTPException(
            status_code=500,
            detail="Invalid YOUTUBE_COOKIES format. Use Netscape cookies.txt.",
        )

    try:
        COOKIE_FILE.parent.mkdir(parents=True, exist_ok=True)
        COOKIE_FILE.write_text(cookie_data + "\n", encoding="utf-8")
        COOKIE_FILE.chmod(0o600)
        return str(COOKIE_FILE)
    except OSError as exc:
        logger.exception("Cookie file preparation failed")
        raise HTTPException(
            status_code=500,
            detail="Could not prepare cookie file.",
        ) from exc


# ============================================================
# YT-DLP OPTIONS
# ============================================================

def build_ydl_options() -> dict:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    options = {
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "noplaylist": True,
        "skip_download": True,

        # Keep retries low for API latency. Raise these if reliability matters
        # more than response time on your hosting/network.
        "extractor_retries": 1,
        "retries": 1,
        "fragment_retries": 1,
        "socket_timeout": SOCKET_TIMEOUT,

        "cachedir": str(CACHE_DIR),

        # Keep DASH enabled: YouTube commonly exposes separate high-quality
        # video/audio streams through DASH. HLS and translated subtitles are
        # not needed for this API's direct HTTP(S) stream selection.
        "extractor_args": {
            "youtube": {
                "player_client": PLAYER_CLIENTS.split(","),
                "skip": ["hls", "translated_subs"],
            }
        },

        "http_headers": {
            "User-Agent": (
                "Mozilla/5.0 (Linux; Android 14) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/131.0.0.0 Mobile Safari/537.36"
            ),
            "Accept-Language": "en-US,en;q=0.9",
        },
    }

    if NODE_READY:
        options["js_runtimes"] = {
            "node": {"path": NODE_PATH}
        }
        # yt-dlp uses EJS for YouTube JavaScript challenge solving.
        options["remote_components"] = ["ejs:github"]

    cookie_file = get_cookie_file()
    if cookie_file:
        options["cookiefile"] = cookie_file

    return options


# ============================================================
# FORMAT HELPERS
# ============================================================

def has_video(fmt: dict) -> bool:
    codec = fmt.get("vcodec")
    return bool(codec and codec != "none")


def has_audio(fmt: dict) -> bool:
    codec = fmt.get("acodec")
    return bool(codec and codec != "none")


def is_direct_stream(fmt: dict) -> bool:
    return fmt.get("protocol") in ("https", "http")


def stream_protocol_score(fmt: dict) -> int:
    protocol = fmt.get("protocol")
    if protocol == "https":
        return 3
    if protocol == "http":
        return 2
    if protocol in ("http_dash_segments", "dash"):
        return 1
    return 0


def format_score(fmt: dict, media_type: str) -> tuple:
    protocol_score = stream_protocol_score(fmt)
    filesize = fmt.get("filesize") or fmt.get("filesize_approx") or 0

    if media_type == "video":
        return (
            fmt.get("height") or 0,
            fmt.get("fps") or 0,
            fmt.get("vbr") or fmt.get("tbr") or 0,
            protocol_score,
            filesize,
        )

    if media_type == "audio":
        return (
            fmt.get("abr") or fmt.get("tbr") or 0,
            fmt.get("asr") or 0,
            fmt.get("audio_channels") or 0,
            protocol_score,
            filesize,
        )

    return (
        fmt.get("height") or 0,
        fmt.get("fps") or 0,
        fmt.get("vbr") or fmt.get("tbr") or 0,
        fmt.get("abr") or 0,
        protocol_score,
        filesize,
    )


def select_best_format(formats: list[dict], media_type: str) -> dict | None:
    candidates = []

    for fmt in formats:
        if not fmt.get("url") or fmt.get("has_drm"):
            continue

        video = has_video(fmt)
        audio = has_audio(fmt)

        if media_type == "video" and video and not audio:
            # Return a direct media URL, not an HLS playlist or DASH manifest.
            if is_direct_stream(fmt):
                candidates.append(fmt)

        elif media_type == "audio" and audio and not video:
            candidates.append(fmt)

        elif media_type == "combined" and video and audio:
            candidates.append(fmt)

    if not candidates:
        return None

    if media_type != "video":
        direct = [fmt for fmt in candidates if is_direct_stream(fmt)]
        if direct:
            candidates = direct

    return max(candidates, key=lambda fmt: format_score(fmt, media_type))


def stream_info(fmt: dict | None, media_type: str) -> dict | None:
    if not fmt:
        return None

    if media_type == "audio":
        bitrate = fmt.get("abr") or fmt.get("tbr")
        quality = (
            "high" if bitrate and bitrate >= 128
            else "medium" if bitrate and bitrate >= 96
            else "low" if bitrate
            else fmt.get("format_note") or "unknown"
        )
    else:
        height = fmt.get("height")
        quality = f"{height}p" if height else fmt.get("format_note") or "unknown"

    result = {
        "url": fmt.get("url"),
        "format_id": fmt.get("format_id"),
        "ext": fmt.get("ext"),
        "quality": quality,
    }

    if media_type == "audio":
        result["bitrate"] = fmt.get("abr") or fmt.get("tbr")
    elif media_type == "video":
        result["width"] = fmt.get("width")
        result["height"] = fmt.get("height")

    return result


# ============================================================
# VIDEO EXTRACTION
# ============================================================

def extract_video(url: str, video_id: str) -> dict:
    started = time.perf_counter()
    options = build_ydl_options()

    # Do not share one YoutubeDL instance between requests. It has mutable
    # per-extraction state and is not intended for concurrent reuse.
    with YoutubeDL(options) as ydl:
        info = ydl.extract_info(url, download=False)

    if not info:
        raise HTTPException(
            status_code=404,
            detail="No media information returned.",
        )

    if info.get("_type") == "playlist":
        raise HTTPException(
            status_code=400,
            detail="Playlist URLs are not supported.",
        )

    formats = info.get("formats") or []
    if not formats:
        logger.warning("No formats returned for video ID: %s", video_id)
        raise HTTPException(
            status_code=422,
            detail={
                "error": "YouTube returned no playable formats.",
                "video_id": info.get("id") or video_id,
                "diagnostics": {
                    "node": NODE_READY,
                    "cookies_configured": bool(
                        os.getenv("YOUTUBE_COOKIES", "").strip()
                    ),
                    "player_clients": PLAYER_CLIENTS,
                },
                "possible_causes": [
                    "YouTube player challenge or PO Token requirement",
                    "Authentication requirement",
                    "Age or region restriction",
                    "Unavailable video formats",
                    "Server IP restriction",
                    "Missing JavaScript runtime",
                ],
                "hint": "Check server logs and verify the deployed yt-dlp version.",
            },
        )

    combined = select_best_format(formats, "combined")
    audio = select_best_format(formats, "audio")
    video_only = select_best_format(formats, "video")

    if not any((combined, audio, video_only)):
        raise HTTPException(
            status_code=422,
            detail="No usable direct stream URLs were returned.",
        )

    elapsed = round(time.perf_counter() - started, 3)

    return {
        "success": True,
        "video": {
            "id": info.get("id"),
            "title": info.get("title"),
            "thumbnail": info.get("thumbnail"),
            "duration": info.get("duration"),
            "uploader": info.get("uploader"),
        },
        "streams": {
            "audio": stream_info(audio, "audio"),
            "video": stream_info(video_only, "video"),
            "combined": stream_info(combined, "combined"),
        },
        "merge_required": combined is None and bool(audio and video_only),
        "processing_time": elapsed,
    }


# ============================================================
# FASTAPI LIFESPAN
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(
        "Starting %s v%s | yt-dlp=%s | node=%s | clients=%s",
        APP_NAME,
        APP_VERSION,
        yt_dlp.version.__version__,
        NODE_PATH if NODE_READY else "not found",
        PLAYER_CLIENTS,
    )
    yield
    logger.info("Shutting down %s", APP_NAME)


# ============================================================
# FASTAPI APP
# ============================================================

app = FastAPI(
    title=APP_NAME,
    description="Fast YouTube video, audio and combined stream extraction API",
    version=APP_VERSION,
    lifespan=lifespan,
)


# ============================================================
# HOME
# ============================================================

@app.get("/")
def home():
    return {
        "success": True,
        "service": APP_NAME,
        "version": APP_VERSION,
        "yt_dlp_version": yt_dlp.version.__version__,
        "javascript_runtimes": {"node": NODE_PATH} if NODE_READY else {},
        "node_ready": NODE_READY,
        "player_clients": PLAYER_CLIENTS.split(","),
        "cookie_configured": bool(
            os.getenv("YOUTUBE_COOKIES", "").strip()
        ),
        "result_cache_ttl": RESULT_CACHE_TTL,
        "endpoints": {
            "home": "/",
            "health": "/health",
            "extract": "/extract?url=YOUTUBE_URL",
        },
        "supported_streams": ["audio", "video", "combined"],
    }


# ============================================================
# HEALTH
# ============================================================

@app.get("/health")
def health():
    return {
        "success": True,
        "status": "healthy",
        "node": NODE_READY,
        "node_path": NODE_PATH if NODE_READY else None,
        "cookies_configured": bool(
            os.getenv("YOUTUBE_COOKIES", "").strip()
        ),
        "yt_dlp_version": yt_dlp.version.__version__,
        "player_clients": PLAYER_CLIENTS.split(","),
    }


# ============================================================
# EXTRACT
# ============================================================

@app.get("/extract")
def extract(
    url: str = Query(..., description="YouTube video URL"),
):
    video_id = validate_url(url)

    # Very short per-instance cache helps repeat requests without keeping
    # signed YouTube stream URLs around for long.
    cached = get_cached_result(video_id)
    if cached is not None:
        cached["cache_hit"] = True
        cached["processing_time"] = 0
        return cached

    if not EXTRACTION_SEMAPHORE.acquire(blocking=False):
        raise HTTPException(
            status_code=429,
            detail="Extraction capacity is busy. Retry shortly.",
            headers={"Retry-After": "2"},
        )

    try:
        # Check again after acquiring the semaphore: another request may
        # have populated the cache while this request was waiting.
        cached = get_cached_result(video_id)
        if cached is not None:
            cached["cache_hit"] = True
            cached["processing_time"] = 0
            return cached

        result = extract_video(url, video_id)
        result["cache_hit"] = False
        put_cached_result(video_id, result)
        return result

    except HTTPException:
        raise

    except DownloadError as exc:
        logger.warning("YouTube extraction failed: %s", exc)
        raise HTTPException(
            status_code=422,
            detail={
                "error": "YouTube extraction failed.",
                "reason": str(exc),
                "hint": (
                    "Check the deployed yt-dlp version, JavaScript runtime, "
                    "cookies and YouTube PO Token requirements."
                ),
            },
        ) from exc

    except Exception as exc:
        logger.exception("Unexpected extraction error")
        raise HTTPException(
            status_code=500,
            detail="Unexpected extraction error. Check server logs.",
        ) from exc

    finally:
        EXTRACTION_SEMAPHORE.release()


# ============================================================
# START SERVER
# ============================================================

if __name__ == "__main__":
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=PORT,
        workers=1,
        access_log=False,
    )
