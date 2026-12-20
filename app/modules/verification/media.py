"""Decode an uploaded video into frames and audio with ffmpeg.

Everything is written to a private temporary directory that is removed as soon
as analysis ends: raw biometric media is never kept by this service.
"""

import array
import io
import shutil
import subprocess  # nosec B404 - fixed argument lists, no shell, input is a temp file we wrote
import tempfile
import wave
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from app.common.exceptions import InvalidVerificationMediaError, VerificationUnavailableError
from app.modules.verification.models import MediaBundle

AUDIO_RATE = 16_000


# Demuxer per allowed extension. Forcing it stops ffmpeg from sniffing the
# content and opening something else (a playlist that fetches URLs, say).
_DEMUXERS = {"webm": "matroska", "mkv": "matroska", "mp4": "mov", "mov": "mov", "m4v": "mov"}


def _input_options(extension: str) -> list[str]:
    """Options placed before ``-i``: local files only, a fixed demuxer, few threads."""
    options = ["-protocol_whitelist", "file", "-threads", "2"]
    demuxer = _DEMUXERS.get(extension)
    if demuxer:
        options += ["-f", demuxer]
    return options


def find_ffmpeg() -> str:
    """Locate the ffmpeg binary.

    Returns:
        Path to ffmpeg.

    Raises:
        VerificationUnavailableError: If ffmpeg is not installed.
    """
    path = shutil.which("ffmpeg")
    if not path:
        raise VerificationUnavailableError("ffmpeg is not installed on this server")
    return path


def _run(cmd: list[str], timeout: float) -> subprocess.CompletedProcess[bytes]:
    try:
        return subprocess.run(  # nosec B603 - argument list, no shell
            cmd, capture_output=True, timeout=timeout, check=False
        )
    except subprocess.TimeoutExpired:
        raise InvalidVerificationMediaError("The video took too long to decode.", status_code=422)


def pcm16_to_samples(pcm: bytes) -> list[float]:
    """Convert little-endian 16-bit PCM to floats in -1..1."""
    values = array.array("h")
    values.frombytes(pcm[: len(pcm) - (len(pcm) % 2)])
    return [v / 32768.0 for v in values]


def pcm16_to_wav(pcm: bytes, rate: int = AUDIO_RATE) -> bytes:
    """Wrap mono 16-bit PCM in a WAV container."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(pcm)
    return buf.getvalue()


def normalize_wav(
    wav_bytes: bytes, target_peak: float = 0.9, max_gain: float = 20.0, percentile: float = 0.999
) -> bytes:
    """Raise a quiet mono 16-bit WAV to a normal level for speech recognition.

    A quiet but genuine voice made Whisper return an empty transcript, which
    failed the digits. The level is taken at a high percentile, not the single
    loudest sample, so one click cannot block the gain; the few samples above
    it are clipped. Loud enough audio, silence and other formats are returned
    unchanged. Only the copy sent to speech recognition is changed: speech
    detection and lip sync keep using the original level.

    Args:
        wav_bytes: A mono 16-bit WAV.
        target_peak: Level to bring the percentile sample to, as a fraction of full scale.
        max_gain: Largest gain applied, so near-silence is not blown up into noise.
        percentile: Which sample magnitude counts as the peak.

    Returns:
        The normalised WAV, or the input when no change is needed.
    """
    try:
        with wave.open(io.BytesIO(wav_bytes)) as wav:
            if wav.getsampwidth() != 2 or wav.getnchannels() != 1:
                return wav_bytes
            rate = wav.getframerate()
            pcm = wav.readframes(wav.getnframes())
    except (wave.Error, EOFError):
        return wav_bytes
    values = array.array("h")
    values.frombytes(pcm[: len(pcm) - (len(pcm) % 2)])
    if not values:
        return wav_bytes
    magnitudes = sorted(abs(v) for v in values)
    peak = magnitudes[min(len(magnitudes) - 1, int(len(magnitudes) * percentile))]
    if peak == 0:
        return wav_bytes
    gain = min(max_gain, target_peak * 32767 / peak)
    if gain <= 1.05:
        return wav_bytes
    scaled = array.array("h", (max(-32768, min(32767, round(v * gain))) for v in values))
    return pcm16_to_wav(scaled.tobytes(), rate)


@contextmanager
def decode_media(
    video: bytes,
    extension: str,
    fps: int,
    max_duration: float,
    timeout: float = 60.0,
    max_width: int = 640,
) -> Iterator[MediaBundle]:
    """Decode a video into JPEG frames at a fixed rate plus 16 kHz mono audio.

    Frames are sampled at exactly ``fps`` per second, so a frame's time is
    simply its index divided by ``fps``. That holds even for browser WebM
    recordings, which often carry no duration and uneven timestamps.

    Args:
        video: The uploaded bytes.
        extension: The container extension, used as the temp file suffix.
        fps: Frames per second to sample.
        max_duration: Seconds after which decoding stops.
        timeout: Seconds allowed for each ffmpeg call.
        max_width: Frames wider than this are scaled down.

    Yields:
        The decoded media. ``frames`` holds paths to JPEG files that exist
        only until the context exits.

    Raises:
        InvalidVerificationMediaError: If the file holds no decodable video.
    """
    ffmpeg = find_ffmpeg()
    with tempfile.TemporaryDirectory(prefix="vv-") as tmp:
        tmpdir = Path(tmp)
        source = tmpdir / f"input.{extension}"
        source.write_bytes(video)
        frames_dir = tmpdir / "frames"
        frames_dir.mkdir()
        max_frames = int(max_duration * fps) + fps

        frame_cmd = [
            ffmpeg,
            "-v",
            "error",
            "-nostdin",
            *_input_options(extension),
            "-i",
            str(source),
            "-an",
            "-vf",
            f"fps={fps},scale='min({max_width},iw)':-2",
            "-frames:v",
            str(max_frames),
            "-q:v",
            "3",
            str(frames_dir / "f_%05d.jpg"),
        ]
        result = _run(frame_cmd, timeout)
        frames = sorted(frames_dir.glob("f_*.jpg"))
        if result.returncode != 0 and not frames:
            raise InvalidVerificationMediaError(
                "The video could not be read. Record it again and upload it in a supported format.",
                status_code=422,
            )
        if not frames:
            raise InvalidVerificationMediaError(
                "The video has no picture. Record it again with the camera on.", status_code=422
            )

        audio_cmd = [
            ffmpeg,
            "-v",
            "error",
            "-nostdin",
            *_input_options(extension),
            "-i",
            str(source),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(AUDIO_RATE),
            "-t",
            str(max_duration + 1),
            "-f",
            "s16le",
            "pipe:1",
        ]
        audio = _run(audio_cmd, timeout)
        # A video with no audio track makes ffmpeg exit non-zero; that is "no
        # speech", which the speech check reports, not a decoding failure.
        pcm = audio.stdout if audio.returncode == 0 else b""
        samples = pcm16_to_samples(pcm)

        frame_times = [i / fps for i in range(len(frames))]
        duration = max(len(frames) / fps, len(samples) / AUDIO_RATE)
        yield MediaBundle(
            duration=round(duration, 2),
            fps=float(fps),
            frame_times=frame_times,
            audio_samples=samples,
            audio_rate=AUDIO_RATE,
            wav_bytes=pcm16_to_wav(pcm) if pcm else b"",
            frames=[str(p) for p in frames],
        )
