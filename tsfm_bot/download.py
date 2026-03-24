import hashlib
from pathlib import Path
import time
import requests

def safe_filename(s: str) -> str:
    return s.replace(":", "_").replace("/", "_")

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _peek_bytes(path: Path, size: int = 1024) -> bytes:
    with path.open("rb") as f:
        return f.read(size)


def _detect_invalid_pdf_reason(path: Path, content_type: str | None) -> str | None:
    head = _peek_bytes(path, size=2048)
    if head.startswith(b"%PDF-"):
        return None

    lowered = head.lower()
    if b"recaptcha" in lowered and b"arxiv" in lowered:
        return "received arXiv reCAPTCHA HTML instead of a PDF"
    if b"<html" in lowered:
        return f"received HTML instead of a PDF (content-type={content_type or 'unknown'})"
    return f"invalid PDF header (content-type={content_type or 'unknown'})"

def download_pdf(
    pdf_url: str,
    out_path: Path,
    timeout: tuple[float, float] = (10.0, 30.0),  # (connect, read)
    max_retries: int = 2,
    backoff_s: float = 2.0,
    user_agent: str = "tsfm-bot/0.1"
) -> tuple[bool, str | None, str | None]:
    """
    Returns: (ok, sha256, error_message)
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)

    headers = {"User-Agent": user_agent}
    last_err = None

    for attempt in range(max_retries + 1):
        try:
            with requests.get(pdf_url, stream=True, timeout=timeout, headers=headers) as r:
                if r.status_code != 200:
                    return False, None, f"HTTP {r.status_code}"

                # write to temp then move (avoid partial files)
                tmp = out_path.with_suffix(out_path.suffix + ".part")
                with tmp.open("wb") as f:
                    for chunk in r.iter_content(chunk_size=1024 * 128):
                        if chunk:
                            f.write(chunk)

                invalid_reason = _detect_invalid_pdf_reason(tmp, r.headers.get("Content-Type"))
                if invalid_reason is not None:
                    tmp.unlink(missing_ok=True)
                    return False, None, invalid_reason

                tmp.replace(out_path)
                return True, sha256_file(out_path), None

        except requests.exceptions.RequestException as e:
            last_err = str(e)
            if attempt < max_retries:
                time.sleep(backoff_s * (attempt + 1))
                continue
            return False, None, last_err

    return False, None, last_err
