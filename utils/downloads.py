# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Download utils."""

import logging
import subprocess
import urllib
from http.client import HTTPException
from pathlib import Path

import requests
import torch


def is_url(url, check=True):
    """Determines if a string is a valid URL and optionally checks its existence online."""
    try:
        url = str(url)
        result = urllib.parse.urlparse(url)
        if not result.scheme or not result.netloc:
            return False
        if not check:
            return True
        with urllib.request.urlopen(url, timeout=5) as response:
            return response.getcode() == 200
    except (OSError, HTTPException, ValueError):
        return False


def gsutil_getsize(url=""):
    """Returns the size of a file at a 'gs://' URL using gsutil du command; 0 if file not found or command fails."""
    output = subprocess.check_output(["gsutil", "du", url], encoding="utf-8")
    return int(output.split()[0]) if output else 0


def url_getsize(url="https://ultralytics.com/images/bus.jpg"):
    """Fetches file size in bytes from a URL using an HTTP HEAD request; defaults to -1 if not found."""
    response = requests.head(url, allow_redirects=True, timeout=10)
    return int(response.headers.get("content-length", -1))


def curl_download(url, filename, *, silent: bool = False) -> bool:
    """Download a file from a url to a filename using curl."""
    silent_option = "sS" if silent else ""  # silent
    proc = subprocess.run(
        [
            "curl",
            "-#",
            f"-{silent_option}fL",  # -f fails on HTTP errors instead of saving the error page as the file
            url,
            "--output",
            filename,
            "--retry",
            "9",
            "-C",
            "-",
        ],
        check=False,
    )
    return proc.returncode == 0


def safe_download(file, url, url2=None, min_bytes=1e0, error_msg=""):
    """Downloads a file from 'url' or 'url2' to 'file', ensuring size > 'min_bytes'; removes incomplete downloads."""
    from utils.general import LOGGER

    file = Path(file)
    size_error = f"Downloaded file '{file}' does not exist or size is < min_bytes={min_bytes}"
    try:  # url1
        LOGGER.info(f"Downloading {url} to {file}...")
        torch.hub.download_url_to_file(url, str(file), progress=LOGGER.level <= logging.INFO)
        if file.stat().st_size < min_bytes:
            raise OSError(size_error)
    except (OSError, HTTPException, ValueError, RuntimeError) as e:  # url2
        file.unlink(missing_ok=True)  # remove partial downloads
        LOGGER.warning(f"{e}\nRe-attempting {url2 or url} to {file}...")
        # curl download, retry and resume on fail
        curl_download(url2 or url, file)
    finally:
        if not file.exists() or file.stat().st_size < min_bytes:  # check
            file.unlink(missing_ok=True)  # remove partial downloads
            LOGGER.error(f"{size_error}\n{error_msg}")
        LOGGER.info("")


# Keep local (do not dedup): pinned to YOLOv3 release assets
def attempt_download(file, repo="ultralytics/yolov3", release="v9.6.0"):
    """Download a file from a URL or a GitHub release asset if it is not already present locally."""
    from utils.general import LOGGER

    file = Path(str(file).strip().replace("'", ""))
    if not file.exists():
        # URL specified
        name = Path(urllib.parse.unquote(str(file))).name  # decode '%2F' to '/' etc.
        if str(file).startswith(("http:/", "https:/")):  # download
            url = str(file).replace(":/", "://")  # Pathlib turns :// -> :/
            file = name.split("?")[0]  # parse authentication https://url.com/file.txt?auth...
            if Path(file).is_file():
                LOGGER.info(f"Found {url} locally at {file}")  # file already exists
            else:
                safe_download(file=file, url=url, min_bytes=1e5)
            return file

        # GitHub assets
        assets = ["yolov3.pt", "yolov3-spp.pt", "yolov3-tiny.pt"]  # default
        versions = ("latest",) if release == "latest" else (f"tags/{release}", "latest")
        for version in versions:
            try:
                response = requests.get(f"https://api.github.com/repos/{repo}/releases/{version}", timeout=10).json()
                tag, assets = response["tag_name"], [x["name"] for x in response["assets"]]
                break
            except (requests.RequestException, ValueError, KeyError, TypeError) as e:
                LOGGER.debug(f"Could not read {repo} release {version}: {e}")
        else:
            try:
                tags = subprocess.check_output(["git", "tag"], stderr=subprocess.DEVNULL, encoding="utf-8").split()
                tag = tags[-1] if tags else release
            except (OSError, subprocess.CalledProcessError, UnicodeError):
                tag = release

        if name in assets:
            file.parent.mkdir(parents=True, exist_ok=True)  # make parent dir (if required)
            safe_download(
                file,
                url=f"https://github.com/{repo}/releases/download/{tag}/{name}",
                min_bytes=1e5,
                error_msg=f"{file} missing, try downloading from https://github.com/{repo}/releases/{tag}",
            )

    return str(file)
