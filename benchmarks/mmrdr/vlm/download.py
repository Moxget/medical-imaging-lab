"""Download and verify three pinned public model snapshots without uploading inputs."""
import concurrent.futures as futures
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[3] / "weights/mmrdr/vlm"
REVISIONS = {
    "OpenGVLab/InternVL3-38B-hf": "b2a05c0c325235f7530d8274c313a1d01082e069",
    "FreedomIntelligence/HuatuoGPT-Vision-34B": "0f77069c398c8ffd0cbe41618c157f999b23052e",
    "OpenGVLab/InternVL3-78B-hf": "3aecc2b26fd0ea29ea9f41e0ecaf877a1351f356",
}


def log(*args):
    print(datetime.now(timezone.utc).isoformat(timespec="seconds"), *args, flush=True)


def verified(path, item):
    if not path.exists() or path.stat().st_size != item["size"]:
        return False
    if "lfs" in item:
        h, target = hashlib.sha256(), item["lfs"]["sha256"]
    else:
        h, target = hashlib.sha1(f"blob {item['size']}\0".encode()), item["blobId"]
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest() == target


def fetch(repo, item):
    rel = Path(item["rfilename"])
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(rel)
    dest = ROOT / repo.split("/")[1] / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    if verified(dest, item):
        return
    temp = dest.with_name(dest.name + ".partial")
    url = f"https://huggingface.co/{repo}/resolve/{REVISIONS[repo]}/{rel}?download=true"
    log("start", repo, rel)
    failures = 0
    while failures < 50:
        start = temp.stat().st_size if temp.exists() else 0
        if start >= item["size"]:
            if verified(temp, item):
                temp.replace(dest)
                log("verified", repo, rel)
                return
            log("checksum mismatch, retrying", repo, rel)
            temp.unlink()
            failures += 1
            continue
        command = ["curl", "-fsSL", "--connect-timeout", "30", "--max-time", "1800",
                   "--speed-time", "180", "--speed-limit", "1024", "-C", "-", "-o", str(temp), url]
        result = subprocess.run(command)
        if temp.exists() and temp.stat().st_size > start:
            failures = 0
        else:
            failures += 1
            log("retry", repo, rel, result.returncode, failures)
            time.sleep(min(300, 5 * failures))
    raise RuntimeError(f"Download stalled: {repo} {rel}")


def snapshot(repo):
    name = repo.split("/")[1]
    if (ROOT / name / "DOWNLOAD_PAUSED").is_file():
        log("paused", repo)
        return
    manifest = ROOT / (name + ".json")
    if not manifest.exists():
        url = f"https://huggingface.co/api/models/{repo}/revision/{REVISIONS[repo]}?blobs=true"
        data = subprocess.check_output(["curl", "-fsSL", "--retry", "5", url])
        json.loads(data)
        manifest.write_bytes(data)
    meta = json.loads(manifest.read_text())
    if meta["sha"] != REVISIONS[repo] or meta["id"] != repo:
        raise ValueError(name)
    items = [x for x in meta["siblings"] if x["rfilename"] not in (".gitattributes", "README.md")]
    items.sort(key=lambda x: x["size"] >= 100_000_000)
    with futures.ThreadPoolExecutor(max_workers=4 if "38B" in name else 3) as pool:
        list(pool.map(lambda x: fetch(repo, x), items))
    (ROOT / name / "VERIFIED").write_text(REVISIONS[repo] + "\n")
    log("complete", repo)


if __name__ == "__main__":
    os.umask(0o077)
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "download.lock").open("a") as lock, futures.ThreadPoolExecutor(3) as pool:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        list(pool.map(snapshot, REVISIONS))
