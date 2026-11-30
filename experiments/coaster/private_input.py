"""Receive a video only on the hosted runner. Git stores no plaintext media or key."""
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
import urllib.error
import urllib.request

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF


def api(path, body=None):
    url = "https://api.github.com/repos/" + os.environ["GITHUB_REPOSITORY"] + "/" + path
    req = urllib.request.Request(url, headers={
        "Accept": "application/vnd.github+json",
        "Authorization": "Bearer " + os.environ["GH_TOKEN"],
    }, data=None if body is None else json.dumps(body).encode())
    with urllib.request.urlopen(req, timeout=40) as response:
        return json.load(response)


def main():
    destination = Path(sys.argv[1])
    session = os.environ["GITHUB_RUN_ID"] + "-" + os.environ["GITHUB_RUN_ATTEMPT"]
    secret = X25519PrivateKey.generate()
    public = secret.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    api("statuses/" + os.environ["GITHUB_SHA"], {
        "state": "success", "context": "coaster-input/" + session,
        "description": "x25519:" + base64.b64encode(public).decode(),
    })
    deadline = time.monotonic() + 1500
    while time.monotonic() < deadline:
        try:
            response = api("contents/input-sessions/" + session + ".json?ref=coaster-input-manifests")
            manifest = json.loads(base64.b64decode(response["content"]))
            break
        except urllib.error.HTTPError as exc:
            if exc.code != 404:
                raise
            time.sleep(8)
    else:
        raise TimeoutError("No input manifest for this job")
    if manifest["session"] != session or manifest["recipient"] != base64.b64encode(public).decode():
        raise ValueError("Input manifest is for another job")
    decode = base64.b64decode
    peer = X25519PublicKey.from_public_bytes(decode(manifest["sender"]))
    aad = session.encode()
    wrapping_key = HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=aad).derive(secret.exchange(peer))
    video_key = AESGCM(wrapping_key).decrypt(decode(manifest["wrap_nonce"]), decode(manifest["wrapped_key"]), aad)
    if not 0 < manifest["size"] <= 50 * 1024**2 or not 0 < len(manifest["blobs"]) <= 256:
        raise ValueError("Invalid input size")
    encrypted = bytearray()
    for sha in manifest["blobs"]:
        if not re.fullmatch(r"[0-9a-f]{40}", sha):
            raise ValueError("Invalid blob identifier")
        blob = api("git/blobs/" + sha)
        if blob["encoding"] != "base64" or blob["size"] > 1024**2:
            raise ValueError("Invalid input block")
        encrypted.extend(decode(blob["content"]))
        if len(encrypted) > manifest["size"] + 16:
            raise ValueError("Unexpected encrypted input length")
    payload = AESGCM(video_key).decrypt(decode(manifest["nonce"]), bytes(encrypted), b"coaster-video-v1")
    if len(payload) != manifest["size"] or hashlib.sha256(payload).hexdigest() != manifest["sha256"]:
        raise ValueError("Input integrity check failed")
    with destination.open("xb") as out:
        out.write(payload)
    print("Verified video byte count:", len(payload))


if __name__ == "__main__":
    main()
