"""Fetch the GPT-2 small checkpoint once. An existing file is only checked."""
import argparse
import hashlib
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
URL = ("https://huggingface.co/openai-community/gpt2/resolve/"
       "607a30d783dfa663caf39e06633721c8d4cfcd7e/model.safetensors")
EXPECTED = "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707"


def verify(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != EXPECTED:
        raise ValueError(f"{path.name} does not match GPT-2 small. SHA-256: {digest.hexdigest()}")
    print("SHA-256 matches the GPT-2 small checkpoint.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", metavar="FILE", type=Path, help="only check this local file")
    args = parser.parse_args()
    dest = ROOT / "model.safetensors"
    if args.verify or dest.exists():
        verify(args.verify or dest)
        return
    print("Downloading GPT-2 small (548 MB) from Hugging Face...", flush=True)
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        part = Path(tmp) / "model.safetensors.part"
        with urlopen(URL, timeout=90) as response, part.open("wb") as out:
            shutil.copyfileobj(response, out, length=1024 * 1024)
        # Only give the file its final name after the checksum matches.
        verify(part)
        if dest.exists():
            raise FileExistsError("model.safetensors already exists. Keeping that file.")
        part.rename(dest)
    print(f"Saved {dest.name}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Could not prepare the checkpoint. {exc}") from None
