"""Evaluate the fixed 150-byte program on the official MNIST test images."""
import argparse
import contextlib
import gzip
import hashlib
import io
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import subprocess
import sys
from urllib.request import urlopen

import jelly

MODEL = Path(__file__).resolve().with_name("robust.jelly")
MODEL_HASH = "7475f497da7443c08d885bfc5418571fadd1c9023d2bf1d6f5a09f19c3fe8da0"
IMAGE_HASH = "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6"
LABEL_HASH = "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6"
BASE = "https://storage.googleapis.com/cvdf-datasets/mnist/"


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def load(folder, name, expected):
    if folder:
        data = (folder / name).read_bytes()
    else:
        with urlopen(BASE + name, timeout=120) as response:
            data = response.read()
    if sha(data) != expected:
        raise ValueError("Unexpected MNIST file: " + name)
    return gzip.decompress(data)


def source():
    blob = MODEL.read_bytes()
    if len(blob) != 150 or sha(blob) != MODEL_HASH:
        raise ValueError("Model length or SHA-256 differs")
    return "".join(jelly.code_page[b] for b in blob)


def pixels(raw):
    return [list(raw[k:k+28]) for k in range(0, 784, 28)]


def evaluate(block):
    code = source()
    out = bytearray()
    for k in range(0, len(block), 784):
        image = pixels(block[k:k+784])
        with contextlib.redirect_stdout(io.StringIO()) as stream:
            status = jelly.main(code, [image], "")
        digit = stream.getvalue().strip()
        if status not in (None, 0) or len(digit) != 1 or digit not in "0123456789":
            raise ValueError("Expected one decimal digit")
        out.append(int(digit))
    return bytes(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="directory with both original t10k .gz files")
    parser.add_argument("--jobs", type=int, default=1, help="number of evaluator processes")
    args = parser.parse_args()
    source()
    print("bytes 150", "sha256", MODEL_HASH, flush=True)
    images = load(args.data, "t10k-images-idx3-ubyte.gz", IMAGE_HASH)[16:]
    if len(images) != 10000 * 784:
        raise ValueError("Invalid image count")
    step = 20 * 784
    blocks = (images[k:k+step] for k in range(0, len(images), step))
    answers = bytearray()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for block in pool.map(evaluate, blocks):
            answers.extend(block)
            if len(answers) % 1000 == 0:
                print("evaluated", len(answers), flush=True)
    for i in (0, 5000, 9999):
        image = pixels(images[i*784:(i+1)*784])
        cli = subprocess.check_output([sys.executable, "-m", "jelly", "f", str(MODEL), str(image)])
        if cli.strip() != str(answers[i]).encode("ascii"):
            raise ValueError("CLI disagrees at image " + str(i))
    if evaluate(images[-784:] + images[:784]) != bytes([answers[-1], answers[0]]):
        raise ValueError("Order check failed")
    print("predictions sha256", sha(answers))
    labels = load(args.data, "t10k-labels-idx1-ubyte.gz", LABEL_HASH)[8:]
    if len(labels) != len(answers) or len(labels) != 10000:
        raise ValueError("Invalid label or prediction count")
    hits = sum(a == b for a, b in zip(answers, labels))
    print(f"test {hits} of {len(labels)} = {hits / len(labels):.2%}")


if __name__ == "__main__":
    main()
