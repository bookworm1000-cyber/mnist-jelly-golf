"""Test a frozen Jelly program with the reference interpreter. No NumPy port."""
import gzip
import hashlib
from pathlib import Path
import sys
from urllib.request import urlopen
from jelly import interpreter as j

def get(name,sha):
    base="https://storage.googleapis.com/cvdf-datasets/mnist/"
    with urlopen(base+name,timeout=120) as f:
        blob=f.read()
    if hashlib.sha256(blob).hexdigest()!=sha:
        raise ValueError(name)
    return gzip.decompress(blob)

def main():
    raw=Path(sys.argv[1]).read_bytes()
    print("bytes",len(raw),"sha256",hashlib.sha256(raw).hexdigest(),flush=True)
    if hashlib.sha256(raw).hexdigest()!="848dc3067b6cc6cbd0c65f04787fe3a40246cc09d9d6540c82458317b8478b9a":
        raise ValueError("Unexpected model")
    chain=j.parse_code("".join(j.code_page[i] for i in raw))[-1]
    images=get("t10k-images-idx3-ubyte.gz","8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6")[16:]
    assert len(images)==7840000
    out=bytearray()
    for i in range(0,len(images),784):
        x=[list(images[k:k+28]) for k in range(i,i+784,28)]
        digit,=j.variadic_chain(chain,[x])
        if digit not in range(10):
            raise ValueError("Invalid digit")
        out.append(digit)
    labels=get("t10k-labels-idx1-ubyte.gz","f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6")[8:]
    assert len(labels)==len(out)==10000
    hits=sum(a==b for a,b in zip(out,labels))
    print("Prediction SHA-256",hashlib.sha256(out).hexdigest())
    print("Test",hits,"of",len(out),f"{hits/len(out):.2%}")

if __name__=="__main__":
    main()
