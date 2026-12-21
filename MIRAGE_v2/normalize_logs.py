"""Normalize Windows PowerShell Tee-Object Unicode logs to UTF-8."""
from pathlib import Path

base = Path(__file__).resolve().parent / "logs"
for path in sorted(base.glob("*.log")):
    b = path.read_bytes()
    if b.startswith(b"\xff\xfe"):
        text = b.decode("utf-16")
    elif b.startswith(b"\xef\xbb\xbf") and b.count(b"\x00") > 0:
        first, rest = b.split(b"\r\n", 1)
        text = first.decode("utf-8-sig") + "\r\n" + rest.decode("utf-16-le")
    elif b.startswith(b"\xef\xbb\xbf"):
        text = b.decode("utf-8-sig")
    else:
        try:
            text = b.decode("utf-8")
        except UnicodeDecodeError:
            text = b.decode("utf-16")
    path.write_text(text, encoding="utf-8")
    print(path.name, len(text))
