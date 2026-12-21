"""Small C-major jianpu parser used by the local Windows demo."""
from __future__ import annotations

import re
import struct

import numpy as np

SCALE = [60, 62, 64, 65, 67, 69, 71]


def parse(s):
    p, d, g, rest = [], [], [], 0
    for token in s.replace("|", " ").split():
        m = re.fullmatch(r"([#b]?)([1-7?0])([',]?)(?:[:：](\d+))?", token)
        if not m:
            raise ValueError("请用空格分开简谱音符，例如 1 2 3 5:8、#4 或 1 ? 3 5。")
        accidental, t, o, length = m.groups()
        length = int(length or 4)
        if not 1 <= length <= 32:
            raise ValueError("每个时值限 1 至 32 格。")
        if t in ('0','?') and o:raise ValueError('休止与缺音不能附带八度。')
        if t == '0':
            if accidental:
                raise ValueError("休止符不能带升降号。")
            rest += length
            continue
        if t == "?" and accidental:
            raise ValueError("? 不能带升降号。")
        p.append(-1 if t == "?" else SCALE[int(t) - 1] + {"'": 12, ",": -12, "": 0}[o]
                 + {"": 0, "#": 1, "b": -1}[accidental])
        if t!='?' and not 48<=p[-1]<=83:raise ValueError('音高范围为 C3 至 B5。')
        d.append(length)
        g.append(rest)
        rest = 0
    if rest:
        raise ValueError("请把休止写在音符前，或音符之间。")
    if not 2 <= len(p) <= 128 or sum(d) + sum(g) > 1200:
        raise ValueError("请用 2 至 128 个音，总时值不超过 1200 格。")
    return np.asarray([p], dtype=int), np.asarray([d], dtype=int), np.asarray([g], dtype=int)


def notes(p):
    names = "C C# D D# E F F# G G# A A# B".split()
    return " ".join("?" if x < 0 else names[int(x) % 12] + str(int(x) // 12 - 1) for x in p)


def midi_bytes(p, d, g, bpm=108):
    def vl(n):
        z = [int(n) & 127]
        n = int(n) >> 7
        while n:
            z.insert(0, (n & 127) | 128)
            n >>= 7
        return bytes(z)

    tr = b"\x00\xff\x51\x03" + round(60000000 / bpm).to_bytes(3, "big")
    rest = 0
    for x, n, r in zip(p, d, g):
        rest += int(r) * 120
        if x < 0:
            rest += int(n) * 120
            continue
        tr += vl(rest) + bytes([144, int(x), 80]) + vl(int(n) * 120) + bytes([128, int(x), 0])
        rest = 0
    tr += vl(rest) + b"\xff\x2f\x00"
    return b"MThd" + struct.pack(">IHHH", 6, 0, 1, 480) + b"MTrk" + struct.pack(">I", len(tr)) + tr


def to_jianpu(p, d, g):
    """C-major example conversion; exposes accidentals as an explicit error."""
    degree = {0: "1", 1: "#1", 2: "2", 3: "#2", 4: "3", 5: "4", 6: "#4",
              7: "5", 8: "#5", 9: "6", 10: "#6", 11: "7"}
    parts = []
    for note, n, r in zip(p, d, g):
        while r>32:
            parts.append('0:32');r-=32
        if r:
            parts.append("0:" + str(int(r)))
        if int(note) < 0:
            parts.append("?" + ("" if int(n) == 4 else ":" + str(int(n))))
            continue
        pc = int(note) % 12
        deg = degree[pc]
        octave = (int(note) - (60 + pc)) // 12
        parts.append(deg + ("," if octave < 0 else "'" if octave > 0 else ""))
        if int(n) != 4:
            parts[-1] += ":" + str(int(n))
    return " ".join(parts)
