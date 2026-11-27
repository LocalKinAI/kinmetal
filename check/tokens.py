#!/usr/bin/env python3
"""tokens.py <model.gguf>: the same texts through kcore and through llama.cpp's llama-tokenize; says where they differ."""
import subprocess, sys, os
M = sys.argv[1]
HERE = os.path.dirname(os.path.abspath(__file__))
KCORE = os.path.join(HERE, "..", "target", "release", "kcore")
TEXTS = [
    "Hello, world! It's 2026.",
    "你好，世界！今天天气怎么样？",
    "中英混排 mixed English和中文，数字12345，3.14，标点……结束。",
    "  two  spaces\ttab\nnewline\n\n\nmore   ",
    "don't I'LL we'Ve they'RE 'tis",
    "naïve café — Ünïcödé ½ ① Ⅳ x² 10¹⁰",
    "def f(x):\n    return x**2  # 注释\n\n\nprint('hi')\n",
    "สวัสดีครับ नमस्ते مرحبًا שלום",
    "😀👍🏽 family 👨‍👩‍👧 ok",
    "<|im_start|>user\n你是谁<|im_end|>\n<|im_start|>assistant\n",
    "\r\n windows \r\n\r\n line\r",
    "こんにちは 안녕하세요 Привет Γειά",
    "$100.50 for #1 @home & more... (really?!) [yes]\n\n",
    " leading space 你好 trailing ",
    "a\n b\n  c\n   d \n\t\te",
    "岐黄之术，细拉。《黄帝内经》曰：“上工治未病”。",
    "tabs\t\t\there  and　ideographic　space nbsp",
    "1 2 3 4567 8.9e10 0x1F ½",
    "UPPER lower MiXeD camelCase snake_case kebab-case",
    "?!...!!!\n\n###\n---\n***\n",
]
bad = 0
for t in TEXTS:
    mine = subprocess.run([KCORE, M, "tok", t], capture_output=True, text=True).stdout.split()
    theirs = subprocess.run(["/opt/homebrew/bin/llama-tokenize", "-m", M, "-p", t, "--ids", "--log-disable"], capture_output=True, text=True).stdout
    theirs = theirs.replace("[", " ").replace("]", " ").replace(",", " ").split()
    if mine == theirs:
        print("  same  %3d tokens  %r" % (len(mine), t[:44]))
    else:
        bad += 1
        print("  DIFFERENT  %r\n     mine  %s\n     llama %s" % (t, " ".join(mine), " ".join(theirs)))
print("%d of %d texts the same" % (len(TEXTS) - bad, len(TEXTS)))
sys.exit(1 if bad else 0)
