#!/usr/bin/env python3
# pictures through a kinfer: the same requests to one engine and to another, their replies kept for comparing
# usage: pic_metal.py URL out.json
import json, urllib.request, time, sys, base64, os

U, OUT = sys.argv[1], sys.argv[2]
M = "ornith-1.5:35b"
H = os.path.expanduser("~/kinfer-bench")
P = lambda rel: base64.b64encode(open(os.path.join(H, rel), "rb").read()).decode()
out = {}


def chat(name, msgs, n=160, think=False):
    b = {"model": M, "stream": False, "think": think, "messages": msgs, "options": {"temperature": 0, "num_predict": n, "seed": 1}}
    t = time.time()
    try:
        d = json.loads(urllib.request.urlopen(urllib.request.Request(U + "/api/chat", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=900).read())
    except urllib.error.HTTPError as e:
        print("%-22s FAILED %s %s" % (name, e.code, e.read()[:200]), flush=True)
        out[name] = {"error": e.code}
        return None
    s = time.time() - t
    c = d["message"].get("content") or ""
    pe, pd, ec, ed = d.get("prompt_eval_count", 0), d.get("prompt_eval_duration", 0), d.get("eval_count", 0), d.get("eval_duration", 1)
    out[name] = {"content": c, "thinking": d["message"].get("thinking") or "", "asked": pe, "read_s": pd / 1e9, "written": ec, "write_rate": ec / max(ed, 1) * 1e9, "whole_s": s}
    print("%-22s asked %5d, before the reply %5.2f s; wrote %4d at %5.1f/s; whole %5.2f s | %s" % (name, pe, pd / 1e9, ec, ec / max(ed, 1) * 1e9, s, c[:70].replace("\n", " ")), flush=True)
    return c


WHERE = "Describe this picture in detail: say what is at the top, at the bottom, on the left and on the right."
chat("hello", [{"role": "user", "content": "Hi."}], 8)
for name, rel, q in [
    ("text", "inkling/pics/text.png", "Read out every word written in this picture, exactly as written, line by line."),
    ("shapes", "inkling/pics/shapes.png", "List every shape in this picture with its colour and where it is (left, right, top, bottom, middle)."),
    ("alpha", "inkling/pics/alpha.png", WHERE),
    ("odd", "inkling/pics/odd.png", WHERE),
    ("small", "v071/media/small.png", WHERE),
    ("tall", "v071/media/tall.png", WHERE),
    ("wide", "v071/media/wide.jpg", WHERE),
    ("cam8615", "inkling/pics/cam8615.jpg", WHERE),
    ("cam8715", "inkling/pics/cam8715.jpg", WHERE),
    ("big", "inkling/pics/big.jpg", WHERE),
    ("qwen1", "v071/media/qwen1.png", "Read out the text in this picture, then describe its layout."),
]:
    chat(name, [{"role": "user", "content": q, "images": [P(rel)]}])

# the same picture again (its beginning is in mind), and a second turn about it
first = chat("shapes again", [{"role": "user", "content": "List every shape in this picture with its colour and where it is (left, right, top, bottom, middle).", "images": [P("inkling/pics/shapes.png")]}])
if first is not None:
    chat("shapes, second turn", [
        {"role": "user", "content": "List every shape in this picture with its colour and where it is (left, right, top, bottom, middle).", "images": [P("inkling/pics/shapes.png")]},
        {"role": "assistant", "content": first},
        {"role": "user", "content": "Which of them is furthest to the right, and which is nearest the top?"},
    ], 80)
# two pictures in one question
chat("two pictures", [{"role": "user", "content": "Here are two pictures. What is in the first, and what is in the second? How do they differ?", "images": [P("inkling/pics/shapes.png"), P("inkling/pics/text.png")]}])
# a system line, a picture in the middle of the words, thinking
chat("system + picture", [{"role": "system", "content": "You are a careful describer. Answer in two sentences."}, {"role": "user", "content": "What is this?", "images": [P("inkling/pics/cam8615.jpg")]}], 100)
chat("picture, thinking", [{"role": "user", "content": "How many shapes are in this picture? Count them one by one.", "images": [P("inkling/pics/shapes.png")]}], 500, True)
# words only again, on seats that held pictures: nothing of a picture's places may be left behind
for i in range(5):
    chat("words after pictures %d" % i, [{"role": "user", "content": ("Seat %d. " % i) + "Write a long story about a lighthouse keeper and the sea."}], 120)
json.dump(out, open(OUT, "w"), ensure_ascii=False, indent=1)
