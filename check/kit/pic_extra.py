#!/usr/bin/env python3
# pic_extra.py URL fresh|together [json]: words on fresh seats (to compare with the same words after pictures), and a picture beside words
import json, urllib.request, sys, base64, os, threading
U, MODE = sys.argv[1], sys.argv[2]
H = os.path.expanduser("~/kinfer-bench")
P = lambda rel: base64.b64encode(open(os.path.join(H, rel), "rb").read()).decode()
def chat(msgs, n=120):
    b = {"model": "ornith-1.5:35b", "stream": False, "think": False, "messages": msgs, "options": {"temperature": 0, "num_predict": n, "seed": 1}}
    d = json.loads(urllib.request.urlopen(urllib.request.Request(U + "/api/chat", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=900).read())
    return d["message"]["content"], d.get("eval_count", 0) / max(d.get("eval_duration", 1), 1) * 1e9
story = lambda i: [{"role": "user", "content": ("Seat %d. " % i) + "Write a long story about a lighthouse keeper and the sea."}]
if MODE == "fresh":
    out = {"words after pictures %d" % i: chat(story(i))[0] for i in range(5)}
    json.dump(out, open(sys.argv[3], "w"), ensure_ascii=False)
    print("fresh seats: %d replies kept" % len(out))
elif MODE == "after":
    a = json.load(open(sys.argv[3])); b = json.load(open(sys.argv[4]))
    same = sum(a[k] == b[k]["content"] for k in a)
    print("words on fresh seats against the same words after pictures: the same in %d of %d" % (same, len(a)))
else:
    picq = [{"role": "user", "content": "List every shape in this picture with its colour and where it is (left, right, top, bottom, middle).", "images": [P("inkling/pics/shapes.png")]}]
    cam = [{"role": "user", "content": "Describe this picture in detail: say what is at the top, at the bottom, on the left and on the right.", "images": [P("inkling/pics/cam8615.jpg")]}]
    alone = [chat(picq, 160), chat(cam, 160), chat(story(7), 160)]
    res = [None] * 3
    def go(i, m): res[i] = chat(m, 160)
    th = [threading.Thread(target=go, args=(i, m)) for i, m in enumerate([picq, cam, story(7)])]
    [t.start() for t in th]; [t.join() for t in th]
    for name, a, r in zip(["picture (shapes)", "picture (camera)", "words"], alone, res):
        print("%-18s alone %5.1f/s, with the two others %5.1f/s: %s" % (name, a[1], r[1], "the same words" if a[0] == r[0] else "DIFFERENT words"))
