#!/usr/bin/env python3
# pic_cmp.py a.json b.json: reply by reply, the same or where they part
import json, sys
a, b = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
same = 0
for k in a:
    if k not in b:
        continue
    x, y = a[k], b[k]
    if "error" in x or "error" in y:
        print("%-24s error: %s | %s" % (k, x.get("error"), y.get("error")))
        continue
    cx, cy = x["thinking"] + "\x00" + x["content"], y["thinking"] + "\x00" + y["content"]
    n = next((i for i, (p, q) in enumerate(zip(cx, cy)) if p != q), min(len(cx), len(cy)))
    eq = cx == cy
    same += eq
    print("%-24s asked %5d|%5d  before the reply %5.2f|%5.2f s  wrote at %5.1f|%5.1f/s  whole %5.2f|%5.2f s  %s" % (
        k, x["asked"], y["asked"], x["read_s"], y["read_s"], x["write_rate"], y["write_rate"], x["whole_s"], y["whole_s"],
        "same words" if eq else "part after %d of %d|%d chars: %r | %r" % (n, len(cx), len(cy), cx[max(0, n - 25):n + 25], cy[max(0, n - 25):n + 25])))
print("the same words in %d of %d" % (same, len([k for k in a if k in b])))
