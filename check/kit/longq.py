import json, urllib.request, sys
text = "\n".join("Note %d. On day %d the keeper of the light at Cape Meridian wrote that the wind had turned to the %s, that %d ships had passed before noon, and that the oil would last another %d days if the fog held off." % (i, i, ["north", "south-west", "east", "north-west"][i % 4], 3 + i % 7, 40 - i % 30) for i in range(1, 29))
Q = {"notes": "Here are a lighthouse keeper's notes.\n\n" + text + "\n\nIn three sentences, what do these notes tell us?",
     "notes-table": "Here are a lighthouse keeper's notes.\n\n" + text + "\n\nOn which days did exactly 5 ships pass before noon? List the day numbers only.",
     "notes-zh": "下面是一位灯塔看守人的笔记。\n\n" + text + "\n\n请用中文写一段两百字的总结。"}
out = {}
for k, q in Q.items():
    body = {"model": "ornith-1.5:35b", "stream": False, "think": False, "messages": [{"role": "user", "content": q}], "options": {"temperature": 0, "num_predict": 300, "seed": 1}}
    d = json.loads(urllib.request.urlopen(urllib.request.Request(sys.argv[1] + "/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=900).read())
    out[k] = d["message"]["content"]
json.dump(out, open(sys.argv[2], "w"), ensure_ascii=False)
