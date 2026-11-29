"""rung_test.py PORT OUT.json [long]: requests that part from a long conversation somewhere other than its last turn.
Each line: what was asked, the question's tokens, how long the reading took. Replies are saved for a comparison
between two engines (cmp: rung_test.py cmp A.json B.json)."""
import json, sys, time, urllib.request, random

def facts(seed, n):
    r = random.Random(seed)
    towns = ["Lisbon", "Oslo", "Kyoto", "Lima", "Tunis", "Perth", "Quito", "Riga", "Hanoi", "Dakar", "Turin", "Basel", "Cork", "Graz", "Ghent", "Nantes"]
    goods = ["ceramic tiles", "copper wire", "green tea", "bicycle frames", "glass beads", "olive oil", "wool blankets", "printer paper", "sea salt", "oak planks"]
    return "\n".join("Record %d-%d: the warehouse in %s holds %d crates of %s, counted on day %d by clerk %s." % (
        seed, i, r.choice(towns), r.randrange(100, 9999), r.choice(goods), r.randrange(1, 365), r.choice("ABCDEFGH")) for i in range(1, n + 1))

def main():
    port, out = sys.argv[1], sys.argv[2]
    url = "http://127.0.0.1:%s/api/chat" % port
    res = []
    def ask(name, messages, n=40):
        body = {"model": "ornith-1.5:35b", "stream": False, "think": False, "messages": messages, "options": {"temperature": 0, "num_predict": n}}
        t = time.time()
        d = json.loads(urllib.request.urlopen(urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=1200).read())
        r = {"name": name, "reply": d["message"]["content"], "tokens": d["prompt_eval_count"], "read_s": d["prompt_eval_duration"] / 1e9, "all_s": time.time() - t}
        res.append(r)
        print("%-58s %6d tokens, read in %7.3f s (%.2f s in all)  %r" % (name, r["tokens"], r["read_s"], r["all_s"], r["reply"][:38]), flush=True)
        return r["reply"]
    U = lambda t: {"role": "user", "content": t}
    A = lambda t: {"role": "assistant", "content": t}
    # 1. one long text, a question after it; then other questions about the same text
    doc = facts(1, 420)
    q = lambda k: doc + "\n\nIn one short sentence: what does record 1-%d say?" % k
    ask("1a a long text and a question", [U(q(17))])
    ask("1b the same text, another question", [U(q(250))])
    ask("1c the same text, a third question", [U(q(399))])
    ask("1d the first question again", [U(q(17))])
    # 2. a conversation of five turns, each bringing a text; then its third turn written anew
    msgs = [{"role": "system", "content": "You keep the books of a trading house. Answer in one short sentence."}]
    hist = []
    for t in range(1, 6):
        msgs.append(U(facts(10 + t, 85) + "\n\nHow many crates does record %d-%d count?" % (10 + t, 40 + t)))
        rep = ask("2 turn %d of a conversation" % t, msgs)
        hist.append(len(msgs))
        msgs.append(A(rep))
    cut = msgs[:hist[2] - 1]           # everything before the third question
    ask("2x the third turn written anew", cut + [U(facts(13, 85) + "\n\nWhich town does record 13-7 name?")])
    cut = msgs[:hist[4] - 1]           # everything before the fifth question
    ask("2y the fifth turn written anew", cut + [U("Forget the last text. Which town did record 11-3 name?")])
    ask("2z the whole conversation, one more turn", msgs + [U("And record 15-2?")])
    # 3. the same again with a text of some 58,000 tokens (the engine shares its room out anew for it)
    if len(sys.argv) > 3:
        big = facts(3, 1640)
        qb = lambda k: big + "\n\nIn one short sentence: what does record 3-%d say?" % k
        ask("3a a very long text and a question", [U(qb(1600))])
        ask("3b the same text, another question", [U(qb(31))])
        ask("3c the same text and question, then a turn more", [U(qb(31)), A(res[-1]["reply"]), U("And record 3-900?")])
        ask("3d the first question again", [U(qb(1600))])
    json.dump(res, open(out, "w"), ensure_ascii=False, indent=1)

def cmp():
    a, b = json.load(open(sys.argv[2])), json.load(open(sys.argv[3]))
    same = 0
    print("%-58s %7s %9s %9s" % ("", "tokens", "before", "now"))
    for x, y in zip(a, b):
        ok = x["reply"] == y["reply"]
        same += ok
        print("%-58s %7d %8.2fs %8.2fs  %s" % (x["name"], x["tokens"], x["read_s"], y["read_s"], "same reply" if ok else "REPLY DIFFERS: %r / %r" % (x["reply"][:50], y["reply"][:50])))
    print("replies the same: %d of %d" % (same, len(a)))

cmp() if sys.argv[1] == "cmp" else main()
