#!/usr/bin/env python3
# inventory.py <shard>...: what a GGUF file (in shards) is made of — its values, and every tensor's name, shape, kind and bytes.
# Reads headers only. --json FILE writes the whole list.
import json, struct, sys, os, re, collections

KIND = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K",
        14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS",
        24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M", 30: "BF16", 34: "TQ1_0", 35: "TQ2_0", 42: "Q2_0(42)"}
# (block weights, block bytes)
BLOCK = {0: (1, 4), 1: (1, 2), 30: (1, 2), 8: (32, 34), 12: (256, 144), 13: (256, 176), 14: (256, 210), 11: (256, 110), 10: (256, 84),
         16: (256, 66), 17: (256, 74), 18: (256, 98), 21: (256, 110), 22: (256, 82), 20: (32, 18), 23: (256, 136), 42: (64, 18),
         24: (1, 1), 25: (1, 2), 26: (1, 4), 27: (1, 8), 28: (1, 8), 6: (32, 22), 7: (32, 24), 2: (32, 18), 19: (256, 50), 29: (256, 56)}

def read(path):
    f = open(path, "rb")
    def u32(): return struct.unpack("<I", f.read(4))[0]
    def u64(): return struct.unpack("<Q", f.read(8))[0]
    def s(): return f.read(u64()).decode("utf-8", "replace")
    def val(t):
        if t == 0: return f.read(1)[0]
        if t == 1: return struct.unpack("<b", f.read(1))[0]
        if t == 2: return struct.unpack("<H", f.read(2))[0]
        if t == 3: return struct.unpack("<h", f.read(2))[0]
        if t == 4: return u32()
        if t == 5: return struct.unpack("<i", f.read(4))[0]
        if t == 6: return struct.unpack("<f", f.read(4))[0]
        if t == 7: return bool(f.read(1)[0])
        if t == 8: return s()
        if t == 9:
            et, n = u32(), u64()
            if et == 8:
                out = [s() for _ in range(n)]
            else:
                out = [val(et) for _ in range(n)]
            return out if n <= 64 else {"array_of": et, "n": n, "first": out[:8]}
        if t == 10: return u64()
        if t == 11: return struct.unpack("<q", f.read(8))[0]
        if t == 12: return struct.unpack("<d", f.read(8))[0]
        raise ValueError("value type %d" % t)
    assert f.read(4) == b"GGUF"
    ver, nt, nkv = u32(), u64(), u64()
    kv = {}
    for _ in range(nkv):
        k = s(); t = u32(); kv[k] = val(t)
    tens = []
    for _ in range(nt):
        name = s(); nd = u32(); dims = [u64() for _ in range(nd)]; ty = u32(); off = u64()
        tens.append({"name": name, "dims": dims, "kind": ty, "offset": off})
    align = kv.get("general.alignment", 32)
    base = (f.tell() + align - 1) // align * align
    size = os.path.getsize(path)
    order = sorted(range(len(tens)), key=lambda i: tens[i]["offset"])
    for j, i in enumerate(order):
        end = tens[order[j + 1]]["offset"] if j + 1 < len(order) else size - base
        t = tens[i]
        n = 1
        for d in t["dims"]: n *= d
        t["values"] = n
        bw, bb = BLOCK.get(t["kind"], (0, 0))
        t["bytes"] = n // bw * bb if bw and n % bw == 0 else end - t["offset"]
        t["room"] = end - t["offset"]
        t["file"] = os.path.basename(path); t["at"] = base + t["offset"]
    return kv, tens

def role(name):
    m = re.match(r"blk\.(\d+)\.(.*)", name)
    return (int(m.group(1)), m.group(2)) if m else (-1, name)

def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    out = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
    if out: args.remove(out)
    allkv, alltens = {}, []
    for p in args:
        kv, tens = read(p)
        print("== %s: %d values, %d tensors, %.2f GB" % (os.path.basename(p), len(kv), len(tens), os.path.getsize(p) / 1e9))
        for k, v in kv.items():
            if k not in allkv: allkv[k] = v
        alltens += tens
    print("\n== values")
    for k, v in allkv.items():
        sv = json.dumps(v, ensure_ascii=False)
        print("  %-52s %s" % (k, sv if len(sv) < 150 else sv[:150] + "…"))
    print("\n== kinds")
    by = collections.defaultdict(lambda: [0, 0, 0])
    for t in alltens:
        b = by[t["kind"]]; b[0] += 1; b[1] += t["bytes"]; b[2] += t["values"]
    for k, (n, b, v) in sorted(by.items(), key=lambda x: -x[1][1]):
        print("  %-10s %5d tensors %9.3f GB %16d values" % (KIND.get(k, "kind %d" % k), n, b / 1e9, v))
    print("  total %.3f GB in %d tensors" % (sum(t["bytes"] for t in alltens) / 1e9, len(alltens)))
    print("\n== not in a block")
    for t in alltens:
        if role(t["name"])[0] < 0:
            print("  %-44s %-22s %-9s %10.1f MB  %s" % (t["name"], "x".join(map(str, t["dims"])), KIND.get(t["kind"], t["kind"]), t["bytes"] / 1e6, t["file"][-19:-5]))
    print("\n== a block's tensors: name, then for each distinct (shape, kind) the blocks that have it")
    roles = collections.OrderedDict()
    for t in alltens:
        l, r = role(t["name"])
        if l < 0: continue
        key = ("x".join(map(str, t["dims"])), KIND.get(t["kind"], str(t["kind"])))
        roles.setdefault(r, collections.OrderedDict()).setdefault(key, []).append((l, t["bytes"]))
    def spans(ls):
        ls = sorted(ls); out = []; a = b = ls[0]
        for x in ls[1:]:
            if x == b + 1: b = x
            else: out.append((a, b)); a = b = x
        out.append((a, b))
        return ",".join("%d" % a if a == b else "%d-%d" % (a, b) for a, b in out)
    for r, kinds in roles.items():
        for (shape, kind), ls in kinds.items():
            print("  %-34s %-20s %-9s %9.1f MB each  x%-3d blocks %s" % (r, shape, kind, ls[0][1] / 1e6, len(ls), spans([l for l, _ in ls])[:70]))
    if out:
        json.dump({"kv": {k: v for k, v in allkv.items()}, "tensors": alltens}, open(out, "w"), ensure_ascii=False)
        print("\nwritten", out)
main()
