#!/usr/bin/env python3
# gen_grids.py <ggml-common.h> > src/grids.rs: the tables the i-quants are decoded with, copied from llama.cpp (MIT) as Rust.
import re, sys
src = open(sys.argv[1]).read()
want = {"kmask_iq2xs": "u8", "ksigns_iq2xs": "u8", "iq2s_grid": "u64", "iq3xxs_grid": "u32", "iq3s_grid": "u32", "kvalues_iq4nl": "i8",
        "iq2xxs_grid": "u64", "iq2xs_grid": "u64", "iq1s_grid": "u64"}
sizes = {"NGRID_IQ1S": 2048}
print("//! The tables llama.cpp decodes its i-quants with (ggml/src/ggml-common.h, MIT), copied by tools/gen_grids.py: do not edit.")
print("#![allow(clippy::unreadable_literal)]")
for name, ty in want.items():
    m = re.search(r"GGML_TABLE_BEGIN\(\w+, %s, (\w+)\)(.*?)GGML_TABLE_END\(\)" % name, src, re.S)
    n = sizes.get(m.group(1)) or int(m.group(1))
    vals = re.findall(r"-?0x[0-9a-fA-F]+|-?\d+", m.group(2))
    assert len(vals) == n, (name, len(vals), n)
    print("\npub static %s: [%s; %d] = [" % (name.upper(), ty, n))
    for i in range(0, n, 8):
        print("    " + ", ".join(vals[i:i + 8]) + ",")
    print("];")
