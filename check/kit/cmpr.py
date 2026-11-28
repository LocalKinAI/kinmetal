import json,sys
a=json.load(open(sys.argv[1])); b=json.load(open(sys.argv[2]))
print(sys.argv[3], {k: (a[k]==b[k]) if not isinstance(a[k],dict) else (a[k].get("text")==b[k].get("text")) for k in a})
