import json
from pathlib import Path

p = Path(r"C:\Users\Administrator\Desktop\Nigeria Urban Heat Intelligence project\nuhi\notebook\13_rl_policy_diagnostics.ipynb")

with p.open("r", encoding="utf-8") as f:
    nb = json.load(f)

old = 'assert daily.groupby("policy").units.eq(BUDGET).all()'
new = 'assert daily["units"].eq(BUDGET).all(), "Some daily allocations do not equal the fixed budget."'

patched = False
for cell in nb["cells"]:
    if cell.get("cell_type") == "code":
        source = "".join(cell["source"])
        if old in source:
            source = source.replace(old, new)
            cell["source"] = source.splitlines(keepends=True)
            patched = True

if not patched:
    raise RuntimeError("The faulty assertion was not found. No notebook changes made.")

with p.open("w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

# Verify the saved notebook
with p.open("r", encoding="utf-8") as f:
    check = json.load(f)

all_code = "\n".join(
    "".join(c.get("source", []))
    for c in check["cells"] if c.get("cell_type") == "code"
)

assert old not in all_code
assert new in all_code

print("PATCH SUCCESSFUL")
print("Corrected assertion:", new)
print("Notebook:", p)
