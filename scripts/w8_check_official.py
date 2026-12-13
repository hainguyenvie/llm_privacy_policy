"""Week 8: check that scripts/w8_odm.py copies the official helpers and prompts verbatim (AST / string equality).
Reads external/odm/run_pipeline.py as text only (ast.parse, no execution). Usage: python -I scripts/w8_check_official.py
"""
import ast
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import w8_odm as O  # noqa: E402

FUNCS = ["build_fuzzy_regex", "build_replacement_map", "apply_replacement", "restore_response", "apply_transformation",
         "compute_transformation_stats", "extract_json_response"]


def defs(path):
    t = ast.parse(open(path).read())
    return {n.name: n for n in ast.walk(t) if isinstance(n, ast.FunctionDef)}, t


off, offt = defs(os.path.join(ROOT, "external", "odm", "run_pipeline.py"))
ours, _ = defs(os.path.join(HERE, "w8_odm.py"))
ok = 0
for f in FUNCS:
    same = ast.dump(off[f]) == ast.dump(ours[f])
    ok += same
    print(f"{'OK ' if same else 'DIFF'} {f}")
consts = {}
for n in ast.walk(offt):
    if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
        if n.targets[0].id in ("sensitivity_system_prompt", "utility_system_prompt", "user_prompt"):
            v = n.value
            if isinstance(v, ast.Constant):
                consts[n.targets[0].id] = v.value
            else:  # f-string -> render with sentinel values
                consts[n.targets[0].id] = "".join(p.value if isinstance(p, ast.Constant) else
                                                  {"message_A": "<<A>>", "message_B": "<<B>>"}[p.value.id]
                                                  for p in v.values)
checks = [("sensitivity_system_prompt", O.SENSITIVITY_SYSTEM_PROMPT),
          ("utility_system_prompt", O.UTILITY_SYSTEM_PROMPT),
          ("user_prompt", O.SENSITIVITY_USER_PROMPT.format(message_A="<<A>>", message_B="<<B>>"))]
for name, mine in checks:
    same = consts[name] == mine
    ok += same
    print(f"{'OK ' if same else 'DIFF'} prompt {name}")
um = [n for n in ast.walk(offt) if isinstance(n, ast.JoinedStr) and any(
    isinstance(p, ast.Constant) and "<user_message>" in p.value for p in n.values)]
rendered = "".join(p.value if isinstance(p, ast.Constant) else "{" + p.value.id + "}" for p in um[0].values)
mine = O.utility_user_prompt("{user_message}", "{message_A}", "{message_B}")
ok += rendered == mine
print(f"{'OK ' if rendered == mine else 'DIFF'} utility user message format")
total = len(FUNCS) + len(checks) + 1
print(f"{ok}/{total} identical")
sys.exit(0 if ok == total else 1)
