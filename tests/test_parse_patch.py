"""parse_patch must give the same result however the dataset stores the patch."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from synth_trajectories import parse_patch

GIT = """diff --git a/pkg/sql.py b/pkg/sql.py
index 1111111..2222222 100644
--- a/pkg/sql.py
+++ b/pkg/sql.py
@@ -1,4 +1,4 @@ def render(q):
 def render(q):
--- comment line in SQL
+-- fixed comment line in SQL
     return q

diff --git a/pkg/new.py b/pkg/new.py
new file mode 100644
index 0000000..3333333
--- /dev/null
+++ b/pkg/new.py
@@ -0,0 +1,2 @@
+X = 1
+Y = 2
diff --git a/run.sh b/run.sh
old mode 100644
new mode 100755
"""
def shape(files):
    return [(f["old"], f["new"], [(h["old_start"], h["old_len"], len(h["lines"])) for h in f["hunks"]]) for f in files]

want = shape(parse_patch(GIT))
assert want == [("pkg/sql.py", "pkg/sql.py", [(1, 4, 5)]), (None, "pkg/new.py", [(0, 0, 2)])], want
lines = parse_patch(GIT)[0]["hunks"][0]["lines"]
assert ("-", "-- comment line in SQL") in lines and ("+", "-- fixed comment line in SQL") in lines, lines
variants = {
    "crlf": GIT.replace("\n", "\r\n"),
    "escaped one-liner": json.dumps(GIT)[1:-1],
    "list of lines": GIT.split("\n"),
    "no diff --git": "\n".join(l for l in GIT.split("\n") if not l.startswith(("diff --git", "index ", "new file", "old mode", "new mode"))),
}
for name, v in variants.items():
    got = shape(parse_patch(v))
    assert got == want, (name, got)
    print(f"ok  {name}")
print("PARSE OK")
