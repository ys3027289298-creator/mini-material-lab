"""Inline the generated JSON into report_template.html -> thinfilm_report.html."""
import json
import os

HERE = os.path.dirname(__file__)
with open(os.path.join(HERE, "report_template.html")) as f:
    tpl = f.read()

payload = {}
for key, fname in [
    ("convergence", "convergence.json"),
    ("required", "required_n.json"),
    ("savings", "savings.json"),
    ("swatches", "swatches.json"),
    ("spectra", "spectra.json"),
]:
    with open(os.path.join(HERE, "data", fname)) as f:
        payload[key] = json.load(f)

# "</script>" can't appear inside an inline script; guard it defensively.
data_js = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
out = tpl.replace("/*__DATA__*/", data_js)
dest = os.path.join(HERE, "thinfilm_report.html")
with open(dest, "w") as f:
    f.write(out)
print("wrote", dest, f"{os.path.getsize(dest)//1024} KB")
