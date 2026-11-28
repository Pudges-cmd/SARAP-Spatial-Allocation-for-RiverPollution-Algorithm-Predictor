"""Convert notebook_source.py (percent-format) to SARAP_real_data.ipynb using nbformat."""
import re, json

KERNEL_META = {
    "kernelspec": {
        "display_name": "SARAP venv (Python 3.12)",
        "language": "python",
        "name": "sarap-venv"
    },
    "language_info": {"name": "python", "version": "3.12.7"}
}

src = open("notebook_source.py", "r", encoding="utf-8").read()
lines = src.splitlines()

cells = []
current_type = None   # "code" or "markdown"
current_lines = []

def flush(cell_type, lines):
    src_text = "\n".join(lines).rstrip()
    if not src_text.strip():
        return
    if cell_type == "markdown":
        # Strip leading "# " from markdown lines
        clean = []
        for ln in src_text.splitlines():
            if ln.startswith("# "):
                clean.append(ln[2:])
            elif ln == "#":
                clean.append("")
            else:
                clean.append(ln)
        src_text = "\n".join(clean)
    cells.append({
        "cell_type": cell_type,
        "execution_count": None if cell_type == "code" else None,
        "metadata": {},
        "outputs": [],
        "source": src_text,
    })
    if cell_type == "markdown":
        cells[-1].pop("execution_count", None)
        cells[-1].pop("outputs", None)

i = 0
while i < len(lines):
    ln = lines[i]
    if ln.strip() == "# %% [markdown]":
        if current_type is not None:
            flush(current_type, current_lines)
        current_type = "markdown"
        current_lines = []
        i += 1
        continue
    if ln.strip() == "# %%":
        if current_type is not None:
            flush(current_type, current_lines)
        current_type = "code"
        current_lines = []
        i += 1
        continue
    if current_type is not None:
        current_lines.append(ln)
    i += 1

if current_type is not None:
    flush(current_type, current_lines)

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": KERNEL_META,
    "cells": cells,
}

out = "SARAP_real_data.ipynb"
with open(out, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

print(f"Written: {out}")
print(f"Total cells: {len(cells)}")
cc = sum(1 for c in cells if c['cell_type'] == 'code')
mc = sum(1 for c in cells if c['cell_type'] == 'markdown')
print(f"  Code cells: {cc}  Markdown cells: {mc}")
