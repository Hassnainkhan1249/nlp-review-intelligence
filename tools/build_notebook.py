"""Convert notebook_src.py ("# %%" / "# %% [markdown]" cells) into the .ipynb."""
import re
import sys
from pathlib import Path

import nbformat as nbf

src = Path(sys.argv[1]).read_text()
out = Path(sys.argv[2])
cells = []
for block in re.split(r"^# %%", src, flags=re.M)[1:]:
    header, _, body = block.partition("\n")
    body = body.strip("\n")
    if header.strip().startswith("[markdown]"):
        text = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in body.splitlines())
        cells.append(nbf.v4.new_markdown_cell(text))
    else:
        cells.append(nbf.v4.new_code_cell(body))
nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nb.metadata["language_info"] = {"name": "python"}
nbf.write(nb, out)
print(f"wrote {out} with {len(cells)} cells")
