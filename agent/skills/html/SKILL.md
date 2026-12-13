# HTML

Use pathlib or Jinja2 with escaped data. Produce a self-contained responsive
HTML document with inline CSS and JavaScript. Include viewport metadata, semantic
headings, meaningful alt text, keyboard control, contrast and flexible layouts.
Use CSS grid, SVG or a local chart. Plotly supports include_plotlyjs=True.
Avoid remote resources, external scripts, file access and network requests.

```python
from pathlib import Path
page = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Report</title><style>main{max-width:70ch;margin:auto;padding:4vw}</style>
<main><h1>Report</h1></main></html>"""
Path("/workspace/output/index.html").write_text(page, encoding="utf-8")
```

For a multi-file site, put local assets in output/assets and link with relative
paths. Only include files intended for distribution. The export will be a ZIP.
Pass "index.html" to render_file, then review_visuals. Check desktop and phone
results. Regenerate the full script to correct issues before export_file.
