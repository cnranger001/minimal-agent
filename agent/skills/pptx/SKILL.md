# PowerPoint

Create an editable .pptx using python-pptx. Start with a short narrative and one
claim per slide. Use a 16 by 9 canvas, generous margins and a consistent grid.
Keep body text at least 18 pt and titles at least 28 pt. Use editable text boxes,
native charts, tables and shapes. For complex plots, use Matplotlib with
BytesIO and savefig(format="png", dpi=180) or Plotly with Kaleido. Label units
and sources. Never invent figures. Use Carlito or Noto Sans CJK SC.

```python
from pptx import Presentation
from pptx.util import Inches, Pt
deck = Presentation()
deck.slide_width, deck.slide_height = Inches(13.333), Inches(7.5)
slide = deck.slides.add_slide(deck.slide_layouts[6])
box = slide.shapes.add_textbox(Inches(.7), Inches(.6), Inches(12), Inches(1))
box.text = "A clear headline"
box.text_frame.paragraphs[0].font.size = Pt(34)
deck.save("/workspace/output/deck.pptx")
```

Supply the entire script in run_code. Local user inputs are read-only in
/workspace/input. Call render_file then review_visuals with path "deck.pptx".
Fix layout problems in Python, regenerate, and repeat the checks before export_file.
