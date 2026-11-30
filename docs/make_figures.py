"""Draws the README figures. Every message shown is from a real qwen3:4b run.

    python make_figures.py FONT_DIR OUT_DIR

FONT_DIR needs SourceSans3.ttf and SourceCodePro.ttf (variable, from Google Fonts).
Text is converted to outlines so it looks the same everywhere.
"""
import sys
from pathlib import Path
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen

FD, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)


class Face:
    def __init__(self, key, file, wght):
        self.key, f = key, instantiateVariableFont(TTFont(FD / file), {"wght": wght})
        self.cmap, self.gs, self.hmtx, self.upm = f.getBestCmap(), f.getGlyphSet(), f["hmtx"], f["head"].unitsPerEm

    def width(self, s, size):
        return sum(self.hmtx[self.cmap[ord(c)]][0] for c in s) * size / self.upm


FACES = {k: Face(k, f, w) for k, f, w in (
    ("sans", "SourceSans3.ttf", 400), ("bold", "SourceSans3.ttf", 600),
    ("mono", "SourceCodePro.ttf", 400), ("monob", "SourceCodePro.ttf", 600))}

# One colour per kind of message: (pale fill, strong, text on strong)
LIGHT = dict(ink="#1F2328", muted="#59636E", line="#818B98",
             user=("#DDEBF7", "#0969A8", "#FFFFFF"), call=("#FBE4D3", "#BC4C00", "#FFFFFF"),
             result=("#D8F0E5", "#0B7A55", "#FFFFFF"), answer=("#F4DEEB", "#A33F78", "#FFFFFF"))
DARK = dict(ink="#E6EDF3", muted="#9198A1", line="#7D8590",
            user=("#12304A", "#6CB6F5", "#0B1520"), call=("#43260F", "#F0954E", "#1E0F03"),
            result=("#0F3A2B", "#3CC596", "#04170F"), answer=("#42203A", "#E79AC6", "#210B19"))


class Fig:
    def __init__(self, w, h, title, desc, pal):
        self.w, self.h, self.title, self.desc, self.p = w, h, title, desc, pal
        self.glyphs, self.body = {}, []

    def text(self, x, y, s, size=16, face="sans", fill=None, anchor="start"):
        f = FACES[face]
        if anchor == "end": x -= f.width(s, size)
        if anchor == "middle": x -= f.width(s, size) / 2
        k, uses, cx = size / f.upm, [], 0
        for c in s:
            g = f.cmap[ord(c)]
            gid = f"{face}{ord(c)}"
            if gid not in self.glyphs:
                pen = SVGPathPen(f.gs, ntos=lambda v: f"{v:.0f}")
                f.gs[g].draw(TransformPen(pen, (1, 0, 0, -1, 0, 0)))
                self.glyphs[gid] = pen.getCommands()
            if self.glyphs[gid]: uses.append(f'<use href="#{gid}" x="{cx}"/>')
            cx += f.hmtx[g][0]
        self.body.append(f'<g transform="translate({x:.1f} {y:.1f}) scale({k:.5f})" fill="{fill or self.p["ink"]}">{"".join(uses)}</g>')

    def cell(self, x, y, w, h, kind, lines, strong=False, new=False, mono=False, size=None):
        pale, st, on = self.p[kind]
        size = size or (14.5 if mono else 16)
        self.body.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="2" fill="{st if strong else pale}"'
                         + (f' stroke="{st}" stroke-width="1.5"' if new else "") + "/>")
        lead = size * 1.25
        top = y + h / 2 - (len(lines) - 1) * lead / 2 + size * .34
        for i, l in enumerate(lines):
            wd = FACES["mono" if mono else "sans"].width(l, size)
            if wd > w - 16: print(f"  OVERFLOW {wd - (w - 16):.0f}px: {l}")
            self.text(x + 10, top + i * lead, l, size, "mono" if mono else "sans", on if strong else self.p["ink"])

    def arrow(self, pts, color=None):
        c = color or self.p["line"]
        (x1, y1), (x2, y2) = pts[-2:]
        dx, dy = (x2 > x1) - (x2 < x1), (y2 > y1) - (y2 < y1)
        end = (x2 - dx * 7, y2 - dy * 7)
        d = "M" + "L".join(f"{a} {b}" for a, b in pts[:-1] + [end])
        self.body.append(f'<path d="{d}" fill="none" stroke="{c}" stroke-width="1.5"/>')
        self.body.append(f'<path d="M{x2} {y2}L{x2-dx*9-dy*4.5} {y2-dy*9-dx*4.5}L{x2-dx*9+dy*4.5} {y2-dy*9+dx*4.5}Z" fill="{c}"/>')

    def line(self, x1, y1, x2, y2, dots=False):
        self.body.append(f'<path d="M{x1} {y1}L{x2} {y2}" stroke="{self.p["line"]}" stroke-width="1"' + (' stroke-dasharray="1 5" stroke-linecap="round"' if dots else "") + "/>")

    def save(self, name):
        defs = "".join(f'<path id="{i}" d="{d}"/>' for i, d in self.glyphs.items() if d)
        (OUT / name).write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" width="{self.w}" height="{self.h}" role="img" aria-labelledby="t d">'
            f'<title id="t">{self.title}</title><desc id="d">{self.desc}</desc><defs>{defs}</defs>\n' + "\n".join(self.body) + "\n</svg>\n",
            encoding="utf-8", newline="\n")


def context(pal):
    f = Fig(1000, 486, "What the model sees on each call",
            "Three calls to the model in one run. The first has 1 message, the second 3 and the third 5. Each reply and tool result is added to the next call.", pal)
    xs, w, top, pitch, h = [112, 412, 712], 276, 66, 62, 52
    q = ["What's the weather in Hyderabad,", "in Fahrenheit?"]
    rows = [("user", "user", q, 0), ("call", "tool call", ["get_weather(", '  location="Hyderabad")'], 1),
            ("result", "tool result", ["The weather in Hyderabad is sunny", "with a high of 25°C."], 0),
            ("call", "tool call", ["to_farenheit(celsius=25)"], 1), ("result", "tool result", ["77.0"], 1),
            ("answer", "answer", ["The weather in Hyderabad is sunny", "with a high of 77°F."], 0)]
    for i, x in enumerate(xs):
        f.text(x, 20, f"Call {i+1}", 19, "bold")
        n = 2 * i + 1
        f.text(x, 43, f"The model gets {n} message{'s' if n > 1 else ''}", 15.5, fill=pal["muted"])
    for r, (kind, name, lines, mono) in enumerate(rows):
        y = top + r * pitch
        f.text(0, y + h / 2 + 5, name, 16, "bold", pal[kind][1])
        for c, x in enumerate(xs):
            reply = 2 * c + 1
            if r <= reply:
                f.cell(x, y, w, h, kind, lines, strong=r == reply, new=r == reply - 1 and c > 0, mono=bool(mono))
    for c, name in ((0, "get_weather"), (1, "to_farenheit")):
        y = top + (2 * c + 2) * pitch
        f.text(xs[c], y + 21, "Python runs the tool and adds its", 15.5, fill=pal["muted"])
        f.text(xs[c], y + 40, "result to the next call.", 15.5, fill=pal["muted"])
        f.arrow([(xs[c] + 238, y + h / 2), (xs[c + 1] - 4, y + h / 2)])
    y = top + 6 * pitch + 18
    f.text(xs[2], y, "No tool call, so the loop ends.", 15.5, fill=pal["muted"])
    f.body.append(f'<rect x="{xs[0]}" y="{y-13}" width="22" height="15" rx="2" fill="{pal["call"][1]}"/>')
    f.text(xs[0] + 30, y, "the model's reply", 15.5, fill=pal["muted"])
    f.body.append(f'<rect x="{xs[0]+160}" y="{y-13}" width="22" height="15" rx="2" fill="{pal["call"][0]}"/>')
    f.text(xs[0] + 190, y, "what it was sent", 15.5, fill=pal["muted"])
    return f


def graph(pal):
    f = Fig(1000, 404, "A graph and the code that defines it",
            "Each line of the nodes dictionary sits beside the node it creates. start goes to llm, llm goes to check. check goes to tools, or stops if it returns None. tools goes back to llm.", pal)
    ys = [30, 108, 186, 264]
    code = ['"start": StartNode("start", next="llm"),', '"llm": LLMNode("llm", model, tools, next="check"),',
            '"check": DecisionNode("check", needs_tools),', '"tools": ToolNode("tools", tools, next="llm"),']
    names = ["start", "llm", "check", "tools"]
    nx, nw, nh, cw = 590, 104, 40, FACES["mono"].width("0", 16)
    for y, l, n in zip(ys, code, names):
        i = l.find("next=")
        if i < 0: i = l.find("needs_tools")
        j = l.rfind(")")
        f.text(0, y + 5, l[:i], 16, "mono"); f.text(i * cw, y + 5, l[i:j], 16, "monob", pal["user"][1]); f.text(j * cw, y + 5, l[j:], 16, "mono")
        f.line(len(l) * cw + 10, y, nx - 8, y, dots=True)
        f.body.append(f'<rect x="{nx}" y="{y-nh/2}" width="{nw}" height="{nh}" rx="2" fill="none" stroke="{pal["ink"]}" stroke-width="1.5"/>')
        f.text(nx + nw / 2, y + 6, n, 17, "monob", anchor="middle")
    cx, A = nx + nw / 2, pal["user"][1]
    for a, b, l in ((0, 1, 'next="llm"'), (1, 2, 'next="check"'), (2, 3, 'returns "tools"')):
        f.arrow([(cx, ys[a] + nh / 2), (cx, ys[b] - nh / 2 - 2)], A)
        f.text(cx + 12, (ys[a] + ys[b]) / 2 + 5, l, 14.5, "mono", A)
    r = nx + nw
    f.arrow([(r, ys[2]), (r + 92, ys[2])], A)
    f.text(r + 14, ys[2] - 9, "None", 14.5, "mono", A); f.text(r + 102, ys[2] + 6, "stop", 17, "bold")
    f.arrow([(r, ys[3]), (r + 178, ys[3]), (r + 178, ys[1]), (r + 2, ys[1])], A)
    f.text(r + 190, (ys[1] + ys[3]) / 2 + 5, 'next="llm"', 14.5, "mono", A)
    f.text(0, 338, "def needs_tools(state):", 16, "mono")
    f.text(0, 362, '    return "tools" if state["reply"]["tool_calls"] else None', 16, "mono")
    return f


def agents(pal):
    f = Fig(1000, 572, "One run with two agents",
            "What three agents read and write over 43 seconds. At 21 seconds the researcher's answer reaches the lead as a tool result and the summarizer as a user message.", pal)
    xs, w, top, pitch, h = [64, 382, 700], 288, 40, 62, 52
    for x, n in zip(xs, ("Lead", "Researcher", "Summarizer")):
        f.text(x, 20, n, 19, "bold")
    ask = ["Please research the latest", "advancements in AI and provide…"]
    facts = ["1. Small language models can now", "run on laptops. 2. Agents can call…"]
    short = ["Small language models run on", "laptops, agents call tools, and…"]
    Y = lambda r: top + r * pitch
    C = [(0, 0, "user", ask, 0), (1, 0, "user", ask, 0),
         (1, 1, "call", ["research_tool(query=", '  "latest advancements in AI")'], 1), (1, 2, "result", facts, 0),
         (1, 3, "answer", facts, 0), (0, 3, "result", facts, 0), (2, 3, "user", facts, 0),
         (2, 4, "call", ["summarize_tool(text=", '  "1. Small language models…")'], 1), (2, 5, "result", ["Summary: 1. Small language models", "can now run on laptops. 2. Agents…"], 0),
         (2, 6, "answer", short, 0), (0, 6, "result", short, 0), (0, 7, "answer", short, 0)]
    for r, t in ((0, "0 s"), (1, "1 s"), (3, "21 s"), (4, "29 s"), (6, "41 s"), (7, "43 s")):
        f.text(0, Y(r) + h / 2 + 5, t, 15.5, fill=pal["muted"])
    for c, r, kind, lines, mono in C:
        f.cell(xs[c], Y(r), w, h, kind, lines, strong=r == 3, mono=bool(mono))
    m = lambda r: Y(r) + h / 2
    f.arrow([(xs[0] + w + 3, m(0)), (xs[1] - 3, m(0))]); f.arrow([(xs[1] - 3, m(3)), (xs[0] + w + 3, m(3))])
    f.arrow([(xs[1] + w + 3, m(3)), (xs[2] - 3, m(3))]); f.arrow([(xs[2] - 3, m(6)), (xs[0] + w + 3, m(6))])
    y = Y(8) + 18
    x = xs[0]
    for kind, n in (("user", "user"), ("call", "tool call"), ("result", "tool result"), ("answer", "answer")):
        f.body.append(f'<rect x="{x}" y="{y-3}" width="22" height="15" rx="2" fill="{pal[kind][1]}"/>')
        f.text(x + 30, y + 10, n, 15.5, fill=pal["muted"]); x += 30 + FACES["sans"].width(n, 15.5) + 28
    return f


for name, fn in (("context", context), ("graph", graph), ("agents", agents)):
    fn(LIGHT).save(f"{name}-light.svg"); fn(DARK).save(f"{name}-dark.svg")
