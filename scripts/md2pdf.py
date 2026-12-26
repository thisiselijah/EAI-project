"""
把專案裡的 Markdown（docs/handout.md 等）轉成 PDF：Markdown → HTML（內建的小轉換器，不用裝套件）→ Chrome 無頭模式列印。

支援這個專案用到的語法：標題、表格、項目清單（可巢狀）、編號清單、程式碼區塊、粗體、行內程式碼、連結、圖片、分隔線、引用。

  python3 scripts/md2pdf.py docs/handout.md           # 輸出 docs/handout.pdf
  python3 scripts/md2pdf.py docs/dataset.md -o out.pdf
  python3 scripts/md2pdf.py docs/handout.md --html    # 只輸出 HTML（除錯用）
"""

from __future__ import annotations

import argparse
import html
import os
import re
import shutil
import subprocess
import sys
import tempfile

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

CSS = """
@page { size: A4; margin: 16mm 14mm 16mm 14mm; }
body { font-family: "PingFang TC", "Heiti TC", "Noto Sans CJK TC", sans-serif; font-size: 10pt;
       line-height: 1.55; color: #1a1a1a; }
h1 { font-size: 20pt; border-bottom: 2px solid #333; padding-bottom: 4px; margin: 0 0 10px; }
h2 { font-size: 14.5pt; border-bottom: 1px solid #bbb; padding-bottom: 3px; margin: 22px 0 8px;
     break-after: avoid; }
h3 { font-size: 12pt; margin: 16px 0 6px; break-after: avoid; }
h4 { font-size: 10.5pt; margin: 12px 0 4px; break-after: avoid; }
p { margin: 5px 0; }
ul, ol { margin: 4px 0 6px; padding-left: 22px; }
li { margin: 2px 0; }
table { border-collapse: collapse; width: 100%; margin: 8px 0 10px; font-size: 8.8pt; }
th, td { border: 1px solid #c8c8c8; padding: 3px 6px; vertical-align: top; text-align: left; }
th { background: #f0f0f0; }
tr { break-inside: avoid; }
code { font-family: Menlo, monospace; font-size: 8.6pt; background: #f3f3f3; padding: 0 3px;
       border-radius: 3px; }
pre { background: #f6f6f6; border: 1px solid #e0e0e0; padding: 8px; font-size: 7.6pt; line-height: 1.45;
      white-space: pre; overflow: hidden; break-inside: avoid; }
pre code { background: none; padding: 0; }
img { max-width: 92%; display: block; margin: 8px auto; break-inside: avoid; }
blockquote { border-left: 3px solid #ccc; margin: 6px 0; padding: 2px 10px; color: #555; }
hr { border: none; border-top: 1px solid #ddd; margin: 14px 0; }
a { color: #1a4fa0; text-decoration: none; }
"""


def inline(t: str) -> str:
    codes = []

    def keep(m):
        codes.append(m.group(1))
        return f"\x00{len(codes) - 1}\x00"

    t = re.sub(r"`([^`]+)`", keep, t)
    t = html.escape(t, quote=False)
    t = re.sub(r"!\[([^\]]*)\]\(([^)]+)\)", r'<img alt="\1" src="\2">', t)
    t = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', t)
    t = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", t)
    t = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<em>\1</em>", t)
    return re.sub(r"\x00(\d+)\x00", lambda m: f"<code>{html.escape(codes[int(m.group(1))], quote=False)}</code>", t)


def split_row(line: str):
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|"):
        line = line[:-1]
    cells, cur, in_code = [], "", False
    for ch in line:
        if ch == "`":
            in_code = not in_code
        if ch == "|" and not in_code:
            cells.append(cur)
            cur = ""
        else:
            cur += ch
    cells.append(cur)
    return [c.strip() for c in cells]


LIST = re.compile(r"^(\s*)([-*]|\d+\.)\s+(.*)$")


def render_list(lines):
    """lines: [(indent, ordered, text)]，依縮排產生巢狀清單"""
    out, stack = [], []  # stack: [(indent, tag)]
    for ind, ordered, text in lines:
        tag = "ol" if ordered else "ul"
        while stack and ind < stack[-1][0]:
            out.append(f"</li></{stack.pop()[1]}>")
        if not stack or ind > stack[-1][0]:
            out.append(f"<{tag}><li>")
            stack.append((ind, tag))
        else:
            out.append("</li><li>")
        out.append(inline(text))
    while stack:
        out.append(f"</li></{stack.pop()[1]}>")
    return "".join(out)


def convert(md: str) -> str:
    lines = md.split("\n")
    out, i, para = [], 0, []

    def flush():
        if para:
            out.append("<p>" + "<br>".join(inline(p) for p in para) + "</p>")
            para.clear()

    while i < len(lines):
        line = lines[i]
        s = line.strip()
        if s.startswith("```"):
            flush()
            i += 1
            buf = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                buf.append(lines[i])
                i += 1
            out.append("<pre><code>" + html.escape("\n".join(buf)) + "</code></pre>")
            i += 1
            continue
        if not s:
            flush()
            i += 1
            continue
        m = re.match(r"^(#{1,6})\s+(.*)$", s)
        if m:
            flush()
            n = len(m.group(1))
            out.append(f"<h{n}>{inline(m.group(2))}</h{n}>")
            i += 1
            continue
        if re.match(r"^(-{3,}|\*{3,})$", s):
            flush()
            out.append("<hr>")
            i += 1
            continue
        if s.startswith("|") and i + 1 < len(lines) and re.match(r"^\s*\|?\s*:?-{2,}", lines[i + 1]):
            flush()
            head = split_row(s)
            i += 2
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(split_row(lines[i]))
                i += 1
            t = ["<table><thead><tr>" + "".join(f"<th>{inline(c)}</th>" for c in head) + "</tr></thead><tbody>"]
            for r in rows:
                r = r + [""] * (len(head) - len(r))
                t.append("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r[:len(head)]) + "</tr>")
            out.append("".join(t) + "</tbody></table>")
            continue
        if s.startswith(">"):
            flush()
            buf = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                buf.append(lines[i].strip()[1:].strip())
                i += 1
            out.append("<blockquote>" + convert("\n".join(buf)) + "</blockquote>")
            continue
        if LIST.match(line):
            flush()
            items = []
            while i < len(lines):
                m = LIST.match(lines[i])
                if m:
                    items.append([len(m.group(1).expandtabs(4)), m.group(2)[0].isdigit(), m.group(3)])
                elif lines[i].strip() and lines[i].startswith(" ") and items:
                    items[-1][2] += " " + lines[i].strip()  # 清單項目的續行
                else:
                    break
                i += 1
            out.append(render_list(items))
            continue
        para.append(s)
        i += 1
    flush()
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description="Markdown → PDF（Chrome 無頭模式）")
    ap.add_argument("md")
    ap.add_argument("-o", "--out")
    ap.add_argument("--html", action="store_true", help="只輸出 HTML")
    a = ap.parse_args()

    src = os.path.abspath(a.md)
    with open(src, encoding="utf-8") as f:
        body = convert(f.read())
    title = os.path.splitext(os.path.basename(src))[0]
    doc = (f'<!DOCTYPE html><html lang="zh-Hant"><head><meta charset="utf-8"><title>{title}</title>'
           f"<style>{CSS}</style></head><body>{body}</body></html>")
    # HTML 放在 Markdown 同一個資料夾，圖片的相對路徑才找得到
    fd, tmp_html = tempfile.mkstemp(suffix=".html", prefix=f".{title}-", dir=os.path.dirname(src))
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(doc)
    if a.html:
        out = a.out or os.path.splitext(src)[0] + ".html"
        shutil.move(tmp_html, out)
        print(out)
        return
    out = os.path.abspath(a.out or os.path.splitext(src)[0] + ".pdf")
    chrome = CHROME if os.path.exists(CHROME) else shutil.which("google-chrome") or shutil.which("chromium")
    if not chrome:
        os.remove(tmp_html)
        sys.exit("找不到 Chrome；可以用 --html 輸出後自己用瀏覽器列印")
    try:
        subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        "--allow-file-access-from-files", f"--print-to-pdf={out}", "file://" + tmp_html],
                       check=True, capture_output=True, timeout=120)
    finally:
        os.remove(tmp_html)
    print(f"{out}（{os.path.getsize(out) / 1024:.0f} KB）")


if __name__ == "__main__":
    main()
