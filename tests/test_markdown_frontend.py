"""The chat renders the coordinator's markdown reply as HTML.

The renderer is escape-first: model output on a public endpoint must never be
able to inject raw HTML. Tests run the pure JS function under Node (skipped
when Node is absent) and assert both the formatting and the safety boundary.
No live APIs, no fixtures needed.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

STATIC = Path(__file__).resolve().parent.parent / "static"
MARKDOWN_JS = STATIC / "markdown.js"

HARNESS = """
const { renderMarkdown } = require(process.argv[1]);
let buf = '';
process.stdin.setEncoding('utf8');
process.stdin.on('data', chunk => buf += chunk);
process.stdin.on('end', () => {
  process.stdout.write(JSON.stringify(JSON.parse(buf).map(renderMarkdown)));
});
"""

REPORTED_REPLY = """---

### Timed Itinerary (America/Los_Angeles Time)

- **Pittock Mansion**
  - **Time:** 09:00 – 10:00
  - **Travel time:** 0 min
  - **Cost:** Estimate not listed
  - *Details:* Historic 1914 mansion museum.

- **Portland Japanese Garden**
  - **Time:** 10:16 – 11:16
  - *Details:* Serene 5.5-acre traditional Japanese garden.
"""

CASES = [
    REPORTED_REPLY,
    "<img src=x onerror=alert(1)> <script>alert(1)</script> "
    "[bad](javascript:alert(1)) [ok](https://example.com) a < b & c",
    "**bold** and *italic* and `code`",
    "1. one\n2. two",
    "",
    "## Heading\n\n> a note\n\n---\n",
]


@pytest.mark.skipif(shutil.which("node") is None, reason="node not available")
def test_markdown_rendering_and_xss_boundary() -> None:
    proc = subprocess.run(
        ["node", "-e", HARNESS, str(MARKDOWN_JS)],
        input=json.dumps(CASES),
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, f"node failed: {proc.stderr}"
    itinerary, unsafe, inline, ordered, empty, blocks = json.loads(proc.stdout)

    # The reported reply becomes real structure, not literal markdown.
    assert "<h3>" in itinerary and "<hr>" in itinerary
    assert "<strong>Time:</strong>" in itinerary
    assert "<em>Details:</em>" in itinerary
    assert itinerary.count("<ul>") >= 3  # outer list + one nested list per stop
    assert "###" not in itinerary and "**" not in itinerary

    # Escape-first: only whitelisted tags can appear, so no <img>, <script>
    # or event-handler attribute can ever come from the reply.
    assert "&lt;img" in unsafe and "&amp;" in unsafe and "&lt; b" in unsafe
    assert "javascript:" not in unsafe
    assert 'href="javascript:' not in unsafe
    assert '<a href="https://example.com"' in unsafe
    emitted = set(re.findall(r"<([a-zA-Z][a-zA-Z0-9]*)", unsafe))
    assert emitted <= {
        "p", "a", "code", "strong", "em", "br", "hr", "ul", "ol", "li",
        "blockquote", "h1", "h2", "h3", "h4", "h5", "h6",
    }

    assert "<strong>bold</strong>" in inline
    assert "<em>italic</em>" in inline
    assert "<code>code</code>" in inline
    assert "<ol>" in ordered and "<li>one</li>" in ordered and "<li>two</li>" in ordered
    assert empty == ""
    assert "<h2>" in blocks and "<blockquote>" in blocks and "<hr>" in blocks


def test_chat_wires_the_renderer() -> None:
    """markdown.js loads before app.js; only assistant replies use innerHTML."""
    index = (STATIC / "index.html").read_text()
    assert index.index("/static/markdown.js") < index.index("/static/app.js")

    app = (STATIC / "app.js").read_text()
    assert "renderMarkdown(text)" in app
    assert "div.classList.add('rendered')" in app
    assert "div.textContent = text" in app  # user messages stay plain text

    css = (STATIC / "styles.css").read_text()
    assert ".msg.rendered" in css
