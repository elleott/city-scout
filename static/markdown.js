/* Escape-first markdown for chat replies — no build step, no dependencies.
 *
 * `reply` is model-generated text on a public endpoint, so raw HTML is NEVER
 * trusted: every line is HTML-escaped first, and only a fixed whitelist of
 * markdown constructs is turned back into safe tags. Prompt-injected HTML
 * (say, text smuggled through a Places review) therefore renders as literal
 * text instead of executing. No raw HTML is passed through, ever.
 *
 * Exported twice: as a global for the browser's classic <script>, and via
 * module.exports so tests can require() it under Node.
 */
(function () {
  'use strict';

  var ESCAPES = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' };

  function esc(value) {
    return String(value == null ? '' : value).replace(/[&<>"']/g, function (c) {
      return ESCAPES[c];
    });
  }

  // Inline formatting on raw text (escapes it first). Code spans and links
  // are stashed behind NUL placeholders so the bold/italic passes can't chew
  // on their contents or on the HTML tags we just emitted.
  function inline(raw) {
    var text = esc(raw);
    var stash = [];
    function hold(html) {
      stash.push(html);
      return '\u0000' + (stash.length - 1) + '\u0000';
    }

    text = text.replace(/`([^`\n]+?)`/g, function (_, code) {
      return hold('<code>' + code + '</code>');
    });

    // `url` is already escaped, so it is safe to drop straight into an
    // attribute. Only a few protocols are allowed; everything else stays text.
    text = text.replace(/\[([^\]\n]+)\]\(((?:[^()\s]|\([^()\s]*\))+)\)/g, function (_, label, url) {
      if (!/^(https?:\/\/|mailto:|\/|#)/i.test(url)) return label;
      return hold('<a href="' + url + '" target="_blank" rel="noopener noreferrer">' +
        label + '</a>');
    });

    text = text.replace(/\*\*([^*\n]+?)\*\*/g, '<strong>$1</strong>');
    text = text.replace(/__([^_\n]+?)__/g, '<strong>$1</strong>');
    text = text.replace(/(^|[^*])\*([^*\n]+?)\*(?!\*)/g, '$1<em>$2</em>');
    text = text.replace(/(^|[^_])_([^_\n]+?)_(?!_)/g, '$1<em>$2</em>');

    return text.replace(/\u0000(\d+)\u0000/g, function (_, i) {
      return stash[Number(i)] || '';
    });
  }

  function renderMarkdown(source) {
    var lines = String(source == null ? '' : source)
      .replace(/\t/g, '  ').replace(/\r\n?/g, '\n').split('\n');
    var blocks = [];
    var chain = [];   // open lists, deepest last: { indent, ordered, items }
    var para = null;

    function flushPara() {
      if (para) { blocks.push(para); para = null; }
    }
    function closeLists() { chain = []; }

    function newList(indent, ordered) {
      var parent = chain.length ? chain[chain.length - 1] : null;
      var item = parent ? parent.items[parent.items.length - 1] : null;
      var list = { indent: indent, ordered: ordered, items: [] };
      if (item) (item.children || (item.children = [])).push(list);
      else blocks.push(list);
      chain.push(list);
      return list;
    }

    // `indent` is the raw leading-space count, so 2- and 4-space nesting both
    // work. Blank lines don't close a list (loose lists); the next item's
    // indent pops any deeper levels that belonged to the previous item.
    function addItem(indent, ordered, raw) {
      flushPara();
      while (chain.length && chain[chain.length - 1].indent > indent) chain.pop();
      var top = chain[chain.length - 1];
      if (!top || top.indent < indent || top.ordered !== ordered) {
        if (top && top.indent === indent) chain.pop();   // mixed ul/ol at one level
        top = newList(indent, ordered);
      }
      top.items.push({ text: inline(raw), children: [] });
    }

    for (var i = 0; i < lines.length; i++) {
      var line = lines[i];
      if (!line.trim()) { flushPara(); continue; }

      var hr = /^ {0,3}([-*_])(?:\s*\1){2,}\s*$/.exec(line);
      if (hr) { flushPara(); closeLists(); blocks.push({ hr: true }); continue; }

      var head = /^ {0,3}(#{1,6})\s+(.*)$/.exec(line);
      if (head) {
        flushPara(); closeLists();
        var level = head[1].length;
        var content = head[2].replace(/\s+#+\s*$/, '');
        blocks.push({ heading: level, text: inline(content) });
        continue;
      }

      var quote = /^ {0,3}>\s?(.*)$/.exec(line);
      if (quote) {
        flushPara(); closeLists();
        blocks.push({ quote: inline(quote[1]) });
        continue;
      }

      var item = /^(\s*)([-*+]|\d+[.)])\s+(.*)$/.exec(line);
      if (item) {
        addItem(item[1].length, /\d/.test(item[2]), item[3]);
        continue;
      }

      closeLists();
      if (!para) para = { paragraph: [] };
      para.paragraph.push(inline(line.trim()));
    }
    flushPara();

    function listHtml(list) {
      var tag = list.ordered ? 'ol' : 'ul';
      var html = '<' + tag + '>';
      for (var j = 0; j < list.items.length; j++) {
        var it = list.items[j];
        html += '<li>' + it.text;
        for (var k = 0; k < it.children.length; k++) html += listHtml(it.children[k]);
        html += '</li>';
      }
      return html + '</' + tag + '>';
    }

    var out = [];
    for (var b = 0; b < blocks.length; b++) {
      var block = blocks[b];
      if (block.hr) out.push('<hr>');
      else if (block.heading) {
        out.push('<h' + block.heading + '>' + block.text + '</h' + block.heading + '>');
      } else if (block.quote) out.push('<blockquote>' + block.quote + '</blockquote>');
      else if (block.paragraph) out.push('<p>' + block.paragraph.join('<br>') + '</p>');
      else if (block.items) out.push(listHtml(block));
    }
    return out.join('');
  }

  var api = { renderMarkdown: renderMarkdown, inline: inline, esc: esc };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  if (typeof globalThis !== 'undefined') globalThis.renderMarkdown = renderMarkdown;
})();
