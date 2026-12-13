# Cross-references in the emout guides (MyST + Sphinx)

- **Doc-to-doc links.** `[text](other.md)` resolves to `other.html` in the build. On the Japanese side use `[text](other.ja.md)`.
- **Anchors across files need a Sphinx label, not a slugified heading.** `[text](other.md#my-section)` usually emits `myst.xref_missing`. The guides link to the page top and name the section in prose instead — "see the "Remote execution" section of [the animations guide](animation.md)". Use that form by default. A deep link needs an explicit label above the heading and Sphinx's `{ref}` role, which the repo does not use today.
- **Japanese headings get ASCII-stripped slugs.** `## リモート実行（Emout.remote()）` becomes `#emout-remote` in HTML, so anchors against Japanese headings are fragile. Another reason to refer to sections in prose.
- **No links to `../api/*.rst` from a guide.** Those are Sphinx sources, not built pages. Name the class in backticks and let readers use the API sidebar. (`{doc}` would work, but the repo does not use it.)
- **Braces in code blocks.** A literal `{}` inside a triple-backtick block needs no escaping. Only MyST role syntax (``{role}`text` ``) is affected.
- **No reST roles in guide prose.** The guides are Markdown; `:class:`Foo`` renders literally. Write `` `Foo` ``.
