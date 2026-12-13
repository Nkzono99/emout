# Reader test for a guide page

A subagent that sees only the guide file has none of the context you built up while writing, so it trips over whatever was explained in conversation but not written down. Use it for a new page and for a section whose API description changed.

Give the subagent the Japanese file first (in Claude Code: the `Agent` tool with `subagent_type="Explore"`), with questions a first-time user would ask. Example for the backtrace guide:

```
Agent(
  subagent_type="Explore",
  description="Reader-test the new backtrace guide (JA)",
  prompt="""
    Read docs/source/guide/backtrace.ja.md only. Do not read any other file.
    日本語でガイドを読み、emout を初めて触る日本語話者の視点で次の質問に答えてください:

      1. 単一種の粒子について、ある観測点での到達確率分布を計算するにはどうすればよいか？
      2. result.vxvz.plot() は具体的に何を描画する？ result.plot_energy_spectrum() とは何が違う？
      3. Dask を使ったリモート実行でも同じように動く？ 何を変える必要がある？
      4. fetch() は plot() と比べて何を手に入れるためのもの？
      5. 初見のユーザーが最もハマりそうな点は？

    各質問ごとに:
      - 回答（1〜3 文）
      - 不明瞭だった点 / ガイドが前提としている知識（1 文）
      - 根拠になるガイド内の引用（1 行）

    全体で 400 語以内。日本語で答えてください。
  """
)
```

Then run the same questions against the English file (`backtrace.md`) to confirm the mirror reads as well.

What to fix: anything the subagent got wrong, any assumption it called out, and any answer it had to infer from a code example because the prose did not say it.

Question starters by kind of guide:

- Quickstart / feature discovery: "How do I X?", "What does the default do if I pass nothing?", "What do I need installed first?"
- API-oriented guides (backtrace, boundaries, units): "What does this function return?", "Which arguments are required?", "How does this interact with remote execution?"
- Workflow guides (distributed, animation): "What is the difference between the compat mode and the explicit `remote()` mode?", "When do I use action=X vs action=Y?", "What does this not support?"
- Concept guides (plotting, inp, units): "What is the one thing I will get wrong on my first try?"

The page passes when the subagent answers without "the doc doesn't say" or "I'm inferring from the example", and the heading-parity check in `SKILL.md` still passes.
