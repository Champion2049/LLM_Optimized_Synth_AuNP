# Task brief for opencode (used verbatim for every extraction batch)

You are doing data extraction for a research dataset of gold nanoparticle syntheses.
The message that sent you here lists some input files and an output folder.

1. Read `experiments/llm_extraction/EXTRACTION_PROMPT.md`. It is the complete, fixed
   instruction set for what to extract and the JSON format. Follow it exactly.
2. For each listed input file `<in_dir>/<KEY>.txt`, read the whole file and write exactly one
   file `<out_dir>/<KEY>.json` holding only the JSON object described in the instructions:
   no markdown fences, no commentary. Use the DOI from the first line of the input as `"doi"`.
3. Do the files one at a time. Finish and write one file before reading the next.
4. Read each input file once, in full, and write its JSON straight away. Do not search,
   grep or re-read the input to double-check quotations afterwards: a script checks every
   quotation against the source, so extra checking only costs time and usage.

Hard rules:

- Read each input file yourself and write the JSON yourself. Do not write or run any script,
  program or regex to extract values.
- Every `"evidence"` string must be copied character for character from that input file:
  same spacing, symbols, dashes and typos. It is checked automatically, and a value whose
  evidence is not found verbatim is thrown away. A short exact quote beats a long paraphrase.
- Report only what the text states. Use `null` when it does not say. Never use outside knowledge.
- If a paper describes no gold synthesis at all, still write the file, with `"syntheses": []`.
- Do not create, edit, move or delete any other file. Do not run git.
- When every listed file has been written, reply with the single word DONE.
