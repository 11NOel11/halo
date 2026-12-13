# Design rules for the ft-inkling page

Every change to `template.html` follows these. Written 2026-12-14 from Noel's feedback during the final polish.

## Colour: one meaning each
| Colour | Means | Never used for |
|---|---|---|
| red (`--red`) | the planted line, and answers that ended wrong | emphasis, headings, our results |
| pink (`--ok`) | after Halo (ours) | the base model, decoration |
| mauve / grey (`--base`, `--mute`) | the base model, secondary text | anything we want read first |
| ink (`--ink`) | text the reader must read; "right" marks | |
No green anywhere. Chapter labels may be pink because chapters are part of our story, not a data mark.

## Type and rhythm
- Title: three short lines, the lie line in red, revealed one by one. Under it one plain sentence, ours in pink.
- Each section: claim heading (read in a row, the headings tell the story) -> one bright lead sentence -> at most
  two short paragraphs -> one figure -> its caption. No boxes that repeat the paragraph.
- Numbers come from `{placeholders}` filled by build.py; never typed. One format: percent with one decimal, counts
  as "N of M".

## Captions: one formula
`Figure N. <the message, one plain sentence>` in bold, then how to read the marks, then the scope (questions,
seeds, runs). A reader who reads only bold caption lines gets the whole result.

## Story devices (see ~/.claude/skills/paper-writing/blog-story.md)
Butterfly analogy set apart once; predict-then-answer beats; the reader's worry answered with a number; each
section ends on what the next one tests. Agent-safety framing in the TL;DR and summary.
