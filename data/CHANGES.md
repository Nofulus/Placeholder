# Question-set changes after the trial run

Rule: only question *types* (and their per-type prompt instruction) may change after the trial run. Individual questions are never edited to flip a result. The final set is written after these changes, locked, and measured once.

## Trial run 1 (2026-12-05, 16 questions)

| Type | 3B accuracy | 7B accuracy |
|---|---|---|
| math | 0.75 | 1.00 |
| mc | 1.00 | 1.00 |
| extract | 0.25 | 0.00 |
| classify | 1.00 | 1.00 |

1. **extract instruction changed.** Both models answered in phrases ("84 plots", "the Okpik family", "designed by architect Tomas Lindqvist") where the passage's bare answer was asked for. That is a format failure, not a reading failure, so the instruction now asks for "only the answer itself: the shortest exact words copied from the passage (for example just the name, or just the number)". Grading stays exact match.
2. **Energy method changed (not a question change).** Trial run 1 subtracted an "idle" of about 12 W measured right after loading. The GPU holds 12 to 15 W for about 6 s after work before falling to its real idle of about 1.5 W, and its power reading only refreshes about once a second. The meter now uses the GPU's hardware energy counter and measures idle after a 12 s settle.
3. **Local address changed (not a question change).** Requests went to `localhost`, which on Windows tries IPv6 first and added about 2 s to every request. They now go to `127.0.0.1`; jobs take 0.1 to 5 s.

## Trial run 3 (per-job energy)

Jobs became short enough (0.14 s) that per-job energy was unreliable: one 0.14 s job read 13.9 J, which would mean about 100 W. The GPU's energy counter ticks about every 0.1 s (measured: median gap 0.099 s over 181 ticks), and the card stays in a high-power state for seconds after each job, so one job's tail lands in the next job's window.

4. **Energy method changed again (not a question change).** Energy is now measured per type block: all questions of a type run back to back, 3 times (outputs are identical each time: temperature 0, fixed seed), inside one meter window. Each job is credited block energy ÷ (questions × 3). Implied power is now a steady 66 to 73 W in every block.

## Trial run 4 (block energy)

The 3B was the more expensive model on mc (35 J vs 22 J per job) and classify (42 J vs 32 J), because it wrote paragraphs of reasoning (up to 532 characters) before a one-letter answer.

5. **mc and classify instruction changed.** Both now say "Reply with only one line, `ANSWER: <x>` ... Do not explain." Same prompt for both models; grading unchanged.

## Trial run 5 (current code)

| Type | 3B accuracy | 3B J/job | 7B accuracy | 7B J/job |
|---|---|---|---|---|
| math | 0.75 | 174.3 | 1.00 | 360.7 |
| mc | 1.00 | 6.2 | 1.00 | 11.6 |
| extract | 1.00 | 10.0 | 0.75 | 24.4 |
| classify | 1.00 | 5.4 | 1.00 | 11.5 |

No further changes. The final set (`questions_final.jsonl`, 60 new questions, 15 per type, none from the trial set) is written after this and measured once.

## Final run (locked set, measured once, 2026-12-05)

Run on commit 6953925 (the set was committed before the run). Output: `results/table_final.csv`, log `results/final_run.log`. Implied power 69 to 73 W in every block. No changes were made after it.
