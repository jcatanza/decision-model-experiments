# Limits

What this project cannot show, what went differently from the plans, and what a reader does not get to see. Claude wrote this page on 29 December 2026 from the reports and the logs.

## What the results do not show

**Fourth downs**

1. **The scores measure agreement with nfl4th, not games won.** nfl4th supplied the training answers and the scoring. Its win estimates matched real results closely from 2014 to 2024 (47.6% said, 47.3% won), but that check does not test its advice on single plays.
2. **The scored plays come from the training season.** They are 651 plays from 57 games of 2025 that were kept out of training. The 2026 plays are the final test, and it has not been run.
3. **Most of the models read two of nfl4th's own estimates.** The heuristic rules did not. On the game state alone, Unsloth's model led the rules by 0.045 points, with a 95% range that includes zero.
4. **The 651 plays were used many times.** Batches 1 to 4 all report scores on them, so the best rows in the README's table may look slightly better than they are.
5. **57 games are few.** The ranges come from redrawing whole games. They do not rank the four best models.

**Poker**

6. **Exact match ignores the cost of a miss.** PokerBench gives no value for each move.
7. **The scored decisions come from PokerBench's training files.** They are not PokerBench's published test, so the scores do not compare with published ones. We did not look for closely related hands in both the training and the scored decisions.
8. **4-bit LoRA was named the best LoRA method after its scores were seen.** That tilts its narrow lead over the head-only method in its favour.
9. **The rsLoRA result covers one setting.** Its rank and its scale both differed from ordinary LoRA's.
10. **The trained models almost never bet,** although the solver bets on 28% of the decisions where checking is free.
11. **The large hosted models were not trained, and answered under different settings.** Only Claude Opus 5.5 reasoned first, and it answered 500 decisions, not 3,300.

**Crowd forecasts**

12. **More than half of the newer Manifold questions had no known outcome.** If those questions resolve YES slightly more often than the resolved ones, the main gain disappears.
13. **Comparing the rules with "always bet no" was not planned.** It was added after the results were seen.
14. **The ForecastBench check is a practice run.** It covers 917 questions and one small text model. The real test waits until after 31 January 2027.

## What went differently from the plans

- **Limits missed and then accepted.** Batch 4 missed its agreement check with batch 3 twice, and Joseph accepted the second miss. Its reading check was loosened after it stopped a trial.
- **Cost caps raised.** Batch 4's rose from 6 to 9 compute units, and batch 5's from 40 to 48.
- **Runs lost.** Seven runs failed or stopped early.
- **Conclusions corrected.** Several of Claude's readings were wrong at first.

[`decision_history.md`](decision_history.md) lists each of these with its request number.

## What Claude did

Claude proposed most of the plans, wrote the code and the reports, and ran the checks. Joseph set the goals, approved the plans and the spending, started the Colab runs, and made the decisions. No independent person has checked the code or the results. The rebuild described in [`results_trace.md`](results_trace.md) was also done by Claude, on the project's own laptop.

One of the hosted models scored on poker, Claude Opus 5.5, comes from the company that makes Claude. The rule for reading its replies was changed after its first replies were seen, because it often reasoned before giving its letter. The Opus report gives its score under both rules: 68.4% and 52.6%. The new rule was fixed before the last 400 of its 500 decisions, and Opus scored 67.5% on those.

## What was removed or is missing

- **Passages in the logs.** The published logs have passages taken out, each marked with a reason: other people, other projects, account details, private links, and remarks the author chose to leave out. No removal changes a result or a cost.
- **The original commit history.** The history here was rewritten to take out private details, so old commit numbers no longer work. [`old_commits_to_new.txt`](old_commits_to_new.txt) matches old to new.
- **The discussions on pull requests 1 to 30.** They stay in a private archive.
- **Records that never existed.** The exact number that batch 5's last run was billed is not known; its cost comes from the notebook's clock.
- **Source data.** The football play-by-play, Manifold's files, SPROUT and ForecastBench's questions are not copied here. Their owners publish them, and [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md) gives links and terms.

## What a rebuild can and cannot do

The main scores can be rebuilt from the saved predictions, without a graphics card. Fitting the small layers again can move a score slightly, as [`results_trace.md`](results_trace.md) shows. Training again will not give exactly the same models: graphics cards and library versions change small details, and the hosted models may answer differently or be withdrawn.
