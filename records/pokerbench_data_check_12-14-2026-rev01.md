# PokerBench training files: download and data checks

Claude wrote this on 14 December 2026 for Joseph Catanzarite (request 219). Request 219 approved batch 5's download and its cap of 40 compute units. Batch 5 compares four ways of training a decision model on PokerBench, a public set of poker decisions. Each decision comes with the move a solver chose, called the gold answer. A solver is a program that computes the best play.

Batch 5's plan left five checks until the files were on the laptop. This report gives their answers. No model ran, and the work spent no compute units.

## Findings

### The download

1. **The four training files arrived whole.** They hold 709,636,483 bytes, exactly the plan's figure. They come from revision 7ac61f961c81a50fc0f667820b2fb0e432dfec0d, a fixed version of the dataset. Three files matched Hugging Face's SHA-256 (Secure Hash Algorithm, 256-bit) fingerprint, and the fourth matched its git fingerprint. A fingerprint is a 64- or 40-character code computed from every byte, so one changed byte changes it. The files sit in `~/data/pokerbench`, outside every git repository, beside `MANIFEST.txt`. The four test files stayed on Hugging Face.

### a. Rows per file

2. **All 3,200 rows beyond 560,000 sit in the two pre-flop files.** Pre-flop decisions come before any shared card is dealt; post-flop ones come after. Each pre-flop file holds 63,200 rows, though its name says 60k. Each post-flop file holds 500,000 rows, as its name says. Together they make 563,200, Hugging Face's count.
3. **The pre-flop answers come in round numbers.** They are 30,000 folds, 25,000 calls, 8,000 raises and 200 checks. Counts this round suggest the authors also picked pre-flop rows to fill set numbers per answer. The plan's section 2, item 7, says the pre-flop rows keep the solver's own mix. That is now doubtful, though the files cannot prove it either way.
4. **The post-flop answers split into exact quarters.** Fold, call and check hold 125,000 rows each. Bets and raises together hold another 125,000: 49,314 bets and 75,686 raises. This confirms the paper's balancing of the post-flop rows.

### b. Whether each prompt file lines up with its moves file

5. **The two files of each pair hold the same decisions, but in different orders.** Every prompt pairs with exactly one row of moves, and every row of moves finds its prompt. Only 2 of the 63,200 pre-flop rows sit at the same position in both files. Of the 500,000 post-flop rows, only 1 does. So the rows builder must pair rows by their content, not by their position.
6. **Pairing by content works because both files state the same facts.** Each file gives the player's seat and cards, the shared cards, every earlier action, the pot and the gold answer. The check built one key from these facts in each file and compared the keys. A key here means the set of facts that identifies one decision.
7. **The post-flop moves file stores cards the player has not yet seen.** A decision on the turn, the fourth shared card, still lists the river, the fifth. The prompt shows only the cards dealt so far. The pairing must therefore drop the later cards, and the rows builder must never show them to the model.

### c. Two or more amounts in one decision

8. **About a fifth of post-flop decisions list two amounts of one kind.** Of the 500,000 post-flop decisions, 51,772 list two bets and 45,934 list two raises, together 97,706, or 19.54%. A further 12,243 list one bet and one raise. Among pre-flop decisions, 439 list two raises, 0.69%. No decision lists more than four moves, so the letters A to D suffice.
9. **When a list holds two amounts, the solver picks each about equally often.** Here is a real example. On the turn, a player holds the king and seven of diamonds. The list holds "Check", "Bet 5" and "Bet 8", and the gold answer is "Bet 5". In 10,699 such post-flop decisions the gold answer is the smaller amount, and in 10,957 the larger. Together that is 21,656 decisions, 4.33% of the post-flop rows. All 439 pre-flop lists with two raises come from one situation, described in finding 17.
10. **This changes the head's design in the plan's section 3, item 4.** The head gives one probability to each of five kinds of move: fold, check, call, bet and raise. So it cannot choose between "Bet 5" and "Bet 8". A fixed rule, such as always the smaller amount, would be right about half the time.

    Exact match is the share of decisions where the model's move equals the gold answer, amount included. The head would lose about 2.2 percentage points of post-flop exact match this way. That loss would come from the five kinds, not from the training method.
11. **I recommend seven kinds for the head in place of five.** The first three are fold, check and call. The other four are the smaller bet, the larger bet, the smaller raise and the larger raise. A lone bet or raise counts as the smaller. The head then has 2,560 × 7 + 7 = 17,927 weights. The plan's most-common-move rule should use the same seven kinds.

### d. Prompt length

12. **Qwen3.5-4B's tokenizer is not on the laptop, so I did not count word pieces.** A tokenizer is the part of a model that cuts text into word pieces, or tokens. The model reads text as word pieces. The laptop's Hugging Face cache holds files for one other model only, so I downloaded nothing. I counted characters and applied the plan's own assumption of 3.5 to 4 characters per word piece. Every word-piece figure below is therefore an estimate.
13. **No prompt comes near 426 word pieces.** The longest prompt in either file has 1,162 characters. Adding the plan's 25 word pieces for the listed moves and the letter template gives at most 316 to 357. A prompt would pass 426 only if the tokenizer averaged fewer than 2.9 characters per word piece. Table 2 gives the median, the 95th percentile and the maximum.
14. **The average prompt matches the plan's guess of 300 word pieces.** In the plan's mix of 500 pre-flop and 4,940 post-flop rows, a prompt averages 1,032 characters. With the template, that is about 283 to 320 word pieces.

### e. Repeated prompts, empty answers, gold answers missing from the list

15. **No prompt or answer is empty, and every gold answer appears in its list of moves.** I checked the gold answer from each file against its own list of moves. Neither check found a miss, in either pair of files.
16. **In the post-flop files, 12,307 rows repeat a prompt, always with the same gold answer.** They form 6,120 groups of two to four identical prompts, so 6,187 rows are extra copies. The rows in a group differ only in cards not yet dealt, so the model sees one decision. The plan drops any validation row whose prompt also appears in the training draw. I expect that rule to drop fewer than one of the 3,000 post-flop validation rows.
17. **In the pre-flop files, 101 prompts appear twice with two different gold answers.** In every pair, the small blind called and the player is the big blind, the last seat to act. The list holds raises to 5 and to 3, a check and a fold. One row's gold answer is the raise to 3 and the other's the raise to 5. Every other column agrees.

    A model can be right on only one row of each pair. I recommend dropping all 202 rows before the draw. A draw of 800 pre-flop rows would hold about 2.6 of them.

### Other findings that touch the plan

18. **The lists hold the solver's options, not every move the rules allow.** In 6,027 pre-flop decisions, 9.54%, the list holds only "fold". In one, a player holds two jacks and faces an all-in bet from the big blind. The rules always allow a call when a player faces a bet. Any model that chooses among the listed letters scores these decisions right for free. They should make up about 29 of the plan's 300 pre-flop validation decisions, 0.87% of all 3,300.
19. **A "Raise" listed beside "Check" is an all-in bet.** In 20,127 post-flop decisions, 4.03%, the list holds both. The rules allow a check only when no one has bet, and a raise only after a bet. In all 20,127, the raise amount is within one chip of the player's remaining chips. So the solver labels an all-in bet "Raise" there.
20. **"All in" appears in 11,376 pre-flop lists, 18.0%, and is never the gold answer.** The head has no kind for it. I recommend that the head give it no probability. That costs nothing on the training files, which supply the validation rows. It could cost points on the test split if its gold answers include all-in moves, which this check cannot see.
21. **The pre-flop lists do not keep one order.** In 9,638 pre-flop decisions, 15.25%, the same set of moves appears in another decision in another order. Pre-flop lists put the larger of two raises first; post-flop lists put the smaller amount first. The plan's section 5 says every prompt lists the moves in one fixed order. That holds for the post-flop rows only.
22. **The files write moves in three styles.** The pre-flop moves file writes a raise as "3.0bb" and all in as "allin". The post-flop moves file capitalizes, as in "Bet 24". The gold answers in the prompt files are lower case, as in "bet 18". The rows builder must turn all three into one style before it compares moves or prints the letters.

### Does any finding change the plan's cost or memory estimate?

23. **The cost estimate holds.** The plan scales its time per training step by prompt length from 300 word pieces. The measured characters give 283 to 320 on average. The plan's cap of 40 units already covers prompts up to 390 word pieces.
24. **The memory estimate holds, but the switch to 4 prompts at a time may trigger.** Training pads each group of 8 prompts to its longest prompt. The longest of 8 prompts, at its median, comes to about 300 to 340 word pieces with the template.

    rsLoRA at rank 64 is the largest of the three LoRA methods. The plan's memory table puts its peak at 21 GB near 302 word pieces. Above 21 GB, the plan switches all three LoRA methods to 4 prompts at a time. So the data neither confirm nor rule out the switch. No prompt comes near the limit of 426 word pieces. The trial measures each method's peak memory and settles it.

## Table 1: what each count measures

| Number | What it counts |
|---|---|
| 709,636,483 | Bytes in the four downloaded training files together |
| 63,200 | Rows in each pre-flop file, the prompt file and the moves file alike |
| 500,000 | Rows in each post-flop file |
| 3,200 | Pre-flop rows beyond the 60,000 in the file names |
| 2 and 1 | Rows at the same position in both files of a pair, pre-flop and post-flop |
| 97,706 | Post-flop decisions whose list holds two amounts of one kind (51,772 with two bets, 45,934 with two raises) |
| 12,243 | Post-flop decisions whose list holds one bet and one raise |
| 439 | Pre-flop decisions whose list holds two raises |
| 21,656 | Post-flop decisions whose gold answer is one of two listed amounts of its kind (10,699 the smaller, 10,957 the larger) |
| 12,307 | Post-flop rows whose prompt appears more than once in its file |
| 6,187 | Post-flop rows that are extra copies of an earlier prompt |
| 202 | Pre-flop rows in the 101 pairs with one prompt and two gold answers |
| 6,027 | Pre-flop decisions whose list holds only "fold" |
| 20,127 | Post-flop decisions whose list holds both "Check" and "Raise" |
| 11,376 | Pre-flop decisions whose list holds "allin" |
| 9,638 | Pre-flop decisions whose set of moves appears in more than one order |
| 0 | Empty prompts, empty answers, and gold answers missing from their list, in all four files |

## Table 2: prompt length

I measured the characters. The word pieces are an estimate at 4 and 3.5 characters per word piece, plus 25 for the listed moves and the letter template.

| Prompts | Characters: median | 95th percentile | Maximum | Word pieces with template, at the maximum |
|---|---|---|---|---|
| Pre-flop, 63,200 | 870 | 912 | 970 | 268 to 302 |
| Post-flop, 500,000 | 1,055 | 1,110 | 1,162 | 316 to 357 |
| Longest of 8 in the plan's mix, 10,000 simulated groups | 1,101 | 1,128 | 1,155 | 314 to 355 |

At the median, the post-flop prompts come to 289 to 326 word pieces with the template, and the pre-flop prompts to 243 to 274. No prompt in either file passes 426 under either assumption.

## Method

1. **Download.** The checks follow batch 5's plan, `batch5_plan_decision_models_12-14-2026-rev01.md`. I read each file's size and fingerprint for the revision from Hugging Face's public interface. I fetched the four training files with `curl` by the full revision code, with no login. The script `decision_models_tools/pokerbench_fingerprint_check.py` holds the expected values. It computed each file's size, SHA-256 and git fingerprint, compared them and wrote `MANIFEST.txt`.
2. **Safety.** The data folder holds the four data files and the manifest, and no Python files. Every script lives in `decision_models_tools/` and ran with Python's isolated mode (`-I`), which ignores code in the current folder. The scripts take the data folder as an argument.
3. **Checks.** The script `decision_models_tools/pokerbench_data_check.py` ran on the laptop in 76 seconds, with a peak memory of 5.5 GB. It calls no model. Its full output is `pokerbench_data_check_12-14-2026-rev01_results.json`.
4. **Pairing.** From each prompt, the script read the seat, cards, actions, pot and gold answer. For each row of moves, it built the same facts from the columns. For a post-flop row, it kept only the shared cards dealt by the decision's street. The moves file marks the player "IP" or "OOP" in place of a seat. "IP" is the player who acts last after the flop. The script compared the keys by position and as two collections.
5. **Two amounts.** The script turned every listed move into a kind and an amount, then counted lists with two or more amounts.
6. **All-in check.** For each post-flop list with both "Check" and "Raise", the script added the player's chips put in on earlier streets. It took the pre-flop raise and each completed street's largest bet. It then compared the raise with 100 chips less that sum.
7. **Prompt length.** The script counted the characters in each prompt. It drew 10,000 groups of 8 from the plan's mix, with seed 3407, and recorded each group's longest prompt. I converted characters to word pieces with the plan's range of 3.5 to 4.
8. **Sums.** I computed every sum, share and expected count in this report with Python from the script's output. I then rounded each to the digits shown.

Two counts rest on the plan's assumptions, not on this check: the 25 word pieces for the template, and the 21 GB switch point. The switch point comes from the straight line through the plan's memory table. The word pieces need the tokenizer. The trial will record them, as the plan's section 3, item 7, requires.
