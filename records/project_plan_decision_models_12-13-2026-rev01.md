# Project plan: Jev-like decision models built from open weights

Claude wrote this on 13 December 2026 for Joseph Catanzarite (request 172). It holds private paths, so it stays in the notes folder. It replaces the five-stage overview Claude gave in chat for request 170.

## 1. The aim

The project builds its own decision models on fourth downs, the testbed of the THEA study. Each model starts from open weights, which anyone may download and run. Training changes only a small share of its weights, using PEFT methods (parameter-efficient fine-tuning, such as LoRA).

The models are Jev-like. Each reads a game state and a list of actions, then returns a probability for every action in one pass, with no written reply. Here is an example with made-up numbers. At 4th and 9 on the opponent's 28, trailing by 7, the model returns field goal 0.62 and trying for a first down 0.38.

The question is whether such a model, which an organization can run and control on its own hardware, matches large hosted models. It must match them on the score and cost far less to run. That is the sovereign AI framing, which is Joseph's.

The bars come from the earlier study, on the 449 test plays of 2026:

| Way of deciding | Points given up per play | Cost to run |
|---|---|---|
| Claude Opus 5.5, Condition B | 0.16 | 8.08 USD per 1,000 calls |
| Gemma 4 26B A4B, Condition B | 0.25 | 0.33 USD per 1,000 calls |
| Program that follows the heuristic rules | 0.26 | none |

The earlier study's gradient-boosted trees gave up about 0.08 on 200 of those plays. That is close to the best these inputs allow.

## 2. What every experiment shares

1. **The training plays** are the 3,355 fourth downs of 2025 that are not nearly decided, from 285 games.
2. **The split goes by game.** 80% of the games train each model. The other 20% score it and fit its calibration.
3. **nfl4th's best action is the gold answer.** Coaches' actions, the heuristic rules program and always trying for a first down are comparison rows.
4. **The score** is the points given up per play, overall and by kind of play: close, between and clear.
5. **The scorer tries every order.** It shows each held-out play's actions in every order. The report says how often the choice stays the same.
6. **Every run records its metrics:** time, memory, card energy and cost. CodeCarbon 3.3.3 runs offline, with one tracker around training and one around scoring, so the energy per decision stands apart from the training energy. A reading of the card's power every second gives a second figure for each. Carbon uses the paper's factor, the United States average of 384 g of CO2-equivalent per kWh. Batch 1 is the first run to record all of this (request 176).
7. **The 2026 plays stay untouched** until the single final test of stage 4.

Batch 1 builds these pieces: the rows, the split and the scorer. Every later batch reuses them, so results stay comparable.

## 3. The stages

| Stage | What it does | Status |
|---|---|---|
| 1. Check the reference | Tests whether nfl4th's probabilities came true in 2025 | Done: no clear bias |
| 2. Two first builds on Qwen3.5-4B | 2a: Unsloth's decision model, used as supplied. 2b: our own build of the same idea, with the Hugging Face libraries | 2a is batch 1, approved and under way; Claude proposes 2b |
| 3. The design experiments | Vary one design choice at a time (section 4), each scored on held-out 2025 games | Proposed |
| 4. One final test | Fix the few best designs in writing, then score them once on the 449 plays of 2026 with the paper's statistical tests | Proposed |
| 5. Run them as an organization would | Merge each adapter into its model, store it in 4-bit numbers, then measure time, memory, energy and cost per 1,000 decisions | Proposed |
| 6. A second decision | Repeat the best design on another decision with its own trusted reference | Later, outside this plan |

Stage 2b matters because Unsloth's guide leaves out the head's size, the loss and the calibration method. Batch 1's helper reads Unsloth's source for these. Our own build then controls every one of them, and the first test of it is whether it matches Unsloth's score.

## 4. The design choices stage 3 varies

Stage 3 holds every choice fixed except one, so each result has one cause.

1. **Stage 3 varies the base model.** It tries Qwen3.5 at 0.8, 4 and 9 billion weights, the earlier study's family. It adds one other open family of similar size. Each model must fit in 32 GB once stored in 4-bit numbers. That was the earlier project's limit for a model an organization runs itself.
2. **It varies the PEFT method.** LoRA is the starting point. Training the head alone, on a frozen model, sets the lower bound. Candidates from Claude's own knowledge include QLoRA, DoRA, rsLoRA, LoRA+, PiSSA, VeRA and ReFT. Claude's knowledge stops in mid-2026, so a survey of current sources comes first and picks the shortlist.
3. **It varies how the model scores the actions.** There are three designs:
   - read the probability of each action's letter, as the earlier study's decision models did;
   - use one head that reads the state and all actions together;
   - score each action on its own and compare the scores, which makes the order irrelevant by design.
4. **It varies what the training aims at.** The training can aim at nfl4th's best action alone. It can also use soft labels from the win-probability gaps. A third option is a loss that directly lowers the expected points given up. Example: an action that gives up 3.0 points, given 0.4 by the model, adds 1.2 points to the loss.
5. **It varies the inputs.** Condition B's inputs come first. Condition A's inputs, the game state only, then show how much the model copies nfl4th's success probabilities.
6. **It varies how the inputs are written.** Batch 1 writes the game state in the paper's prose, as the earlier study's prompts did. The other form is JSON fields that give field position by one reference only. Example: "Field position: own 24-yard line" becomes `"yards_to_end_zone": 76`. The prose form makes the model work out which half of the field the ball is on; the JSON form does not.
7. **It compares the decision head with a text model.** The text model is the same base model, trained to reply in JSON with a decision and a rationale. Example reply: `{"decision": "punt", "rationale": "Fourth and 22 at our own 24, with a 7% chance of a first down."}`. Both are scored on the same held-out plays. The scoring tracker measures the energy per decision of each, so the difference is the energy a rationale costs. Each also reports its points given up and its time per decision.

Each choice gets one batch with its own cost cap. Each design trains with three seeds, so the report can tell a real difference from chance.

## 5. Platforms and budget

1. **Colab comes first,** because Joseph's Google AI Plus plan gives a generous monthly compute allowance.
2. **Hugging Face** supplies the open weights, each pinned to one revision with its SHA-256 fingerprint. It may also run models that Colab cannot hold.
3. **OpenRouter** may serve hosted models as comparison rows on the held-out 2025 games, within its 5 USD.
4. **EcoLogits estimates the energy of every hosted call,** on OpenRouter or Hugging Face, in every later batch, as in the paper (request 176). CodeCarbon cannot measure a machine we do not run.
5. **The budget** stays at 200 compute units and 5 USD of OpenRouter calls unless Joseph changes it. Batch 1 estimates 2.0 to 7.4 units per full run. At that cost, 200 units pay for about 27 to 100 training runs. Batch 1 will replace that estimate with a measured cost.

## 6. Risks

1. **The trees already reach about 0.08.** A trained language model must earn its place in other ways. It can read a situation written in plain words. It can give confidence that matches the play. It can move to a new decision with little new code.
2. **nfl4th both trains and scores every model.** Each model learns nfl4th's answers, and nfl4th also scores it. Stage 6 would break this circle. Until then, every report states it.
3. **Each look at the test plays would bias the final test.** Stage 4 therefore fixes its designs in writing before its one look at the 2026 plays.

## 7. The next steps

1. Batch 1 runs now. Its trial run measures the real cost per training step.
2. After the trial run, Claude proposes batch 2 with a cost cap. It holds the survey of PEFT methods and our own build, stage 2b.
