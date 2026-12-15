# Plan: a faster workflow for the decision-model experiments

Claude wrote this on 12 December 2026, 23:40 UTC, for Joseph Catanzarite (request 160). It holds private paths, so it stays in the notes folder.

## 1. The answer in brief

Most of your waiting has three causes. I work in the foreground while you watch. Every commit and every run needs a round trip to you. And you run each Colab notebook by hand. The plan removes each cause:

1. I hand long tasks to helpers that run in the background, so the chat stays open while they work.
2. You approve a batch of steps once, and a standing approval covers routine commits to the private repository.
3. Notebooks go straight into your Google Drive, and a watcher wakes me when a run finishes.
4. Scripts take over my bookkeeping: request numbers, times, the one list and the checks before a commit.
5. The project gets its own folder for sessions, so each session loads only this project's notes.

The quality rules stay. Every commit still passes the tests, `/code-review high`, gitleaks and the names search. I still ask before any email, any change to a public or team repository, any download and any spending beyond a stated cost.

## 2. Where your time goes now

The one list of 12 December shows these waits:

| What happened | Requests | Time (UTC) | What you had to do |
|---|---|---|---|
| A Colab check that ran for 32 seconds | 143 to 144 | 21:36 to 21:52 | Upload 3 files and the notebook, pick the runtime, type the rate, run it, tell me |
| Moving 7 files between Drive folders | 150 to 154 | 22:45 to 23:14 | Answer 5 requests, then install Google Drive for desktop |
| Approvals to commit | 140, 142, 147, 148, 156 | spread over the evening | Answer 5 of the 21 requests from 137 to 157 |
| Closing the day | 155 to 157 | 23:17 to 23:24 | Answer 3 requests |

Today, request 158 also took 9 separate edits: the one list, the handoff in five places and two memory copies.

A further cause lies in how I work. While I work in the foreground, a message you type waits until my next tool call. A long turn therefore blocks the chat.

## 3. What the current setup offers

Claude checked each row on 12 December between 23:37 and 23:40 UTC, in this session's tools and settings.

| Feature | What it does | Use for us |
|---|---|---|
| Helpers (Claude Code calls them subagents) | A second Claude runs a task from my written brief, in the background, and reports when done | Build code, run checks and read sources while we talk |
| Background commands with a watcher | A long command runs on its own, and I wake when it ends or a file appears | Wait for a Colab result without either of us watching |
| Workflows | A script runs several helpers in parallel and checks their results | Large parallel jobs. Each one needs your words "use a workflow"; the guideline is under 10 helpers |
| Side sessions | A second chat beside this one, in split view; the two can message each other | Separate streams, such as the writing-skill items (open item 6) |
| Worktrees | A separate working copy of the repository for each helper | Parallel helpers never overwrite each other's edits |
| Effort and model per session | This session runs Claude Opus 5.5 at extra-high effort | Fast mode is off; the app reports that this setup lacks the opt-in it needs |
| Remote Control and phone notices | Remote Control is on; I can push a one-line notice to your phone | You can leave while a long job runs |
| Files and private pages | I can send a report to your phone or publish it as a private page | Review away from the laptop |
| Chrome control | Claude can reach one Chrome browser on Windows | I could open a Colab notebook and press Run all |
| Google Drive on G: | WSL reaches My Drive at `/mnt/g`; the mount ends at each restart | I write notebooks and read results directly |
| Hooks | Settings that run a script at fixed moments, such as before a commit | Enforce the checks without my remembering them |
| Hugging Face plugin, not installed | Its `hf` command starts GPU jobs on Hugging Face's servers and fetches their logs | GPU runs with no browser. Prices not checked |
| Usage headroom | Your Max plan stood at 11% of the 5-hour limit and 10% of the weekly limit at 23:37 UTC | Room for parallel helpers |

## 4. The changes

### Change 1: background work and an open chat

For any task longer than a few minutes, I write a brief, start a helper in the background and end my turn. You can talk with me meanwhile. When the helper finishes, I check its work and report.

Example: the first run needs three pieces of code. They are a converter from plays to the guide's rows, a scorer for points given up, and the Colab notebook. Three helpers can build them at once, each in its own worktree. Meanwhile you and I settle the run's settings.

Limits:
- A helper knows only my brief, and it reports a summary. So I verify each claim before I show it to you, as your rule requires.
- Two helpers that edit one file collide. Each gets its own files or its own worktree.
- I may run a helper on Sonnet 5.5 for lookups. A lower effort level needs your explicit word.

### Change 2: fewer round trips

1. **Standing approval for the private repository:** After every check passes, I commit and push to `jcatanza/decision-model-experiments` without asking. I report each commit afterwards. With it, you skip requests like 140, 142, 147 and 148.
2. **Batch approval:** You approve a numbered batch of steps with a cost cap. I run them all, and I stop only for a decision or a failed check.
3. **Review after the fact:** I push each batch to a branch and open a pull request in the private repository. You review it when convenient. I start the next batch meanwhile, and I fix anything you reject on the branch.

### Change 3: Colab runs without your clicks

1. I write each notebook straight into `My Drive/Colab Notebooks` through `/mnt/g`. Nothing needs uploading.
2. The notebook saves its results and a small "finished" file in the project's Drive folder.
3. A background watcher on the laptop waits for that file and wakes me. I read the results and push a notice to your phone.
4. Someone still presses Run all. You can, on a notebook already in place, in about a minute. Or I can, through the connected Chrome, after you approve the run and its cost.

Start with you pressing Run all. Then try Chrome control once, on a cheap processor-only run. Chrome control spends tokens (the units of text I read) on every page, so I would read page text, not screenshots.

Hugging Face Jobs would let me start GPU runs from the laptop with no browser at all. It needs a Hugging Face account with billing, a price check and a change to your rule that runs happen on Colab only. Decide it after the first run.

The watcher needs the G: mount. The `/etc/fstab` line of open item 5 would keep the mount after a restart.

### Change 4: scripts for my bookkeeping

1. **A log command:** One command reads the clock, writes the request's line in the one list and raises the next request number everywhere. It ends the clock errors of lesson 1; today I wrote "23:40" at 23:29.
2. **One memory:** A link joins the two memory copies, so one edit updates both.
3. **A check command:** One command runs both test suites, gitleaks, the names search and the home-path search together. It prints one summary. A helper runs `/code-review high` at the same time.
4. **A state file:** A one-page file says where the project stands. I update it after each request. I write the full handoff once, at the end of the day.

With these scripts, a request like 158 needs 2 edits instead of 9: one log command and one state-file update.

### Change 5: a home folder for the project's sessions

Start this project's sessions in `~/projects/decision-model-experiments`, not in the notes folder.
- The session then loads this project's memory index (19 lines) instead of the earlier study's (84 lines). Here, memory files take about 14,000 tokens of every turn. The move saves about 2,800 of them, by a rough count of 4 characters per token, because the global rules file stays.
- A `CLAUDE.md` file in the repository holds the project's rules: the words to use and the checks before a commit. It must hold no confidential names.
- A short request list of its own replaces the decision-models block of the 1,783-line pending list. It stays in the notes folder, so the backup job still saves it.

### Change 6: my own habits

1. I run independent reads and checks in one step, never one after another.
2. I end a turn as soon as I hand work to a helper, and I report finished work first.
3. Extra-high effort stays in the main session, as agreed. Your first rule ranks quality above everything else. Changes 1 to 4 save more time than a lower effort would.

## 5. Risks and their limits

| Risk | Limit |
|---|---|
| A helper's summary is wrong | I verify every claim against the files before showing it |
| Parallel edits collide | Each helper gets its own files or worktree |
| A standing approval pushes a bad commit | Every check passes first; the repository is private; I report each commit, and a revert takes one command |
| Chrome control starts a costly runtime | You approve each run and its cost; the first trial uses a processor-only runtime |
| Parallel work uses more of your plan | I report the plan's usage at the end of each day |

## 6. Order of work

1. **Phase 1, now:** Phase 1 makes changes 4 and 5: the scripts, one memory, the home folder, `CLAUDE.md` and the short request list. Nothing leaves the laptop. My rough estimate is 30 to 60 minutes of my work.
2. **Phase 2, with the first run:** Phase 2 brings changes 1, 2 and 3. Three helpers build the converter, the scorer and the notebook. The notebook goes into Drive, and the watcher waits for its result.
3. **Phase 3, after one good run:** We try Chrome control on a processor-only run and decide on Hugging Face Jobs.

## 7. Decisions for you, one at a time

1. Shall I start phase 1 now?
2. Do you give a standing approval to commit and push to the private repository once every check passes?
3. Do you want batch approval with a cost cap?
4. Should I open pull requests for review after the fact, or commit straight to main?
5. Who should press Run all: you, or I through Chrome after your approval?
6. Should I add the `/etc/fstab` line for the G: mount (open item 5)?
