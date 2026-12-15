# Facts for choosing a third testbed

Claude wrote this on 14 December 2026 for Joseph Catanzarite (request 201).

Each fact gives its source, the date the helper read it and its status. CHECKED means the helper read the fact at the source on that date. UNCHECKED means the helper saw it only in a web search's short digest, or could not read it at all; the reason follows. A testbed is a set of decisions on which we train and score decision models. Section 10 lists the facts carried over from the 13 December comparison; the helper did not read those again.

## 1. Choosing which language model answers a query ("routing")

A router reads a query and sends it to one of several language models. A cheap model handles easy queries, and a costly one takes the hard ones.

1. RouterBench: Hu et al., "RouterBench: A Benchmark for Multi-LLM Routing System", arXiv 2403.12031 (v1 18 Mar 2024; v2 28 Mar 2024). The arXiv page lists no venue. The abstract cites "over 405k inference outcomes". Source: https://arxiv.org/abs/2403.12031. CHECKED, read 14 Dec 2026.
2. The RouterBench paper covers "11 models, 8 datasets, and 64 tasks". It names 14 models in all; 3 of them ran only on its retrieval dataset. It prices each answer from the providers' public prices, and from Together AI's prices for open models. It reports that "none of the routing algorithms significantly outperform the baseline Zero router". Source: https://arxiv.org/html/2403.12031v2. CHECKED, read 14 Dec 2026. UNCHECKED: the exact rule of the Zero router. The helper understands it as a router that mixes models by cost without reading the query, but did not read the definition.
3. The RouterBench data page says the set holds "over 30000 prompts" with "the responses from 11 different LLMs". Each record holds the prompt, the answer, its estimated cost and a performance score. The sources include MBPP, GSM8K, Winogrande, HellaSwag, MMLU and MT-Bench. The page states no licence and no access condition. Source: https://huggingface.co/datasets/withmartian/routerbench. CHECKED, read 14 Dec 2026. UNCHECKED: whether all 11 models answered every prompt, and the data licence.
4. RouteLLM: Ong et al., "RouteLLM: Learning to Route LLMs with Preference Data", arXiv 2406.18665 (v1 26 Jun 2024; v4 23 Feb 2025). The arXiv page lists no venue. Its routers choose between "a stronger and a weaker LLM". They train on human preference data with augmentation. They cut cost "by over 2 times in certain cases" and keep working when the two models change. Source: https://arxiv.org/abs/2406.18665. CHECKED, read 14 Dec 2026. UNCHECKED: the size and licence of the released training data.
5. CARROT: Somerstep et al., "CARROT: A Cost Aware Rate Optimal Router", arXiv 2502.03261 (v1 5 Feb 2025; v2 19 May 2025). The arXiv page lists no venue. The paper introduces the SPROUT dataset for routing "with the latest state-of-the-art LLMs". Source: https://arxiv.org/abs/2502.03261. CHECKED, read 14 Dec 2026.
6. SPROUT holds 44,241 queries in three splits: 30,968 for training, 6,636 for validation and 6,637 for testing (row counts from Hugging Face's dataset viewer, https://datasets-server.huggingface.co/size?dataset=CARROT-LLM-Routing/SPROUT, read 14 Dec 2026 by Claude; the helper's first draft gave rounded counts). Every row holds one query, its reference answer and a record for each of 13 models. Each model's record holds its answer, a score, and its input and output token counts. The 13 models run from Llama 3.2 with 1 billion weights to GPT-4o, Claude 3.5 Sonnet and Llama 3 with 405 billion weights. The queries come from 20 source datasets, among them MATH, MMLU-Pro, a medical retrieval set (covidqa) and OpenHermes. The page shows no licence, no gate and an empty description. Source: https://huggingface.co/datasets/CARROT-LLM-Routing/SPROUT. CHECKED, read 14 Dec 2026. UNCHECKED: the licence, and how the score is computed (exact match or a judge model).
7. RouterEval: Huang et al., arXiv 2503.10657 (v1 8 Mar 2025; v2 20 May 2025). It holds "over 200,000,000 performance records for 12 popular LLM evaluations" from "over 8,500 various LLMs". It finds that most routing methods "still have significant room for improvement". Source: https://arxiv.org/abs/2503.10657. CHECKED, read 14 Dec 2026. UNCHECKED: whether it records cost, and its licence.
8. Yang Li, "Rethinking Predictive Modeling for LLM Routing: When Simple kNN Beats Complex Learned Routers", arXiv 2505.12601 (v1 19 May 2025; v2 14 May 2026). A k-nearest-neighbours router sends a query to the model that did best on the k most similar past queries. The abstract says it "not only matches but often outperforms state-of-the-art learned routers". Source: https://arxiv.org/abs/2505.12601. CHECKED, read 14 Dec 2026.
9. MATH: Hendrycks et al., "Measuring Mathematical Problem Solving With the MATH Dataset", arXiv 2103.03874, NeurIPS 2021. It holds 12,500 competition mathematics problems. Source: https://arxiv.org/abs/2103.03874. CHECKED, read 14 Dec 2026. UNCHECKED: the split of 7,500 training and 5,000 test problems, and the licence.
10. GSM8K holds 7,473 training and 1,319 test grade-school word problems under the MIT licence. Paper: Cobbe et al. 2021, arXiv 2110.14168. Source: https://huggingface.co/datasets/openai/gsm8k. CHECKED, read 14 Dec 2026.

## 2. Astronomy

11. The Zwicky Transient Facility (ZTF) Bright Transient Survey (BTS) aims to take a spectrum of every new transient brighter than magnitude 18.5. A transient is a source that appears or brightens suddenly, such as a supernova. The survey goes to magnitude 19.0 when it can. On 14 December 2026 the page counted 11,911 spectroscopically confirmed transients brighter than magnitude 19: 11,767 supernovae and 144 others. Its statistical sample, defined by cuts, holds 7,202 typed events, of which 7,137 are supernovae. The survey announces spectra and classes nightly through the Transient Name Server. Later phases go deeper: CATS150 to about magnitude 20 in 2025, and Z-LIONS to about 19.5 in 2026. Source: https://sites.astro.caltech.edu/ztf/bts/bts.php (updated daily; newest entry 14 Dec 2026). CHECKED, read 14 Dec 2026. UNCHECKED: whether the whole sample downloads as one file; the page links a public Sample Explorer.
12. Perley et al., "The Zwicky Transient Facility Bright Transient Survey. II", arXiv 2009.01242, *Astrophysical Journal*, DOI 10.3847/1538-4357/abbd98. The sample is spectroscopically 97% complete brighter than magnitude 18, 93% brighter than 18.5 and 75% brighter than 19. Source: https://arxiv.org/abs/2009.01242. CHECKED, read 14 Dec 2026.
13. BTSbot: Rehemtulla et al., arXiv 2401.15167 (26 Jan 2024). It is a convolutional neural network that reads each detection's images and 25 extracted numbers. It found every bright transient in its test split. It sends spectroscopic follow-up requests on its own, a triage decision. In October 2023 it chose 296 sources, and 93% of them were real transients outside our galaxy. Source: https://arxiv.org/abs/2401.15167. CHECKED, read 14 Dec 2026. UNCHECKED: journal publication; arXiv says "to be submitted to ApJ".
14. ALeRCE, a Chilean alert broker, classifies ZTF light curves with a balanced random forest, a tree method, into 15 classes. At its top level (periodic, stochastic or transient) the macro-averaged precision is 0.96 and the recall 0.99. Across the 15 classes they are 0.57 and 0.76. Source: Sánchez-Sáez et al., arXiv 2008.03311, *Astronomical Journal*, DOI 10.3847/1538-3881/abd5c1, https://arxiv.org/abs/2008.03311. CHECKED, read 14 Dec 2026.
15. The NASA Exoplanet Archive's TESS Objects of Interest (TOI) table holds 8,183 rows. The helper counted them by follow-up disposition through the archive's query service. The table holds 4,828 planet candidates, 1,322 false positives and 822 confirmed planets. It also holds 609 known planets, 494 ambiguous candidates, 98 false alarms and 10 blank rows. So 2,851 are settled (822 + 609 + 1,322 + 98). This settles the 13 December question: 8,183 counts every TOI. Source: https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=select+tfopwg_disp,count(*)+as+n+from+toi+group+by+tfopwg_disp&format=csv. CHECKED, read 14 Dec 2026.
16. The archive's column guide for the TOI table lists the disposition codes and describes no free-text comment column. Source: https://exoplanetarchive.ipac.caltech.edu/docs/API_TOI_columns.html. CHECKED, read 14 Dec 2026. UNCHECKED: whether ExoFOP, the follow-up programme's own site, keeps a free-text comments column.
17. The Hubble Space Telescope (HST) Proposal Abstracts Catalog lists accepted proposals only. Each entry gives the proposal type, science category, identifier, title, principal investigator and abstract. The file is 17.3 MB, and the current build is dated 3 Aug 2026. Source: https://archive.stsci.edu/hst/proposal_abstracts.html. CHECKED, read 14 Dec 2026. UNCHECKED: the cycles covered and the number of proposals.
18. Shaw et al., "The Impact of the MAST Data Archive", arXiv 2512.18101 (19 Dec 2025), "to be published in PASP". The authors found more than 37,000 refereed articles that use data held in MAST, the Mikulski Archive for Space Telescopes. Programmes with small and very large time allocations are "particularly productive" per unit of observing time. Source: https://arxiv.org/abs/2512.18101. CHECKED, read 14 Dec 2026. UNCHECKED: whether the per-programme counts are public.
19. No public dataset links telescope proposals, or the choice of facility, to outcomes. A search summary says the training data of PACMan, the Space Telescope Science Institute's proposal sorter, are proprietary. UNCHECKED: search summary only.

## 3. Medicine

20. MIMIC-IV version 3.1 (11 Oct 2024) holds 364,627 patients, 546,028 hospital stays and 94,458 intensive-care stays, admitted from 2008 to 2022. The counts come from version 3.0. Access needs PhysioNet credentials, a research-ethics course and a signed data use agreement. The licence is the PhysioNet Credentialed Health Data License 1.5.0. Source: https://physionet.org/content/mimiciv/. CHECKED, read 14 Dec 2026.
21. MIMIC-IV-Note version 2.2 (6 Jan 2023) holds 331,794 discharge summaries from 145,915 patients. It also holds 2,321,355 radiology reports from 237,427 patients. Access and licence match MIMIC-IV. Source: https://physionet.org/content/mimic-iv-note/. CHECKED, read 14 Dec 2026.
22. MIMIC-IV-ED version 2.2 (5 Jan 2023) holds about 425,000 emergency-department stays at Beth Israel Deaconess Medical Center, 2011 to 2019. Its triage table holds a free-text chief complaint and an acuity score from 1 (most severe) to 5. The disposition field takes eight values: admitted, eloped, expired, home, left against medical advice, left without being seen, transfer and other. Source: https://physionet.org/content/mimic-iv-ed/. CHECKED, read 14 Dec 2026. UNCHECKED: whether the acuity score is the Emergency Severity Index, and whether 2.2 is the newest version.
23. PhysioNet's post of 24 Sep 2025 says the credentialed data use agreement "explicitly prohibits sharing access to the data with third parties". This covers sending data through online language-model services. Data "must not be stored or retained by third-party LLM services". A user must confirm zero retention, no training on the data and no human review; if in doubt, "do not use the service". It marks local models "Strongly Recommended". Source: https://physionet.org/news/post/llm-responsible-use/. CHECKED, read 14 Dec 2026.

## 4. Psychiatric drugs

24. STAR*D (Sequenced Treatment Alternatives to Relieve Depression) enrolled 4,041 outpatients aged 18 to 75 at 41 sites. All took citalopram at level 1; 2,876 were evaluable. At levels 2 to 4, each patient chose the strategies they found acceptable, and randomization chose among those. Level 2 offered a switch to sertraline, bupropion or venlafaxine, or an add-on of bupropion or buspirone; cognitive therapy was also an option. The level 2 results cover 1,439 patients. About one third remitted at level 1, and 7 to 10% at level 4. Source: https://www.nimh.nih.gov/funding/clinical-research/practical/stard/allmedicationlevels (page dated November 2006). CHECKED, read 14 Dec 2026.
25. STAR*D data are held with controlled access in the NIMH Data Archive. UNCHECKED: seen only in a search summary and a Yale page's mention; the application steps were not read.
26. Chekroud et al., "Cross-trial prediction of treatment outcome in depression: a machine learning approach", *Lancet Psychiatry* 3 (3): 243–250, 2016. The model used 25 of 164 patient-reported variables. It predicted remission on citalopram with 64.6% accuracy in STAR*D cross-validation. In the separate CO-MED trial it scored 59.6% on escitalopram (151 patients) and 59.7% on escitalopram with bupropion (134). It scored 51.4% on venlafaxine with mirtazapine (140 patients), no better than chance (p = 0.53). Source: Europe PMC record for DOI 10.1016/S2215-0366(15)00471-X. CHECKED, read 14 Dec 2026. UNCHECKED: the algorithm; the abstract calls it only "machine learning", and it is often cited as gradient boosting.
27. CO-MED enrolled 665 outpatients and randomized them equally to three drug arms. Remission at 12 weeks was 38.8%, 38.9% and 37.7%. UNCHECKED: search summary of Rush et al. 2011, *American Journal of Psychiatry*.
28. EMBARC: no source was read. UNCHECKED.

## 5. Psychotherapy

29. Huibers et al. 2015, *PLOS ONE*, compared cognitive therapy with interpersonal psychotherapy for depression in a randomized trial. They used 134 patients and the Personalized Advantage Index, which predicts the better therapy for each patient. The data sit openly on Dryad (DOI 10.5061/dryad.m112v). UNCHECKED: search summary only.
30. No open dataset with thousands of patients and outcomes under several therapies was found. UNCHECKED: one search only.

## 6. Semi-synthetic causal benchmarks

A semi-synthetic benchmark uses real inputs but simulates the outcomes, so both outcomes are known for every case.

31. Veitch, Sridhar and Blei, "Adapting Text Embeddings for Causal Inference", arXiv 1905.12741 (v1 29 May 2019; v2 25 Jul 2020). The authors test their method on semi-synthetic datasets with text. Source: https://arxiv.org/abs/1905.12741. CHECKED, read 14 Dec 2026. UNCHECKED: the datasets (often cited as PeerRead and Reddit), how outcomes are simulated, and the venue (often cited as UAI 2020).
32. Dorie et al., arXiv 1707.02641 (v5 20 Jul 2018), report the 2016 Atlantic Causal Inference Conference (ACIC) challenge with 30 competitors. They found that "methods that flexibly model the response surface perform better overall". Source: https://arxiv.org/abs/1707.02641. CHECKED, read 14 Dec 2026. UNCHECKED: the counts of units, covariates and settings, and the rank of tree methods such as BART.
33. IHDP, the semi-synthetic set from the Infant Health and Development Program, has 747 units and 25 covariates. UNCHECKED: not read.

## 7. Algorithm selection and training decisions

34. ASlib: Bischl et al., "ASlib: A Benchmark Library for Algorithm Selection", arXiv 1506.02465, accepted by *Artificial Intelligence*. It is a standard format and repository of algorithm-selection scenarios. Source: https://arxiv.org/abs/1506.02465. CHECKED, read 14 Dec 2026. UNCHECKED: the number of scenarios, whether every algorithm's result is stored for every instance, and which selectors win.
35. NAS-Bench-201: Dong and Yang, arXiv 2001.00326, ICLR 2020. It trains all 15,625 network designs in its search space on three image datasets and stores each one's training log and accuracy. Source: https://arxiv.org/abs/2001.00326. CHECKED, read 14 Dec 2026.
36. DataDecide: Magnusson et al., arXiv 2504.11393, ICML 2025. It pretrains models on 25 data mixtures, up to 100 billion tokens and 1 billion weights, with 3 seeds. Ranking the mixtures with 150-million-weight models picks the better one in about 80% of pairs at the 1-billion size. None of 8 scaling-law methods beats that simple ranking. Source: https://arxiv.org/abs/2504.11393. CHECKED, read 14 Dec 2026.
37. NAS-Bench-101 holds 423,624 designs; LCBench holds 2,000 settings on 35 datasets. UNCHECKED: not read.

## 8. Logged randomized decisions

38. Open Bandit Dataset: Saito et al., arXiv 2008.07146, NeurIPS 2021 Datasets and Benchmarks Track. It logs fashion recommendations on the ZOZOTOWN shopping site under several policies. Source: https://arxiv.org/abs/2008.07146. CHECKED, read 14 Dec 2026.
39. The dataset's README describes a 7-day experiment on three campaigns: all items, men's and women's. One policy chose items uniformly at random; the other used Bernoulli Thompson sampling. The full set holds about 26 million rows. Each row records 1 of 3 screen positions and whether the user clicked. User and item features are hashed. The code is Apache 2.0. Sources: https://github.com/st-tech/zr-obp; https://github.com/st-tech/zr-obp/blob/master/obd/README.md. CHECKED, read 14 Dec 2026. UNCHECKED: the dataset licence, and the item count (the README gives both 80 and 81).

## 9. Contract bridge

40. A community dataset on Hugging Face (wopdevries/bridge-dds-dataset) pairs deals with double-dummy solver results. A double-dummy solver finds the best play with all four hands visible. A 2024 bidding paper (arXiv 2406.10306) trains on OpenSpiel bridge data scored by the solver. UNCHECKED: search summary only.

## 10. Facts carried from 13 December (not read again)

41. PokerBench: Zhuang et al., AAAI 2025, arXiv 2501.08328. It holds 560,000 training and 11,000 test decisions; 10,000 of the test decisions come after the flop. Poker solvers labelled the best action. GPT-4 matched the solver 53.55% of the time; a fine-tuned Llama-3 with 8 billion weights matched it 78.26% of the time. The licence is Apache 2.0. Sources: https://arxiv.org/html/2501.08328v2; https://huggingface.co/datasets/RZ412/PokerBench. CHECKED 13 Dec 2026. UNCHECKED: whether the data store each action's value, or only the best action.
42. Gao, Jiang and Yan, arXiv 2512.23847: look-ahead bias is "materially positive" before a model's training cutoff and falls "essentially to zero" after it. CHECKED 13 Dec 2026.
43. Gu, Kelly and Xiu 2020: the best model explains about 0.40% of monthly single-stock return variation. UNCHECKED since 13 Dec 2026.
44. The Iowa Environmental Mesonet archives forecasters' written discussions under "educational purposes only" terms. CHECKED 13 Dec 2026.
45. M5 (Walmart sales): 30,490 product-by-store series; OR-Gym's last commit was 13 Feb 2023. M5 states and variables CHECKED 13 Dec 2026; series counts UNCHECKED.
46. Halawi et al. 2024: on 914 questions a news-reading system scored a Brier score of 0.179 against the crowd's 0.149. CHECKED 13 Dec 2026.
47. Texas reports oil production by lease, not by well; Enverus's research-use terms are not public. Texas CHECKED, Enverus UNCHECKED, 13 Dec 2026.
48. ExoMiner finds 93.6% of test planets at 99% precision; Kepler's final catalogue lists 4,034 planet candidates. CHECKED 13 Dec 2026.
49. No exomoon is confirmed; the two Kepler candidates were challenged in December 2023 and defended in January 2024. CHECKED 13 Dec 2026, except the 2025–2026 candidates.

## Everything UNCHECKED (28 items)

1. RouterBench's Zero router rule (fact 2).
2. RouterBench's full coverage and licence (fact 3).
3. RouteLLM's data size and licence (fact 4).
4. SPROUT's licence and scoring method (fact 6).
5. RouterEval's cost records and licence (fact 7).
6. MATH's split and licence (fact 9).
7. Whether the BTS sample downloads as one file (fact 11).
8. BTSbot's journal publication (fact 13).
9. ExoFOP's comments column (fact 16).
10. HST catalogue cycles and count (fact 17).
11. MAST per-programme counts (fact 18).
12. No proposal-to-outcome dataset; PACMan data (fact 19).
13. MIMIC-IV-ED acuity scale and newest version (fact 22).
14. STAR*D access route (fact 25).
15. Chekroud's algorithm (fact 26).
16. CO-MED counts and remission rates (fact 27).
17. EMBARC, not read (fact 28).
18. Huibers et al. dataset (fact 29).
19. No large psychotherapy dataset (fact 30).
20. Veitch et al.'s datasets, simulation and venue (fact 31).
21. ACIC 2016 counts and tree-method rank (fact 32).
22. IHDP counts (fact 33).
23. ASlib details (fact 34).
24. NAS-Bench-101 and LCBench counts (fact 37).
25. Open Bandit licence and item count (fact 39).
26. Bridge datasets (fact 40).
27. Whether PokerBench stores each action's value (fact 41).
28. Evidence that tree models or fixed rules already do well at emergency triage from MIMIC-IV-ED: [CITATION NEEDED] for a study comparing them with text models.
