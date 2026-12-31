---
document: experiment ledger — everything tested, and what it taught
status: LIVING DOCUMENT — append, never rewrite history
last_updated: 2026-10-20 (rebuild: scaffold, scoring verified, minutes model)
---

# Experiment ledger

A running record of every hypothesis this project has tested, what happened, and
— more valuable than any individual result — **the methodological mistakes that
produced wrong answers along the way**.

Most entries are failures. That is the point. The failures are what stop the
same idea being re-tested every few weeks, and the methodology section is what
stops the next experiment being wrong in the same way as the last one.

## How to update this

1. **Append, never delete.** A result that gets overturned stays, with its
   reversal recorded underneath. The reversal history is the most useful part.
2. **Record the verdict, the evidence, and the gate** — what would have counted
   as success, declared *before* the run.
3. **Record who/what refuted it.** Several entries here were overturned by
   adversarial review, not by the original author.
4. **If a number changes, say what the old number was and why it was wrong.**

---

# Part 0 — The standing rules

These were learned the hard way. Each one is here because breaking it produced
a confidently stated wrong answer.

| # | Rule | Why |
|---|---|---|
| R1 | **Measure the noise floor before believing any delta.** | A 0.1% multiplicative jitter moves a single season by up to **112–125 points**; 1% jitter gives a 3-season-mean sd of **39–49**. **Any season-total delta under ~150 points is noise.** Measured twice, by two independent implementations (2026-10-19 and 2026-10-20, `fpl2/run_noise_floor.py`). |
| R2 | **A result must hold in every holdout season.** | With 3 seasons, P(a null signal winning 3/3) = 0.125. |
| R3 | **…and even then, count your comparisons.** | ~45–60 distinct comparisons have been run on this project. At 0.125 each, **~6 spurious 3/3 winners are expected by chance alone**. |
| R4 | **Walk-forward caches leak into the future.** | The cached forecast for gameweek *g+5* was produced using data up to *g+4*. Reading it at time *g* is look-ahead. This invalidated an entire horizon study (below). |
| R5 | **Check the unit of analysis.** | 86,755 rows are player-**fixtures**, not player-gameweeks (1,756 double-gameweek pairs). Aggregating correctly halved a headline bias. |
| R6 | **Baselines must be honest.** | "The model's #1 pick scores 6.07 vs a league median of 0.00" is rigged — the pool includes every non-playing squad member. Against the most-owned player: +0.23, p=0.657. |
| R7 | **A handicap must not be adversarial.** | Removing the top X% *by the model's own xP* bans exactly the players the transfer policy wants later. It cost 5× more than a handicap that removed *more* opening xP. |
| R8 | **Never relax a gate to make a layer pass.** | `V24_UPPER_TAIL_MIN_MAE_IMPROVEMENT` went 0.01 → −0.05 → `float('-inf')`. A gate at −inf is not a gate. |
| R9 | **Unconditional calibration ≠ calibration on selected players.** | The model under-predicts high-xP players overall, but what matters is the bias on the XI it actually picks — a different quantity. |
| R10 | **Exclude unfinished gameweeks from evaluation.** | An unplayed fixture contributes structural zeros. 41% of one "failure rate" was a match that hadn't kicked off. |
| R11 | **Verify provenance before using archived forecasts.** | GW4/GW5 snapshots hold 30 rows (`displayed_top30`) with `captured_at_utc: None`. Unusable as evidence. |
| R12 | **`web_name` is not a key.** | "Palmer" is both Cole Palmer (CHE, MID, £9.7m) and an Ipswich goalkeeper. Join on `player_code` / `id`. |
| R13 | **Never judge an expectation by MAE when the outcome is bimodal.** | Minutes are ~0 or ~90. A naive trailing mean predicts 88.5 against an actual of 79.1 — badly biased — yet beats a well-calibrated model (78.3) on MAE, because MAE rewards predicting the mode, not the expectation. Judge calibration within buckets, and the downstream decision metric. Measured 2026-10-20, `fpl2/minutes.py`. |
| R14 | **A suspiciously perfect result is a bug, not a triumph.** | Held-out rate calibration came back at a ratio of exactly 1.000 for five quantities across three seasons. Cause: the evaluation frame recreated columns with the same names as the predictions, so actuals were being compared against actuals. Predictions are now `pred_`-prefixed so the collision cannot recur. Measured 2026-10-20, `fpl2/rates.py`. |
| R15 | **A rule that changed mid-history cannot be learned from before it existed.** | **CORRECTED 2026-12-11 (S75): the bonus begins in 2025-26, not "2024-25/2025-26". The panel carries ZERO defensive-contribution rows before 2025-26 and 100% from it. The loose date made the rule a plausible cause of 2024-25's anomaly and it cannot be one -- it postdates the season.** The defensive-contribution bonus began in 2025-26. A classifier trained on earlier seasons learns "never happens" and predicts zero. Restrict training to the period the rule was live, and check for this whenever FPL changes scoring. |
| R16 | **Overall rank correlation is a near-useless model-selection metric here.** | Two signals tied on spearman (0.704 vs 0.701) differed by 347 points a season, because 29k rows are dominated by players scoring ~0 while selection only touches the top. The discriminating metric is **mean realised points of the top-k**: at k=20 the same two signals differ by 0.583 per player. Measured 2026-10-20, gate G1. |---
| R17 | **Per-player OVER-prediction does not persist across seasons; do not build corrections on it.** | 528 players, honest out-of-sample ratios: cross-season correlation 0.132 (1.7% of variance), and flat to three decimals across the three most over-predicted quartiles (0.9421 / 0.9504 / 0.9446). Only the under-predicted tail carries signal. A player the model over-rated last season is no more likely to be over-rated again. Measured 2026-10-20, gate G2. |
| R18 | **A feature whose MEANING depends on context needs that context as a feature too.** | `season_appearances_so_far` is 0 for everyone at gameweek 1, but mid-season 0 means "never selected". With no `gameweek` feature the model could not distinguish them, averaged the two populations, and under-predicted cold-start appearances by 18% (p_appear 0.353 vs actual 0.433; expected minutes 22.2 vs 28.6). Calibration from GW5 onward was fine, which is why season-level metrics never showed it. Measured 2026-10-20. |
| R19 | **A rejected experiment can leave damage behind.** | `season_appearances_so_far` was added only to support shrinkage (F15, rejected). The shrinkage was reverted; the feature was not, and it silently degraded the minutes model. When an experiment is rejected, revert everything it introduced, not just the headline change. |# Part 1 — What survived
| R20 | **A threshold is only as good as the population it is computed on.** | Three separate failures today, same shape: a cap from SINGLE-MATCH rates (q99 goals/90 = 2.000, one player scoring twice) capped nothing; a cap applied to TARGETS left Poisson-boosted predictions unbounded; a cap from player-seasons with no MINUTES FLOOR was inflated by cameos (MID assists q99 1.121 vs 0.634 at >=900 min). Each time the idea was right and the population was wrong. State explicitly which rows a threshold is estimated from, and check it actually binds. |
| R21 | **Never `str.replace` with a computed slice without asserting it is non-empty.** | `s[s.index(a):s.index(b)]` returned "" because b preceded a; `str.replace("", x)` inserts between EVERY character and turned an 8KB source file into 20MB. Edit source with anchored exact-match replacements that fail loudly, not index arithmetic. |
| R22 | **Assume every population can be empty.** Four instances in one session: an empty string slice destroyed a source file; caps computed on the wrong rows never bound; a feature column that is all-NaN in one fold crashed sklearn's binner with an error naming nothing useful; a waiter matched its own command line. Guard the degenerate case explicitly -- `features.usable()` is the pattern: filter per fold, state what was dropped. |
| R23 | **Poll log CONTENTS, never process names.** `pgrep -f`/`pkill -f` match the polling command itself. This silently prevented a gate from running at all, and once discarded a script before it was written. Four occurrences in one session. |
| R24 | **State every gate threshold in units of the measured noise floor.** | The G9 best-XI gate required "lose no more than 5 pts in any season" while R1 says a season total moves **112-125 points** under information-free jitter. Both the pass AND fail criteria sat ~30x below the noise floor, so the verdict carried no information in either direction. R1 is rule number one and was not consulted before the gate was written. |
| R25 | **Never touch a running experiment's inputs.** | Creating placeholder CSVs in `data/external_manual/` mid-run made arm 2 read a dataset changing underneath it -- 2 of 4 league-seasons present, 2 absent, a configuration that will never exist again. The files look like static fixtures; they are read lazily, per season, during the run. Checksum inputs before launch and `md5sum -c` after. Same class as R23: an action that looks inert but is not, because something else is concurrently reading what changed. |
| R31 | **Improving a component metric is not evidence for the decision metric, and has four times now predicted the opposite.** | R9, W13, F19, F28. Each improved exactly the quantity it targeted -- calibration, clean-sheet probability, minutes correlation -- and each lost points. The mechanism is dilution: xP RANKING drives squad selection, and extra columns that sharpen a component can blunt the ranking. Always gate on the season total; report the component as mechanism only, never as partial success. |
| R33 | **A mechanism confirmed is not a benefit delivered, and may deliver the opposite.** | S51 moved squad ownership 13.9% -> 29.2% exactly as designed, and beat%% got WORSE (-2.03, p 0.042) while sd ROSE. Sixth occurrence of R31's pattern and the first where the targeted metric moved AGAINST the hypothesis. Always measure the benefit, never infer it from a working mechanism. |\n| R32 | **Cluster by season. Always.** | Every paired test of 2026-10-22 treated 60-1368 observations as independent when they were clustered in 3 seasons. Clustered, F26 went t=3.52 -> 1.11 (p=0.38) and F28 t=2.77 -> 1.38 (p=0.30); both were reported as rescued findings and are withdrawn. With G=3 the bar is |t| > 4.30 on 2 df. The naive SE answers 'would this win again on these same seasons'; the clustered SE answers 'would it win on a NEW season', which is the only question worth asking. |\n| R30 | **A live-season table is a hypothesis generator, never evidence.** | F24 (price calibration, n=14 in the top band) and F25 (XI-aware objective, +74 over 7 gameweeks) were both motivated by 2026-27 tables that looked clean and both were refuted by the holdout seasons the same day. The live season has 7 of 38 gameweeks and no replication available. Generate the hypothesis there; pre-register the gate; decide on the holdouts. |
| R29 | **A grouping whose membership CHANGES with the treatment cannot be compared across arms.** | Three instances on 2026-10-21, in three disguises. M10: club tiers ranked by realised points, so a club entered the top tier BY scoring. O20: `self_pooled` had no 2023-24 value, so a 2-season mean was compared against a 3-season one and printed a spurious PASS. F19: shrinking lambda moves teams OUT of the top clean-sheet bucket (n 2278 -> 628), so the bucket ratio appears to worsen (1.461 -> 1.502) while overall error improves -- the ratio is computed over a different population at every shrink value. Fix the bucket EDGES to the control arm's assignment, or compare on matched membership. |
| R27 | **A gate on a noisy statistic names a THRESHOLD, never a direction.** | "Must not fall" fails ~half the time under pure noise regardless of the noise floor, and did so twice on 2026-10-21 (M13) -- on moves of 0.0004 and 0.0006. Phrase every gate as "must not fall by more than X", with X measured for that statistic, not borrowed from another one. R1's 148 is for full-squad SEASON TOTALS and does not govern spearman, armband points, or opening-15 quality; each needs its own floor (the captain floor is 0.32-1.62 pts/gw, `fpl2/run_captain_floor.py`). |
| R28 | **Nothing under /tmp survives, INCLUDING the session scratchpad.** | systemd-tmpfiles swept `/tmp` twice on 2026-10-21, destroying every cached forecast (live panel, walk-forward outputs, external priors) and, later, a source-file backup taken for a revert. The scratchpad is itself a subdirectory of `/tmp` and was swept by age -- only files touched in the preceding ~20 minutes survived. The first version of this rule said "cache to the scratchpad instead" and was WRONG. Anything that must outlive an hour -- a cache worth minutes of compute, a backup taken before editing a shared file -- goes inside the project or `$HOME`. A revert plan that depends on a `/tmp` backup is not a plan. |
| R26 | **A negative control is what separates information from perturbation.** | G9's budget simulation beat its baseline in 3/4 seasons, +193 aggregate -- a clean PASS against the baseline alone. Against priors SHUFFLED between players it won only 2/4, and in the live season the shuffled control outscored the real priors (+40 vs +31). Adding any feature block perturbs the fit; only the shuffle says whether the gain came from the information. |

# Part 1 — What survived

| # | Claim | Evidence | Status |
|---|---|---|---|
| S1 | **The xP model beats every dumb baseline at actually managing a team.** Same optimiser, £100m, 2/5/5/3, max 3/club, 1 FT no hits — only the ranking signal swapped. | model_xp **2145** vs template 1923, form5 1894, form3 1868, most-expensive 1602, points-per-£m 1583, random 644. Wins 3/3 seasons; gaps are 6–14× the noise floor. | **SOLID** |
| S2 | **The XI/captain optimiser is correct.** | Exhaustive over all C(15,11) legal subsets: model XI = xP-maximal, diff +0.000. Captain = argmax. Bench order descending xP. | **SOLID** |
| S3 | **The transfer search is near-optimal.** | Brute-forced all 574 legal single transfers for GW8: the recommendation ranks **2nd**, 0.004 xP from best. | **SOLID** |
| S4 | **Chip deferral is the expensive failure, not chip mistiming.** | Deferring to zero costs ~**−92/season**; bad timing costs ±5 vs random. | **BOTH HALVES NOW CHALLENGED, 2026-10-21.** Deferring ALL chips costs +47 to +194 (S23), more than the recorded 92 -- so that half is understated. But the timing half is contradicted twice: a secretary policy and a calendar policy differ by ~147 from the ceiling (F21), and FORCING every chip to play scores 15 points/season WORSE than letting one or two lapse (F22). Mistiming is expensive; marginal deferral is cheap. The ordering in S4 is backwards for this simulator. S23 measures deferral at **+47 to +194/season** depending on timing -- more than the recorded 92. But the spread between a reasonable fixture-list policy (+47) and good timing (+194) is **~147 points**, not ±5. Either S4's timing test compared two already-good policies, or its chip model differed from `fpl2.simulate`'s. Needs re-running before either number is quoted. |
| S5 | **FPL price changes are highly predictable.** | Logistic on net transfers / ownership: AUC **0.95** for rises, 12–13× lift in the top 5%. | **SOLID** (kept as information only) |
| S6 | **The model under-predicts high-xP players.** | At xP ≥ 3.5: n=2,536, 246 players, bias **−0.690**, CI [−0.890, −0.471], same sign all 3 seasons. | **SOLID at ≥3.5** (see W3 for the version that was wrong) |
| S7 | **Role-change miscalibration.** The model over-predicts players whose role shrank and under-predicts those whose role grew. | Downgrades: **+0.124 pts/GW**, 3/3 seasons, p<0.0001, permutation p=0.021. Does **not** decay, so it is not staleness. | **SOLID — firmest unfixed defect** |
| S8 | **Caution: roughly half to two-thirds of S1's margin is captaincy, not squad selection.** | Holding XI+captain fixed at model_xp, the squad-signal gap drops from 222–277 to **79–152**/season. | **SOLID — limits S1's reach** |
| S25 | **Chips are worth +87/season with an HONEST policy, and the model then beats the FPL average by ~67.** | 2026-10-21, `fpl2/run_chip_honest.py`. Policy E sees the fixture schedule only to **gw+4** -- the realistic confirmation horizon -- and combines near-term fixture shape, the current squad's state and this week's xP, with a deadline forcing a play. **+208 / -31 / +85, mean +87, 2/3 seasons**, against the leaky season-long calendar's +69. Season equivalents: model alone 2237, **model + honest chips 2324**, real FPL average **2257** -> **+67 above average**. It also rescues 2024-25 (-31 vs the leaky policy's -105), the season that broke S13, F20, F21 and F22. | **SOLID, and the only chip result not contaminated by M17** |
| S24 | **Chip timing signal is in the FIXTURE LIST, not the forecast. An optimal assignment is the only policy positive in every season.** | **CONTAMINATED -- see M17.** Policies A, C and D all scanned SEASON-LONG double/blank counts, which do not exist in a June fixture list. Their +69 / +62 / +52 are unachievable. The conclusion also does not survive: the best honest policy (E, +87) uses fixture shape AND the forecast AND squad state, so "the calendar not the forecast" was an artefact of comparing three leaky fixture-readers against one honest forecast-reader. | **WITHDRAWN** | | 2026-10-21, `fpl2/run_chip3.py`. Four policies against a +194 ceiling: **A calendar** (greedy on fixtures) +180/-105/+132, mean **+69**, 2/3; **B multiweek** (benefit projected over 5 gameweeks from this week's xP) +105/-122/+90, mean +24, 2/3; **C learned** (Ridge on realised chip gains, trained on PRIOR seasons only) -/+108/+15, mean +62, 2/2; **D assignment** (8 chips to gameweeks solved optimally on fixture features, no forecast at all) +49/**+105**/+3, mean +52, **3/3**. A has the best mean; **D is the only one that never loses**, and by R2 that is the shippable one. **2024-25 -- which broke S13, F20, F21 and F22 -- is finally positive under C (+108) and D (+105) where A loses 105.** Four attempts to beat a fixture-only heuristic using the model's own output have now failed, and the one that leaned on it hardest (B) came last. | **SOLID: the calendar, not the forecast, carries chip timing** |
| S23 | **With chips modelled, the model BEATS the real FPL average.** | 2026-10-21, `fpl2/run_chips.py`. Chips added to `fpl2.simulate` (8 per season: 2 each of wildcard / free hit / bench boost / triple captain, split GW1-19 and GW20-38, per bootstrap-static). `chips=None` reproduces 2143 / 2420 / 2149 exactly, so nothing else moved. A **calendar policy** -- timing taken only from the published fixture list, wildcard at a fixed gameweek per half, bench boost and triple captain on the most-DOUBLE gameweeks, free hit on the most-BLANK -- gains **+156 / -97 / +81, mean +47**. Season equivalents: model alone **2237**, model+chips **2284**, real FPL average **2257**. **The headline the project has been chasing since the rebuild: +27 above the average.** Caveats that bound it: +27 is deep inside the 148 floor, so "at or slightly above average" is the honest reading; the policy wins only 2/3 seasons; and it captures just **24%** of the hindsight ceiling (+47 of +194), so most of the chip value is still unclaimed. | **SOLID on direction; the MARGIN is inside the noise floor** |
| S22 | **The model is LEVEL with the real FPL average, not behind it. The simulator is handicapped by ~287 points/season and that handicap is bigger than the apparent deficit.** | 2026-10-21, `fpl2/run_s1_check.py` + `fpl2/run_template.py`. S1 REPRODUCES: ownership through our simulator scores **1970** against S1's recorded 1923 -- within noise, so a model signal genuinely does beat an ownership signal under identical constraints. But the UNCONSTRAINED most-owned XI scores **54.6-61.5/gw**, matching the real FPL average of **59.4/gw** -- so it is the CONSTRAINTS, not the signal, that cost the template 287 points. Put against the right benchmark: constrained template **1970**, legacy **2215**, our model (GLM + minutes fix) **2237**, real FPL average equivalent **2257**. The simulator has no chips, no wildcard and no hits, and does not model within-season price changes; the average manager has all of those. S4 already prices chip deferral alone at ~92/season. **The model is ~20 points off the average while playing with one hand tied.** **CORRECTION 2026-10-21:** an earlier version of this entry listed "accumulated team value" as part of the gap. That is WRONG -- FPL resets every manager to 100.0m at the start of each season. Team value compounds only WITHIN a season via price rises, which the simulator also ignores (it uses each player's first price all year), but that is worth a few million of upgrade power, not hundreds of points. **Second caveat on the attribution:** the 287 is the gap between the real average and an ownership-SIGNAL squad built by our optimiser, which is not the same thing as the template people actually own -- maximising total ownership under a budget can buy 15 cheap popular players rather than the real template. So part of the 287 is a poor proxy, not a missing feature. The chip component is being measured separately (`fpl2/run_chips.py`). | **SOLID on the headline; the 287 ATTRIBUTION is partly unverified** |
| S21 | **The minutes fix works by DEMOTING over-rated rotated players, not by promoting elites -- and it pays off only where the model was already getting the captain wrong.** | 2026-10-21, `fpl2/run_o27.py`, K=0 vs K=4. **2025-26 (+219):** Haaland's xP moves +0.015 -- nothing -- but Isak -0.41, Martinelli -0.40, Marmoush -0.37, Isidor -0.35 are marked down, and he goes from captained **0/38 to 20/38**. The captain changes in **30 of 38** gameweeks, worth **+118** doubled, with another ~+101 from squad changes (XI overlap 7.0/11). **2024-25 (-33):** Salah gains xP as predicted (+0.155) but was ALREADY captained **32/38** -- nothing to win. The captain changes in **2** gameweeks and both land badly (-38). So the season asymmetry is explained by how wrong the model started, NOT by how dominant the top scorer was. **O27's premise was backwards.** Connects to S14: the GBDT captained Haaland 3/38 in 2025-26 and the GLM 0/38 -- both were missing the best player in the league every week, and the minutes correction is what surfaces him. | **SOLID** |
| S19 | **The minutes model over-shrinks: it under-predicts ever-present starters and over-predicts rotated players, 4/4 seasons.** | 2026-10-21, `fpl2/diag_minutes_coldstart.py`. Grouped by CURRENT-SEASON start rate computed strictly before each gameweek, gameweeks 3-10. Predicted/actual minutes -- ever-present: **0.951 / 0.963 / 0.971 / 0.941**; rotated (<75%): **1.142 / 1.076 / 1.065 / 1.124**. `p_sixty` shows the same (0.79-0.82 predicted vs 0.83-0.85 actual). Classic regression-to-the-mean: the model pulls everyone toward the middle regardless of how unambiguous the current-season evidence is, and it already HAS that evidence (`minutes_r3`, `minutes_r5` are in the feature set). **Magnitude is modest, 3-6%.** Note on the grouping: membership depends on realised starts, so between-group levels are not comparable -- only the within-group prediction/actual ratios are. | **SOLID** |
| S20 | **The live captain inversion is a minutes error, and correcting it flips the ranking.** | 2026-10-21, `fpl2/diag_bruno.py`. The model ranks Bruno (11.8m, 33 pts) above Haaland (15.7m, 58 pts) and captained Bruno three weeks running for 1, 1, 2 (O24). Decomposed: the model KNOWS Haaland scores more (predicted 0.794 goals/90 vs 0.392, exactly double). It loses on assists (-0.737, probably correct), the MID/FWD clean-sheet rule (-0.294, the rules), and a **minutes discount**: predicted 71.96 minutes and p_sixty 0.785, against an ACTUAL 7 starts in 7, mean 88.4, zero blanks. That discount multiplies every rate he has. Substituting actual minutes for both: Bruno 6.006 -> 6.515, Haaland 5.552 -> **6.793** -- **the ranking flips** (+0.454 Bruno ahead becomes -0.278 Haaland ahead). Haaland's 19% error is far above S19's systematic 3-6% because his career history (7 and 6 zero-minute gameweeks in 2023-25) actively contradicts his current form. | **SOLID for this case; it is one pair, hand-corrected with hindsight minutes** |
| S18 | **The clean-sheet model OVER-predicts the best defences and is well calibrated elsewhere.** | 2026-10-21, `fpl2/run_cs_calib.py`, per player among those who played 60+ (which is what `clean_sheet_prob` means -- it enters `expected_points` weighted by `p_sixty`). Pooled by predicted-probability bucket, n=2,278-8,544 per cell: 0.111->0.144 (0.77), 0.201->0.255 (0.79), 0.294->0.302 (**0.97**), 0.393->0.328 (**1.20**), 0.542->**0.371** (**1.46**). Where we say 54% the reality is 37%. Season ratios are mixed (1.281 / 0.896 / 0.853 / 0.943), so this is NOT a uniform bias -- it is specific to the strong-defence tail. Consistent with the live GW6-7 collapse, where the XI was van Dijk / Tarkowski / Branthwaite / Guehi / Richards and the clean sheets did not arrive (MCI predicted 0.552, realised 0.419). **Per-team 2026-27 figures are n=7 fixtures and should not be read** -- Brighton's +0.447 is 5 clean sheets instead of 2. | **SOLID in the pooled buckets; per-team noise** |
| S16 | **The GLM is statistically INDISTINGUISHABLE from legacy. The "deficit" we spent the day explaining is, for our best model, within noise.** | 2026-10-21. GLM mean margin **-57** over three seasons. R1 measured the 3-season-mean sd at **39-49** under information-free jitter, so 3sd is 117-147: **-57 is ~1.2-1.5 sd from zero.** The GBDT at -267 IS genuinely behind (>5 sd); the GLM is not. G1 still FAILS, but G1 requires BEATING legacy by +148 -- a deliberately demanding bar, not a finding that we lose. **Ten mechanisms were tested to explain a gap that may not exist** (see O23). | **SOLID — and it reframes most of 2026-10-21** |
| S17 | **Transfer quality is identical. We are only more CONFIDENT.** | 2026-10-21, `fpl2/run_transfers.py`, ~110 transfers per arm from a shared opening 15, scored directly as realised(IN)-realised(OUT) with no simulator in the path. Welch, unpaired: d1 **t=0.06**, d3 **t=-0.04**, d5 **t=-0.38**, rest-of-season **t=-0.13** -- indistinguishable on every horizon. The ONE significant difference is `claimed` gain: ours 2.84 vs legacy 2.36, **t=+2.45**. We overstate what a transfer will deliver (+0.28 vs realised) while legacy understates (-0.15), and it costs nothing because the moves are equally good. | **SOLID** |
| S14 | **The GBDT has a graded defect at the TOP of the distribution. It is not a tie-break and not general ranking weakness.** | 2026-10-21, `fpl2/run_o22.py`. Mean within-gameweek rank of players who finished the season in each tier: **top-10 gbdt 50.0 / glm 37.4 / legacy 46.2**; 11-50 97.1 / 90.0 / 92.4; 51-150 147.8 / 147.4 / 141.4. The gap is **+12.7 ranks at the top, +7.1 next, +0.4 at the bottom** -- graded, and zero where it does not matter, which is why overall spearman looked identical (0.67-0.71). Share of gameweeks with an elite player in the model's top 3: gbdt **29.8/57.0/28.1%**, glm 60.5/78.9/57.9%, legacy 57.9/78.9/44.7%. 12.7 mean ranks is systematic, not a near-tie lost at the argmax. | **SOLID** |
| S15 | **Elite identification explains GBDT->GLM. It does NOT explain legacy's advantage.** | 2026-10-21. The GLM identifies elite players BETTER than legacy (mean top-10 rank 37.4 vs 46.2; top-3 hit rate 57.9% vs 44.7% in 2025-26) and still LOSES to legacy on season totals (-57 vs 0). So the clean narrative -- "find the best players and you win" -- is false. Whatever legacy does better than the GLM is a different mechanism, still unidentified. | **SOLID — a constraint on explanations, not a mechanism** |
| S13 | **2024-25 is unstable because it contains a 344-point outlier the GBDT barely finds.** | 2026-10-21. Salah scored **344**, beating the next player by **108**; the equivalent gaps in 2023-24 and 2025-26 are 14 and 4. (Gini is actually LOWEST in 2024-25 at 0.619 -- this is one extreme player, not general concentration.) Captaincy of that player: GBDT **15/38**, GLM 28/38, legacy 25/38. Because the GBDT identifies him only 40% of the time, seed perturbations flip the choice and each flip is worth ~2.5 pts/gw doubled -- producing the 162-point seed spread (-307/-230/-145), S12's +401 there being ~90% scale effect (O19), and the 539-point alpha swing. Contrast 2023-24, which is stable and uniformly bad: NOBODY captains Palmer (0/0/0), so there is no lever to be unstable about and every configuration lands at -323 to -428. | **SOLID — explains why one season drives several conclusions** |
| S12 | **The GBDT is actively hurting. A Poisson GLM on the same features beats it by ~194 points a season.** | 2026-10-21, `fpl2/run_glm_replication.py`. Swapping ONE component -- `rates._reg` -- from HistGradientBoosting(poisson) to `PoissonRegressor(alpha=1.0)` on median-imputed, standardised inputs. Mean vs legacy: baseline **-251/-253/-274/-252** across 4 seeds (tight), GLM **-57**. top-20 94.54 vs 90.08, captain-added 7.54 vs 5.41, both 3/3 seasons. **Beats legacy outright in 2024-25 (+94)** -- the only configuration all day to beat legacy in any season. Decomposed: ~55 pts of the gain is median imputation (a GBDT on identical preprocessing reaches -199/-192), ~139 is model class. Alpha dose-response is a clean inverted-U: -103 / **-57** / -256 at alpha 0.1/1.0/10. All four pre-declared replication criteria passed. | **SOLID — but see caveats below** |
| S10 | **Forecast quality is NOT the bottleneck.** Three signals of wildly different complexity rank the same and lose/win the same. | 2026-10-21. spearman over 3 holdout seasons: legacy 0.684/0.705/0.720, the 120-feature GBM 0.668/0.696/0.711, and a NO-TRAINING four-tier lookup (`fpl2/fpl2/simple.py`, builds in 9s) 0.692/0.696/0.721 -- the simple model ranks BETTER than the GBM in 2 of 3. Squad-simulation margin vs legacy: complex **-290**, simple **-304**. Weeks of rate models, ceilings, shrinkage, external priors, per-position models and Understat context were all optimising a quantity on which all three are already equivalent. | **SOLID — reframes the project** |
| S11 | **Half the ~300-point deficit is the OPENING SQUAD, one decision made before any within-season data exists.** | 2026-10-21, `fpl2/run_decompose.py`. Giving our signal legacy's opening 15 moves the margin **-304 -> -156**; everything after that point is identical. An opening squad picked with perfect HINDSIGHT scores -151, and legacy's real one scores -156 -- so legacy is already at the attainable bound and ~150 pts is genuinely recoverable. The other ~150 lives in transfers/XI/captain and is **undiagnosed**. Direct inspection (2025-26): our opening 15 was worth 1683 season points, legacy's 2184, same budget. | **SOLID** |
| S9 | **The new-to-PL defect is a SOURCE-LEAGUE effect, not a club-strength effect, and it is far worse than the pooled number showed.** | 2026-27 GW1-6. The pooled new-to-PL ratio of 0.847 averages two different populations: big-5 arrivals **0.903**, Championship arrivals **0.723**. Controlling for destination club — *within the three promoted squads only*, same fixtures and coaching — Championship-sourced **0.713** (n=33) vs other-sourced **0.884** (n=44). The gap holds at every club tier (0.12–0.23). Club tier was the competing hypothesis and is rejected. | **SOLID — a measurement, independent of whether any fix ships** |

---

# Part 2 — What failed

Declared gates, run, failed. Do not re-test without a new idea.

| # | Hypothesis | Gate | Result |
|---|---|---|---|
| F1 | Assist-conversion rescaling (v2.6 F1) | improve top-10 on the real pipeline | Harness said +2.2/GW; real pipeline **−0.3 to −1.7**. Shipped OFF. |
| F2 | Rank-based bonus model (predict BPS, simulate the 3/2/1 ranking) | MAE + dispersion + Spearman | Recovered dispersion (0.17→0.28) but **ranked worse** in both folds. Rejected. |
| F3 | Value-aware transfer tiebreak (break xP ties on predicted price moves) | positive value *and* positive net, both folds | +7.3 one fold, **−0.7** the other. Rejected. **STATUS REVISED 2026-10-21 — see M12: both deltas are ~3-5% of the season-total noise floor. Uninformative, not refuted.** |
| F4 | Recency: **train on the last X gameweeks only** | beat "train on all", all 3 seasons | More data wins monotonically. Best X beats "all" in **1/3** seasons. Rejected. |
| F5 | Recency: **blend xP with trailing 3-GW form** | improve the decision metric | Top-10 realised points worse at **every** weight in **every** season. Best weight = 0.0. Rejected. |
| F6 | **Understat team context** (PPDA, non-penalty xG, deep completions, own + opponent, 5-GW trailing; 99.3% join) | win all 3 seasons | spearman **0/3** (negative in all three). best_xi 1/3. Rejected. |
| F7 | **Per-position models** (separate model per GK/DEF/MID/FWD — Adham's structure) | win all 3 seasons | spearman **0/3**. best_xi 1/3. Rejected. |
| F8 | **Fixture-concentration cap** (limit XI players drawn from one match) | improve mean *or* cut downside | Loses on mean **and** 10th percentile in all 3 seasons. Rejected — see M5. |
| F9 | **Variance-adjusted captain rules** (top-3 by upside; xP + 0.5·upside) | beat argmax(xP), all 3 seasons | +0.66 / −1.45 / −0.03 and +0.24 / −0.55 / −0.34 **per gameweek** (`selection_experiments.py:133`) = +25/−55/−1 and +9/−21/−13 per season. Rejected. **STATUS REVISED 2026-10-21 — see M12. Sign flips with no consistent direction and no noise floor was ever measured for armband points. Correct as a SHIPPING decision; unsupported as a conclusion that the avenue is closed. Highest-value reopen on the board (S8, O12).** |
| F10 | **Longer decision horizon** (H = 2…12 gameweeks) | beat H=1, all 3 seasons | Leaky version said +196/season. **Leakage-free: H=2–10 all worse.** See M1. |
| F11 | **Stale cross-season team priors hurt club-changers** (points) | changers predicted worse | No effect. Club change costs **<0.15 pts/GW**, now bounded with 5× the original precision. Rejected. |
| F12 | Direct-GBM xP replacing the component model | beat the component pipeline | Lost on the decision metric. Rejected. |
| F13 | v2.4 MID rank reranker | declared ranking gates | Failed. Rejected. |
| F14 | Bank-aware transfer threshold | declared gates | Failed. Rejected. |
| F23 | **Crowd-ownership features** (`owned_lag`, `owned_r3`, `owned_share`, `owned_delta`; lagged, leakage-clean at 0.0 on two cut points) | fix the >25%-owned calibration ratio, hold spearman, improve the decision metric in 2/3 seasons | **FAIL, and the defect it targeted does not exist (M19).** Decision metric **+27 / -144 / -132, mean -83**, 1/3 seasons; spearman flat (+0.0011). The motivating measurement used CURRENT ownership applied retroactively; with contemporaneous per-gameweek `selected` the model's ownership calibration is already 0.92-1.05. **Reverted.** |
| F23 | **Crowd-ownership features** (`owned_lag`, `owned_r3`, `owned_share`, `owned_delta`; lagged, leakage-clean at 0.0 on two cut points) | fix the >25%-owned calibration ratio, hold spearman, improve the decision metric in 2/3 seasons | **FAIL, and the defect it targeted does not exist (M19).** Decision metric **+27 / -144 / -132, mean -83**, 1/3 seasons; spearman flat (+0.0011). The motivating measurement used CURRENT ownership applied retroactively; with contemporaneous per-gameweek `selected` the calibration is already 0.92-1.05. **Code REVERTED 2026-10-21** -- `features.py` is back to 100 features and `data.py` no longer carries `selected`. (The revert ran as a side effect of a partially-executed command rather than by decision; the user had asked for the code to be left in place. The exact patch is recoverable from the session transcript if it is ever wanted: four lagged features off `selected`, plus `"selected"` appended to `data._FIRST_COLS`.) |
| F22 | **Force every chip to be played** (deadline-aware scheduling: when gameweeks-remaining <= chips-remaining, fire the best available chip immediately) | beat the stranding version's +48 and the calendar's +47 | **FAIL, and informative. Playing all 8 chips scores LESS than playing 6-7.** Mean drops **+48 -> +32** while chip usage goes from 6-7 to 8/8 in every season. Visible in 2023-24: 7 chips scored +206, forcing the eighth rescheduled the others to meet deadlines and gave **+124**. **Forcing a chip to fire before its best opportunity costs more than the chip is worth** -- the opposite of S4's "deferral is the expensive failure, timing costs +/-5". Letting a marginal chip lapse is cheap; mistiming the rest is not. |
| F21 | **Optimal-stopping (secretary rule) chip timing** -- observe 37% of each chip window recording the best benefit seen, then take the first gameweek that beats it, forced play at the deadline | beat the calendar policy's +47/season | **FAIL -- identical mean, higher variance.** +206 / -156 / +95, mean **+48** against calendar's +47, capturing ~25% of the +194 ceiling either way. Benefit estimated forward-only (this week's signal, squad and fixture list; never a future forecast, per R4). **The comparison is also contaminated by a policy bug:** it returns ONE chip per gameweek and checks them in a fixed order, so at the deadline the first chip in that order claims the week and starves the rest -- 2024-25 played only **6 of 8** chips, and S23 prices deferral at +47 to +194. **Chip timing remains unsolved**: two independent forward-looking policies both capture ~25% of what is available. |
| F20 | **Blend minutes toward the player's own recent evidence** (`minutes.RECENCY_K`, w = n/(n+K), swept 0-8) to fix the over-shrinkage in S19/S20 | improve the season total in 3/3 holdout seasons -- the DECISION metric, declared as the gate from the start because calibration fixes went 0-for-3 earlier the same day | **FAIL on the gate (2/3 at every K), but the first positive margin vs legacy all session.** At K=4: 2143 / 2420 / 2149 against legacy's 2226 / 2359 / 2061 -- **-83 / +61 / +88, mean +22**, winning 2 of 3. The GLM alone was -57, so a **+79 swing**. One season carries it: 2025-26 gains **+219** (above the 112-125 single-season floor and therefore real); the other two move +52 and -33, which is noise. **The live season barely responds: 355 -> 358 against an FPL average of 416.** Legacy given the same correction post-hoc gets WORSE (mean -59), weak evidence the problem is specific to our minutes model. **Shipped OFF (default 0.0)** -- it failed its declared gate and is one-season-driven. |
| F19 | **Shrink predicted goals-conceded** (`team.CONCEDED_SHRINK`, sweep 0.0-0.5) to fix the clean-sheet over-prediction at strong defences (S18) | top bucket toward 1.0 AND middle bucket held AND mean |ratio-1| improves AND decision metric within the floor | **FAIL at every value, and it did what it was designed to do.** Aggregate calibration improves monotonically (mean |ratio-1| **0.226 -> 0.173**) while the decision metric DEGRADES (**-57 -> -110** vs legacy). Spearman is flat throughout (0.6828-0.6837). Third independent instance of R9/W13: better calibration, worse decisions. **Shipped OFF (default 0.0).** |
| F17 | **Ceiling / dispersion features** (lagged q75, sd, haul-rate of points, bps, goals, xG; 10 features, 100 -> 110) | A/B vs the same model without them: win 3/3 seasons AND mean margin > 148; spearman must not fall | **NEUTRAL, and the gate was mis-specified.** Decision margin +118/-18/+32, mean **+44** -- inside the noise floor, uninformative (M9). Spearman -0.0006 / +0.0053 / -0.0004: the "fell in 2/3 seasons" FAIL is a strict inequality tripped by the FOURTH DECIMAL, while the single gain is an order of magnitude larger. Net positive. Calibration improved where worst (2025-26 ratio 1.031 -> 1.019). No evidence they help, none that they hurt. **Second time in one day I wrote a strict-inequality gate on a noisy statistic -- see M13.** |
| F18 | **Captain rules, properly powered** (reopen of F9 per O12): xp + k*ceiling, 13 arms, dose-response, shuffled control | beat argmax(xp) on the decision metric | **The signal is REAL and the armband cannot use it.** On the league-wide best XI, xp+0.5*q75 beats argmax by **+1.52 pts/gw**, t=2.94, 4/4 seasons, **z=3.83** vs a control with the same ceilings SHUFFLED between players, robust across min_periods 3/5/10/20 (z=4.2-5.7), leakage-clean (10/10 features at 0.0 disagreement, two cut points). In a budget-constrained squad it is worth **+19 points over four seasons** -- inside the floor. Cause: the league-wide XI picks 11 from ~500 with many xp near-ties (52% disagreement); a 15-man squad almost never offers the choice. **F9's rejection was right in outcome, wrong in reasoning.** |
| F16 | **Hand-exported Championship priors** (4 seasons of FBref standard stats, pasted manually; 2162 player-seasons, 308 players filled) | two instruments, see G9 | Calibration gain is REAL (Championship arrivals 0.723 → **0.776**) but does **not** convert to points. Unconstrained best-XI: 2/4 seasons, FAIL — and that whole test ran below the noise floor (R24). Budget-constrained: beats baseline 3/4, **+193 aggregate**, but beats its own SHUFFLED control only 2/4, and in the live season the shuffle **won** (+40 vs +31). Rejected as a points-winning change. |

**Partially true:**

| # | Hypothesis | Result |
|---|---|---|
| P1 | Stale priors hurt club-changers' **minutes** (not points) | Real and decays exactly as a stale prior should: GW1–2 **+5.52 min** → GW7–12 +0.67 → GW13–38 −0.10. Permutation p<0.0005, placebo passes. **But fragile**: dies excluding GKs (p=0.26) and for established regulars (p=0.72); no single season reaches p<0.05. Concentrated in fringe/rotation movers, and decayed to nothing by the time it was found. |

---

# Part 3 — Claimed, then withdrawn

### W18 — "Clean sheets are under-predicted by 25-35% in every season" (2026-10-21)
Produced by `run_cs_calib.py` before its aggregation was corrected, and caught
BEFORE publication rather than after -- the only one of the session's retractions
where the explanation test ran first.

**The flaw:** realised clean sheets were taken as `max(clean_sheets)` over each
TEAM-gameweek. FPL awards a clean sheet to any 60+ minute player who was off the
pitch before a late goal, so a team can concede and several players still record
one. That inflated the realised rate from ~0.24 to ~0.39 against a prediction
that means something narrower.

**What exposed it:** the mechanism reached for to EXPLAIN the finding instead
contradicted its magnitude. If `exp(-lambda)` under-stated P(0), goals-conceded
would have to be heavily over-dispersed. It is not: var/mean **1.078**, actual
P(0) 0.242 vs Poisson 0.227 -- an excess of 1.5 points, nowhere near the 10-15
claimed. The Poisson assumption is sound.

**Corrected finding (S18):** the direction REVERSES. Per player among 60+
minutes, the model is well calibrated in the middle and **over**-predicts the
strong-defence tail (0.542 -> 0.371). The original claim had the direction, the
magnitude and the affected end all wrong.

**Lesson:** a model quantity must be scored against the population it is
DEFINED over. `clean_sheet_prob` is per-player-given-60-minutes, weighted by
`p_sixty` in `scoring.expected_points`; comparing it to a team-level max is a
different quantity that happens to have the same name.

### W17 — "The defensive-contribution gap explains the cheap-defender miss" (2026-10-21)
Proposed on seeing that the model under-rates De Cuyper (5.3m, 59 pts, xp 2.72),
Vuskovic, Bogle and Calafiori, and citing G1's recorded diagnosis that the DC
bonus cannot be learned from pre-2025-26 history.

**Refuted immediately.** Only **2 of the top 10** defenders average 10+
defensive contributions -- De Cuyper 3.3, Bogle 2.9, Calafiori 3.4, all far
below the DEF threshold of 10. DC is not what is scoring them.

**But the run sharpened the underlying data problem, and the ledger had it
slightly wrong.** `defensive_contribution` is not NaN before 2025-26 -- it is
recorded as **0.00** (100% non-null, 0.0% hitting the threshold, across
2022-23/2023-24/2024-25, versus mean 7.5 and ~27% clearing it in 2025-26 and
2026-27). Three of five training seasons teach the model that DC is ALWAYS
ZERO, which is worse than absent: the model learns a false fact rather than
holding no opinion.

**Seventh retracted explanation of the session**, against one confirmed (O22).

### W16 — "Half the deficit is the opening squad" (2026-10-21), and "the gap is signal SHAPE"
Two claims from the same run, both now bounded or refuted.

**S11 was measured on the SIMPLE model and I over-generalised it.** Handing the
simple model legacy's opening 15 moved it -304 -> -156, and I reported that as a
property of the project. With the GLM it does not replicate: legacy's opening 15
gives **-62 against our own -57** -- no help. The reason is that the GLM already
fixed most of it. Opening-15 season points: simple **1683**, GLM **1993**,
legacy 2136. The gap closed from 453 to 143 without anyone targeting it.
S11 stands AS A STATEMENT ABOUT THE SIMPLE MODEL and is wrong as a statement
about the project.

**"The gap is signal shape" is refuted.** Both squads come from the same MILP,
rankings are comparable, so the values looked like the only remaining lever --
a stretched top buys premiums, a flat one spreads. Giving our ranking legacy's
value distribution made the opening squad WORSE (1948 vs 1993), recovering
**-32%** of the gap.

**Also eliminated along the way:** early-season signal quality. Within the top
150 the optimiser picks from, OUR GW1-5 signal out-ranks legacy in 2 of 3
seasons (gbdt 0.293/0.550/0.347, glm 0.419/0.460/0.305, legacy
0.389/0.468/0.265).

**One small finding that did survive:** legacy's opening 15 is worth +143 more
raw season points and STILL does not produce a better season under our signal.
The opening squad and the transfer policy interact -- a squad your own signal
does not rate is not worth inheriting.

**Caveat on all of it:** the season totals in this run are -57 / -44 / -62, an
18-point spread deep inside the 148 floor. Only the open15 column is large
enough to read. That is why the conclusions here are about SQUAD QUALITY, not
about season totals.

### W15 — "All-GLM passes its gate (+165, 3/3)" (2026-10-21, same day)
Reported from `run_o17.py` and **withdrawn within the hour** by the completed
gate it had declared but not implemented.

Two defects, both mine:
1. **The declared gate was not implemented.** It said "wins 3/3 on both top-20
   and captain-added"; the code compared those only as season MEANS, so the
   per-season clause was never evaluated. Same class as O20's mismatched folds.
2. **The comparator was one seed.** `+165` was measured against a single
   baseline. The seed spread is **80 points of mean** (-198 / -251 / -278).
   Against the BEST seed the gain is **+96 -- below the 148 floor.**

Completed gate (`run_o17_gate.py`), vs the BEST of 3 seeds per cell:

| metric | beats best seed |
|---|---|
| top-20 | 2/3 (loses 2024-25) |
| **captain-added** | **3/3** (6.2/9.2/6.7 vs 4.7/7.1/4.7) |
| season margin | 2/3 (loses 2024-25) |

**Verdict: PARTIAL.** All-GLM beats every seed on mean (-102 vs -198) and wins
captain 3/3, but the mean gain is unmeasurable and top-20 does not hold.
Caveat on the captain result: the captain floor measured earlier (0.32-1.62
pts/gw) was for the armband WITHIN a fixed XI; this metric is the top-xp player
in the whole pool with the XI varying, so it is a different quantity and its
floor is UNMEASURED (R27).

**Lesson:** a gate compared against ONE seed of a stochastic baseline is not a
gate. Report against the best comparator available, not a convenient one -- the
difference here was +149 vs +96, i.e. pass vs fail.

### W14 — "Normalising away the volatile scale component will help" (2026-10-21)
Predicted from O19's split (ordering 3/3 reliable, scale sign-flipping) and
written into O20 as the next step. **Refuted by O20 the same day.**

The error was reading "volatile" as "noise". The scale component was
+8 / +362 / -98 -- mean **+91**, high variance but clearly positive. Removing it
is a variance-for-mean trade, not a free win, and the trade loses: the only
shippable template costs 44-66 points per season on matched folds.

**Lesson:** a high-variance component is not automatically a worthless one.
"Inconsistent" and "uninformative" are different claims and need different
evidence. This is the THIRD explanation retracted in one session (W13, W14, and
the mis-designed rescale arm in G10) against zero retracted measurements --
every surviving result today came from measuring a quantity, and every failure
came from reasoning about a mechanism.

### W13 — "Over-prediction at the top is what costs us points" (2026-10-21)
Asserted repeatedly through the 2026-10-21 session and used to interpret the
opening squad (S11), transfer quality (O13) and the captain. The evidence
offered was that legacy under-predicts its top picks (ratio 0.81-0.97) while
the rebuild over-predicts (0.94-1.14), and that over-prediction is expensive
under a budget because you pay premium prices for forecasts that do not land.

**Refuted by O18** (`fpl2/run_o18.py`), which measured top-end calibration
across three signals:

| signal | top-end ratio | season total vs legacy |
|---|---|---|
| legacy | 0.81-0.97 | -- |
| GBDT baseline | 1.03-1.14 | -267 |
| Poisson GLM | **1.03-1.19 (worst)** | **-57 (best of ours)** |

Top-end calibration does not order the outcomes: the worst-calibrated signal is
the best-performing one of ours. The correlation that motivated the claim was
real but ran through only two points (legacy vs rebuild), and a third point
breaks it.

**Lesson:** two signals differing on two axes cannot tell you which axis
matters. The claim was repeated for most of a session before a third point was
measured, and it was written into the ledger as a mechanism attached to a SOLID
finding. **An explanation needs its own test, not the result it explains.**



The reversals. Each of these was stated with confidence and later overturned.

| # | Original claim | Reversal | Caught by |
|---|---|---|---|
| W1 | "FPL pays 6 points for a goalkeeper goal" | **Wrong — it pays 10.** Patch withdrawn. | external audit |
| W2 | Clean-sheet exposure has a bug | Empirically validated as **correct** (γ=0.975). Withdrawn. | re-validation |
| W3 | "xP under-predicts by −1.83 (4.5–5.0) and −1.87 (5.0+)" | **Unit error** (player-fixtures vs player-gameweeks) and the buckets were **2 players** (Haaland, Salah), p=0.072, one-season driven. Correct figure: **−0.69 at xP ≥ 3.5**. | adversarial agent |
| W4 | "The model's #1 pick averages 6.07 vs a median of 0.00" | **Rigged baseline.** vs most-owned: +0.23, **p=0.657**. The #1 pick is Haaland or Salah 75% of the time. | adversarial agent |
| W5 | "Dropping the wildcard structural gate is worth +40/season" | Reversed once F1 contamination was removed (74.0 vs 70.5). Withdrawn. | re-test |
| W6 | "The minutes model loses to a naive last-3 average" | **Refuted.** The gap was an unplayed fixture plus 60 pre-selected rows. On the only clean full-pool finished gameweek the model **wins** (11.88 vs 12.31). | adversarial agent |
| W7 | "Captain ceiling gap = −32 points over GW4–7" | **Double-counted.** The armband's marginal value is the *second* copy: gap is **16**, not 32. Two of four weeks contribute zero. Haaland was unfundable (short £6.5–7.5m on one FT). | adversarial agent |
| W8 | "A weak opening squad costs 181–299 points/season" | **Refuted — adversarial handicap** (R7). A squad built at the user's exact −9.7% deficit costs **0.0 points/season**. Plausible handicaps average −60 (range +37 to −179). | adversarial agent |
| W9 | "Decision horizon H=12 is worth +67/season" | **~85% was further leakage** in the supposedly leakage-free script (see M1). With all three defects fixed: **no horizon beats H=1**. | adversarial agent |
| W10 | "The live XI's calibration has flipped sign (+1.12/player)" | **Refuted on the full sample.** Using all finished gameweeks: bias **−0.11**, 95% CI [−1.36, +1.13], **p=0.86**. The flip was GW6 plus an unfinished GW7. | the user, by challenging n=2 |
| W11 | "Fixture concentration is costing you points" (advised 3× across two post-mortems) | **Refuted** — capping it loses on mean *and* downside in all 3 seasons (F8). | own test, belatedly run |
| W12 | "GW6 average was 55" | Final average was **58**. GW6 deficit was −28, not −25. | re-check |

---

# Part 4 — Methodological failures, in detail

The expensive ones. Each produced a wrong published number.

### M1 — Look-ahead leakage, twice, in the same study
`horizon_sweep.py` scored future gameweeks with the fold cache's own forecasts
for those weeks — forecasts built with data the manager would not have. Result:
a spurious **+196/season**.

The "corrected" `horizon_sweep_clean.py` **still leaked**, three ways:
- the opening squad was chosen on mean horizon score over gameweeks 1..H, so the
  leak *grew with H* — H=12 got the most;
- it multiplied by the current fixture's ease although `model_xp` already prices
  it (the sibling script `price_wildcard_horizon.py` fixes exactly this);
- `sched` took `opponent_short_name` "first", silently **dropping the second
  fixture of every double gameweek** (23/10/10 team-gameweeks).

**Lesson:** writing "leakage-free" in a docstring does not make it so. Diff the
information set available at decision time, explicitly, per feature.

### M2 — The noise floor was never measured until late
Only at the end did anyone perturb the signal and re-run. A **0.1%** jitter
moves a season by up to 112 points. Several "findings" across this project are
smaller than that. **Measure the noise floor first; it tells you what size of
effect is even detectable.**

### M3 — Gate-shopping
`V24_UPPER_TAIL_MIN_MAE_IMPROVEMENT`: 0.01 → −0.05 → `float('-inf')`. The layer
degrades MAE by 0.053 and ships anyway. A flag named
`V26_RELAX_UPPER_TAIL_MAE_GATE` turns out only to suppress the *warning*, not to
restore the gate. **If a layer only passes after the threshold moves, it failed.**

### M4 — Optimising on the metric being measured
"Your squad is 9.7% below optimal" compares a human-assembled squad to one
chosen by maximising the very quantity being compared, and on the 15-man xP
**sum** — which counts four bench players who score nothing. On XI+captain the
gap is 6.3%; against an *achievable* one-transfer squad, 4.9%.

### M5 — Advising on an untested intuition
Fixture concentration was flagged as a problem **three times across two
post-mortems** before anyone tested it. When tested, capping it was harmful on
every measure in every season. **Test before advising, not after.**

### M6 — Reporting an underpowered test as a negative result
The first stale-priors test had a minimum detectable effect of **0.76 pts/GW** —
36% of the baseline MAE — and 19.8% power against a 0.30 effect. It was reported
as "no effect". It was *uninformative*, which is a different thing.

### M8 — Four failed attempts to A/B one layer
Trying to answer "does the upper-tail layer change the recommendation?" took
four notebook runs (~100 min) and produced no answer. Each failure was a
different guess at a control surface nobody had read:

| # | What was changed | Why it failed |
|---|---|---|
| 1 | `V26_RELAX_UPPER_TAIL_MAE_GATE = False` (correct!) | ran the copy from `/tmp`, breaking its relative `fixes/` import. 40 errors. |
| 2 | the MAE threshold `-inf` → `0.0` | the approval is **cached** in `data/targeted_forecast_layer_v2_4_0.json`, restored from backup before the run, so nothing was re-evaluated. |
| 3 | `V24_TARGETED_FORECAST_MODE = "off"` | probably valid — but Section 12 was blocked by the (correct) freshness gate, and the executed notebook was deleted in cleanup before the forecast values were extracted. |
| 4 | — | stopped. |

**The control surface, finally read:**
- `V24_TARGETED_FORECAST_MODE` ∈ {auto, off, force} gates **application** via
  `_validation_mode_allows(mode, approved)` in cell 119.
- `V26_RELAX_UPPER_TAIL_MAE_GATE` selects the MAE threshold between
  `float('-inf')` and `0.01` — it does **not** disable the layer.
- The approval decision is **cached to disk**; changing a threshold without
  invalidating the artifact changes nothing.
- "v2.4 active components" in the output refers to **fitting**, not application.

**To do this properly:** set `V24_TARGETED_FORECAST_MODE = "off"`, run the copy
**inside the project directory**, delete or move the cached artifact first, and
**extract the live xP values before cleaning up** — do not rely on the execution
card, which can be blocked by the freshness gate for unrelated reasons.

**Lesson:** read the code that consumes a flag before changing it. Two minutes
of reading would have saved ~100 minutes of runs.

### M7 — Operational slips
- Self-matching `pgrep` monitor loops (twice) — a 46-minute phantom wait.
- Running a notebook copy from `/tmp`, breaking its relative `fixes/` import.
- `md5sum -c` verification misread under a Spanish locale (`La suma coincide`).
- Name collisions on `web_name` (R12) corrupted a captain-options table.
- Created placeholder input files mid-run, racing the experiment reading them (M11).

### M19 — The ownership "defect" was my own diagnostic leaking
*2026-10-21.* Measured on 2026-27 GW1-7, the model appeared to under-predict
widely-owned players catastrophically and monotonically:

    <5% owned    ratio 1.09 (over-rated)
    25-50%       ratio 0.59
    >50%         ratio 0.56

That motivated four new ownership features and a full A/B. **The gradient was
an artefact.** The ownership figure came from `selected_by_percent` in
bootstrap-static -- **current ownership, captured AFTER GW7** -- and was applied
to every gameweek. Managers buy players who have scored, so "highly owned" was
partly a restatement of "scored well", and the apparent under-prediction was
circular.

Re-measured on the holdout seasons using per-gameweek `selected` --
CONTEMPORANEOUS ownership, what people actually held at the time -- the defect
disappears: >50% band ratios **0.916 / 1.006 / 1.046**, and 25-50% at
0.991 / 0.982 / 0.902. The model's calibration by ownership is fine.

The features consequently failed: **-83 pts/season (1/3 seasons), spearman flat
at +0.0011.** They were fixing nothing.

**Same family as M17 and M18**, which the user caught earlier the same day:
confusing the state of the world NOW with its state at DECISION TIME. M17 was
the fixture list, M18 the panel's extent, this one an ownership snapshot.
**Lesson: a diagnostic needs the same leakage discipline as a model. The
features here passed `truncation_equivalence` cleanly -- it was the MEASUREMENT
that leaked, and nothing tests those.**

A caveat that cannot currently be resolved: Haaland at 76.8% was genuinely
well-owned before GW6, not only after, so some of the live-season effect may be
real. `live.py` does not capture contemporaneous ownership, so the live season
cannot be measured properly at all until it does.

### M19 — The ownership "defect" was my own diagnostic leaking
*2026-10-21.* Measured on 2026-27 GW1-7, the model appeared to under-predict
widely-owned players catastrophically and monotonically:

    <5% owned    ratio 1.09 (over-rated)
    25-50%       ratio 0.59
    >50%         ratio 0.56

That motivated four new ownership features and a full A/B. **The gradient was
an artefact.** The ownership figure came from `selected_by_percent` in
bootstrap-static -- **current ownership, captured AFTER GW7** -- applied to
every gameweek. Managers buy players who have scored, so "highly owned" was
partly a restatement of "scored well" and the apparent under-prediction was
circular.

Re-measured on the holdout seasons with per-gameweek `selected` --
CONTEMPORANEOUS ownership, what people actually held at the time -- the defect
disappears: >50% band ratios **0.916 / 1.006 / 1.046**, 25-50% at
0.991 / 0.982 / 0.902. The model's calibration by ownership is fine.

**Same family as M17 and M18**, both caught the same day: confusing the state
of the world NOW with its state at DECISION TIME. M17 was the fixture list,
M18 the panel's extent, this an ownership snapshot.

**Lesson: a diagnostic needs the same leakage discipline as a model.** The
features themselves passed `truncation_equivalence` cleanly at 0.0 on two cut
points -- it was the MEASUREMENT that leaked, and nothing in the test suite
looks at those.

**Unresolved:** Haaland at 76.8% was genuinely well-owned before GW6, not only
after, so part of the live-season effect may be real. `live.py` does not
capture contemporaneous ownership, so the live season cannot be measured
properly until it does (O36).

### M18 — A policy that mistook the DATA's extent for the SEASON's extent
*2026-10-21, in shipped library code.*

`chips.rolling_policy` built its gameweek universe from the panel:

    gws = sorted(grid["gameweek"].unique())
    left = len([g for g in gws if gw <= g <= hi])   # hi = 19 or 38

In a holdout season the panel holds all 38 gameweeks and this is correct. In a
LIVE run the panel stops at the current gameweek, so at GW7 the policy saw
`left = 4` against 4 unplayed first-half chips, concluded the window was
closing, and fired **all four in GW4-7**: `{4: bboost, 5: wildcard, 6: 3xc,
7: freehit}`. The live total jumped 358 -> **449** and briefly looked like the
model beating the FPL average by +33.

Fixed by separating `season = range(1, 39)` (a calendar fact) from `present`
(what the data happens to contain). After the fix the live run plays **zero**
chips at GW7 -- correct, since the GW1-19 observation window has not closed --
and the holdout result is **bit-identical** (+208 / -31 / +85, mean +87).

This is the same family as M17, which the user had caught twenty minutes
earlier: **confusing what the data contains with what the world contains.**
M17 was "the June fixture list has no doubles yet"; this was "the panel has no
gameweeks 8-38 yet". Both times the data's edge was read as the season's edge.

**It was also the first such bug in SHIPPED library code** rather than a run
script or a gate, and it would have misfired every gameweek of the real season.

### M17 — Chip policies read a fixture schedule that does not exist yet
*2026-10-21, caught by the user, not by me.*

Policies A (calendar), C (learned) and D (assignment) chose chip gameweeks by
scanning season-long counts of DOUBLE and BLANK gameweeks. **A June fixture
list contains neither.** Every double and blank arises later from cup
progression, European conflicts and postponements, and FPL confirms them only
~2-4 gameweeks ahead. Measured: doubles occur in just **3-10 gameweeks a
season**, first appearing at GW19 / GW7 / GW24 / GW26.

I wrote "the published fixture list, known in advance" in those docstrings and
then computed from the REALISED schedule. That is M1's lesson verbatim --
writing leakage-free in a docstring does not make it so -- and it is the second
leak of the session after M14.

**What makes it worse: the leak produced the conclusion.** S24 claimed chip
timing lives in the fixture list rather than the forecast, and the evidence was
three fixture-reading policies beating one forecast-reading policy. The
comparison was rigged toward exactly what it concluded.

**The twist:** removing the leak IMPROVED the result. An honest rolling policy
(E, 4-gameweek horizon) scores **+87/season against the leaky planner's +69**.
Committing in June to "bench boost in GW34" cannot know the bench will be
injured; adapting weekly to the squad's actual state is worth more than knowing
which gameweek is busiest league-wide.

**Lesson: when a policy "plans ahead", check what it is allowed to know at the
moment it plans.** A fixture list, a price, an ownership figure and a forecast
all have different knowledge horizons, and a season-long planner silently
assumes all of them are known at gameweek 1.

### M16 — The wildcard was optimised for a single gameweek
*2026-10-21.* The first chip implementation rebuilt the wildcard squad to
maximise the CURRENT gameweek only:

    pool = week[week["fixtures"] > 0]          # one gameweek
    optimise.optimise_squad(pool.groupby(...).agg(signal="mean"), ...)

A wildcard sets up the next stretch of a season, so it must be optimised over a
forward horizon -- which `_opening_squad` already does, five gameweeks ahead. I
wrote the chip without reusing that construction.

Cost: the chip tore up a working squad for one week's fixtures and the damage
persisted. 2024-25 lost **203 points**; across three seasons the calendar
policy averaged **-34/season**, i.e. playing the chips was worse than not
having them. With the horizon fixed the same policy averages **+47**.

Free hit is the opposite case and was already right: it reverts after one week,
so optimising it on the current gameweek alone is correct. **Lesson: when a new
decision resembles one the codebase already makes, reuse that construction
rather than re-deriving it -- the difference between the two here was 81
points/season and it looked like a finding about chips.**

### M15 — Four gate-implementation bugs in one session
*2026-10-21.* Every one printed a verdict that did not follow from the data:

1. **O20** -- `self_pooled` has no 2023-24 value, so a 2-season mean was
   compared against a 3-season one. Printed a spurious **PASS**.
2. **O17** -- the declared clause "wins 3/3 on both top-20 and captain-added"
   was implemented as a comparison of season MEANS, so the per-season part was
   never evaluated. Printed a **PASS** that a completed gate later downgraded.
3. **F19** -- bucket membership moves with the treatment (top bucket n 2278 ->
   628), so the ratio was computed over a different population per arm. See R29.
4. **O28** -- the control was PERFECT (all 15 untreated gameweeks identical,
   mean 0.00, se 0.00), giving t = 0/0 = nan. `abs(nan) < 2` is False, so a
   zero-variance control was reported as a **FAIL**.

Three of the four flattered a result; the fourth buried one. The common thread
is that each gate was written to handle the expected case and met an edge: a
missing fold, an unimplemented clause, a shifting population, a degenerate
variance. **R22 already said assume every population can be empty.** The gate
code needs the same scepticism as the model code -- it is not scaffolding, it
is the instrument that decides what gets believed.

### M14 — A real leak, shipping in production feature code
*Found 2026-10-21 by running the test suite after an unrelated change.*

`history_at_current_club_r5` / `_r10` compared each row's history against
`s.iloc[-1]` -- the player's LAST team in the whole series, i.e. the club he
ENDS UP at. At gameweek 10 the feature read a transfer that might not happen
until gameweek 25. `test_no_feature_reads_the_future` flagged it at max abs
diff **1.0**.

Two things make it worth recording beyond the fix:

**The correct expression was already there.** One line above, `same` computed
the non-leaky version and was never used. The bug and its fix sat adjacent for
however many sessions.

**A rolling window cannot express the intended quantity.** "Share of my last w
appearances at the club I am at NOW" has a per-row reference, so it needs an
explicit loop (`_history_at_club`). The leaky version is what you get when you
reach for `.rolling()` and need a scalar to compare against.

**Scope.** These are 2 of 100 features in `features.py`, so every `model.py`
result carries them -- G1's -290, F17's ceiling A/B, the G8/G9 external-prior
arms. All of those were FAILs, and removing a leak that inflates performance
can only make a failing model look worse, so **no verdict flips**. But the
exact numbers are contaminated and should be re-run before being quoted again.
S10 and S11 are NOT affected: `simple.py` never touches `features.py`, and
legacy has its own pipeline. If anything the leak flattered the GBM, so S10's
gap is wider than measured.

**The test suite earned its keep.** `test_the_leakage_test_can_actually_fail`
injects a `shift(-1)` feature and asserts it is caught -- that negative control
had only ever been theoretical. It has now caught a real one. 57/57 pass after
the fix.

### M13 — The same bad gate, twice in one day
*2026-10-21.* At 09:00 the G9 spearman gate read "must not fall" and failed on
a move of **0.0004**. The lesson was written up as M9 and R24 the same morning.

At 15:00 the ceiling-feature gate read "spearman must not fall in any season"
and failed on **-0.0006 and -0.0004**, while the one season that moved
meaningfully went **+0.0053** -- net positive, recorded as a FAIL.

Writing the rule did not prevent the repeat, because the rule was phrased about
the NOISE FLOOR and this was a different failure: a **strict inequality on a
stochastic quantity**. Any gate of the form "must not fall" fails roughly half
the time under pure noise, whatever the floor is.

**Rule: a gate on a noisy statistic must name a THRESHOLD, never a direction.**
"must not fall by more than X" where X is that statistic's own measured spread.
See R27.

### M12 — Audit: which rejections were uninformative rather than refuted
*2026-10-21, prompted by "is it possible we discarded things we should not
have?" -- after M9 showed a gate written 25x below the noise floor.*

The question is **what metric decided each rejection**, because R1's ~150-point
floor governs season totals and does NOT govern spearman, MAE, or dose-response
patterns, which are far tighter.

**Sound rejections — robust by design, not by luck:**
- F5 (form blend): worse at *every* weight in *every* season -- dose-response.
- F10 (horizon): H=2-10 *all* worse -- dose-response over 9 values.
- F4 (training window): *monotonic* in window length.
- F8 (fixture cap): loses on mean AND p10, 3/3 seasons, consistent sign.
- F11 (stale priors): a *measured* null, bounded <0.15 pts/GW at 5x precision.
- F2 / F6 / F7: judged on spearman over thousands of rows, 0/3 and negative in
  all three. Spearman is far more precise than a season total.

**Uninformative — reported as refuted, but the test could not have detected a
real effect:**
- **F3** (value-aware tiebreak): +7.3 / -0.7 season points, i.e. 3-5% of the
  noise floor. Nothing was measured.
- **F9** (variance-adjusted captain): +0.66/-1.45/-0.03 and +0.24/-0.55/-0.34
  **per gameweek**. The sign flips across seasons with no consistent direction,
  and no noise floor was ever measured for armband points specifically, so R1's
  150 cannot be applied directly -- but a sign-flipping result with no measured
  floor is exactly the M6 pattern.

**Magnitude never recorded, cannot be audited:** F12, F13, F14.

**The distinction that matters.** These rejections were correct as *shipping
decisions*: a rule that wins one season and loses another is not reliably
better and should not ship. They are NOT evidence that the avenue is dead.
"Not reliably better by an underpowered test" is not "no effect."

**The structural problem.** If a season total moves 112-125 points under
information-free jitter, then almost no realistic model improvement is
detectable by comparing season totals over 3-4 seasons. The project has been
running a gate most true effects would fail. Future decision-metric work needs
variance reduction -- paired designs holding the opening squad and draws fixed,
per-player paired tests, or metrics with better noise properties -- not more
seasons of the same comparison.

### M9 — A gate whose thresholds sat below the noise floor
*2026-10-21.* The G9 best-XI gate read: improve in >=3 of 4 seasons, **lose no
more than 5 points in any season**. R1 -- the first standing rule, measured
twice by independent implementations -- says a 0.1% information-free jitter
moves a single season by **112-125 points**.

So the fail threshold was ~25x smaller than the noise, and the deltas judged
against it (0, +43, -9, +39) were all noise. The verdict was uninformative in
BOTH directions: the FAIL meant nothing, and a PASS would have meant nothing.

The error was not the arithmetic, it was not reading our own Part 0 before
writing the gate. **Lesson: look up the noise floor and state the threshold as
a multiple of it. See R24.**

### M10 — A circular tier definition
*2026-10-21.* To ask "does the model mis-rate players at weak clubs?", clubs
were ranked by **realised GW1-6 points** and forecast-vs-realised compared
within each tier. This produced a clean monotonic story -- top6 0.814,
mid 1.066, bottom 1.154 -- which was reported before the flaw was spotted.

It is mechanical. A club enters the top tier *by having scored*, so its realised
points exceed forecast by construction; the bottom tier is the mirror. Re-cut
with tiers set from the PRIOR season the pattern collapses to non-monotonic
(0.983 / 0.884 / 1.177 / 1.023), and only one cell survives as a real finding
(O10).

What did survive untouched was the *within-tier* comparison, because both groups
face the identical artifact and it cancels -- which is why S9 stands. **Lesson:
a grouping variable must not be derived from the outcome being measured. If it
must be, only within-group contrasts are interpretable.**

### M11 — Mutating a running experiment's inputs
*2026-10-21.* Empty placeholder CSVs were created in `data/external_manual/`
while a two-arm run was executing. `load_manual` reads that directory lazily,
once per season, so arm 2 saw a dataset changing underneath it: the 2022-23
table had landed, 2023-24 and 2024-25 had not. The run reported a configuration
that will never exist again, and its numbers were discarded.

It happened twice in one session -- first by creating empty placeholders, then
again when the real tables were pasted during the following run. Both times the
files looked like inert fixtures.

**Fix applied:** `md5sum` the inputs before launch, `md5sum -c` after, and
report the verification alongside the result. Any run without that check on
file-backed inputs is not reproducible. See R25.

---

# Part 2b — Gates declared BEFORE the run (rebuild)

Declared in advance, timestamped, and judged as written. A gate edited after
seeing the result is how `V24_UPPER_TAIL_MIN_MAE_IMPROVEMENT` reached -inf.

### G3 — winsorise the per-90 rate targets
*Declared 2026-10-20, before the run.*

**Diagnosis:** a player with 20 minutes and one assist trains the model on a
target of 4.5 assists/90. These are small-sample artifacts, not rates, and they
stretch the upper tail: predicted max 1.003 assists/90 (legacy 0.289) and a
single-gameweek xP of **11.02** (legacy 5.04). The captain is `argmax(xP)`, so
it samples that corrupted tail every week -- and the captain is ~85% of the
within-squad gap.

**Change:** winsorise each per-90 training target at the 99th percentile of the
same quantity computed among players with >=60 minutes, where the rate is
actually measurable. Nothing else changes.

**PASS requires, in order:**
1. **Component gate:** captain-added points improve in **all three** holdout
   seasons on a frozen shared squad (the decomposition above: 242/234/169 for
   the new signal). If it fails here it does not reach G1.
2. **Then G1 unchanged:** beat legacy in all three seasons, mean margin > +148.

**Declared in advance:** the winsorising quantile is 0.99 and the minutes
threshold for computing it is 60. If the idea only works after tuning those,
that is a FAIL.

**RESULT — FAIL on its own mechanism, before any score, 2026-10-20.**

| | assists/90 max | xP max |
|---|---:|---:|
| before | 1.003 | 11.02 |
| after winsorising targets | 0.745 - **1.179** | 9.42 - **11.52** |

The tail did not come down; 2024-25 got worse. Two reasons, both my error:

1. **The cap was computed from SINGLE-MATCH rates**, where the 99th percentile
   for goals is **2.000** (one player, two goals, 90 minutes). That is a haul,
   not a rate, so the cap was effectively no cap at all.
2. **Capping targets does not cap predictions.** Poisson-loss boosting outputs
   `exp(raw)`, which can exceed every observed target. I constrained the input
   and left the output unbounded.

**The honest ceiling is the SUSTAINED rate** -- aggregated over a whole
player-season, where a rate is actually a rate:

| | single-match q99 | sustained q99 | legacy's max prediction |
|---|---:|---:|---:|
| goals/90 | 2.000 | **0.793** | **0.781** |
| assists/90 | 1.429 | **0.653** | 0.289 |

Legacy's maximum prediction sits essentially on the sustained ceiling. That is
the behaviour to reproduce.

### G6 — smooth target + robust conversion + sustained-rate ceiling
*Declared 2026-10-20, before the run. Combines G4 (right target) with G3b
(bounded output), which were complementary, not alternatives.*

**What G4 alone got wrong.** Assists tail fell (1.0 -> 0.58-0.61) but **xP max
ROSE to 12.4-12.5** (target well below 11; legacy 5.04). Two causes:

1. **Conversion factors on near-zero denominators.** Measured per position:
   GK assists/xA **4.533**, FWD **2.423**. Predicting a smooth xA and then
   multiplying forwards by 2.4 re-injects the dispersion the smooth target
   removed. Those ratios are unreliable because xA is tiny for those positions.
2. **Changing the target does not bound the output.** Poisson-loss boosting
   extrapolates beyond anything it trained on -- goals/90 max 1.11 against a
   sustained ceiling of 0.793. This is the same mechanism that defeated G3.

**Three changes:**
1. targets stay xG/90 and xA/90 (G4, kept);
2. conversion factors **shrunk toward the pooled ratio** by expected-volume:
   `ratio_pos = (events_pos + K*pooled) / (expected_pos + K)` with **K = 50**
   expected-goal units, so a position with little xA inherits the pooled value;
3. predictions **clipped at the sustained ceiling** -- the 99th percentile of
   per-player-season rates, applied after conversion, per position.

**PASS requires, in order:**
1. **Mechanism:** goals/90 max <= ~0.85, assists/90 max <= ~0.50, **xP max
   below 8** (legacy 5.04, current 12.5).
2. **Component gate:** captain-added points improve in all three seasons
   (baseline 242 / 234 / 169).
3. **Then G1 unchanged.**

**Fixed in advance:** K = 50, ceiling quantile 0.99, aggregation per
player-season. No tuning to rescue it.

**RESULT — FAIL on mechanism, 2026-10-20.**

| gate | required | got |
|---|---|---|
| goals/90 max | <= 0.85 | **0.98 - 1.11** |
| assists/90 max | <= 0.50 | 0.48 - **0.53** |
| xP max | **< 8** | **9.58 - 12.52** |

The conversion shrinkage worked (GK xA factor 4.533 -> 1.781; assists tail
0.58/0.61/0.52 -> 0.48/0.53/0.52). **The ceiling did nothing** -- goals/90 max
was unchanged to three decimals (1.114->1.110, 1.027->1.029, 0.983->0.982).

Cause: the cap never fired. "Sustained" rates were aggregated per player-season
**without requiring meaningful minutes**, so cameo seasons inflated the 99th
percentile. MID assists ceiling 1.121 against predictions of 0.53; FWD goals
ceiling 1.134 against 1.03.

| ceiling | no minutes filter | >=900 min |
|---|---:|---:|
| MID assists/90 | 1.121 | **0.634** |
| FWD assists/90 | 0.917 | **0.479** |
| MID goals/90 | 0.796 | **0.642** |
| DEF goals/90 | 0.343 | **0.168** |

### G10 — the deliberately simple model (S10, S11)
*Declared 2026-10-21, before the run. Judged on the UNMODIFIED G1 gate.*

**Why:** the rebuilt model loses G1 by ~290/season and the diagnosis was top-end
OVER-prediction (at xp>=5 the rebuild runs 1.07-1.14, legacy 0.83-0.93). The
rebuild's tail-inflating machinery -- sustained-rate ceilings, shrunk
conversion, hierarchical minutes, 120 features -- was the suspect, and G3, G3b
and G6 were all prior attempts to tame that same tail. This is the control that
line of work never had.

**Build** (`fpl2/fpl2/simple.py`, no training step, 9 seconds): lagged rolling
mean for minutes; lagged xG90/xA90 with no ceiling and no conversion; opponent
strength as FOUR TIERS from prior-season goal difference with multiplicative
factors; clean sheet `exp(-lambda)`; `scoring.expected_points` to compose.

**Tier factors, fitted on prior seasons only** -- leakiness `att[k]` 1.222 ->
0.744 and danger `atk[k]` 0.736 -> 1.343 across tiers 1-4, both monotone. Note
`att` and `atk` are DIFFERENT quantities: how many goals a tier leaks says
nothing about how many it scores, and an early version conflated them by using
`1/att` for the concession term.

**RESULT — FAIL, and far more interesting than the verdict.**

| season | simple | legacy | margin |
|---|---:|---:|---:|
| 2023-24 | 2,109 | 2,256 | -147 |
| 2024-25 | 1,973 | 2,459 | -486 |
| 2025-26 | 1,794 | 2,072 | -278 |

0/3, mean **-304** against a required +148. But spearman is 0.692 / 0.696 /
0.721 against legacy's 0.684 / 0.705 / 0.720 and the 120-feature GBM's 0.668 /
0.696 / 0.711 -- **the no-training model ranks better than the GBM in two of
three seasons and ties legacy.** See S10.

**Decomposition (`run_decompose.py`):** sharing legacy's opening 15 moves the
margin -304 -> -156. A perfect-HINDSIGHT opening squad scores -151 and legacy's
real one -156, so legacy sits at the attainable bound. See S11.

An arm that rescaled our xp to legacy's spread returned IDENTICAL totals, and
that arm was **mis-designed, not a null**: every selection in the simulation is
a fixed-size optimisation (15 squad, 11 XI, 1 captain), and an affine transform
is invariant for those. Only `min_gain` sees scale, and the greedy rule's best
weekly gain is usually well clear of 0.30. Testing that hypothesis needs a
min_gain sweep, not a rescale.

**Shrinkage (`run_shrink_sweep.py`), k in 0..80:** opening-15 season points rise
1858 -> ~1950 against legacy's 2136 -- the mechanism predicted by the 2025-26
squad inspection (we put 14.5 into Salah for 123 points on an unregressed
2024-25 rate; legacy never buys the 14.5 asset and its opening 15 was worth
2184 to our 1683). Still 0/3 at every k, and the entire margin column spans 111
points against a 148 floor, so **k cannot be selected from it**. k=40/80 give
BETTER squads but WORSE seasons, since heavy shrinkage flattens in-season
discrimination for the remaining 33 gameweeks. k=10 kept on that reasoning,
recorded as mechanism-confirmed, magnitude-unmeasurable.

---

### G9 — hand-exported Championship priors (F16)
*Declared 2026-10-21, before each run.*

**Diagnosis:** G8's external priors reach the big-5 only, so a promoted club's
entire squad arrives with no evidence at all. In 2026-27 GW1-7 the new-to-PL
group is 107 players and 1218 points (19.0% of the season); Coventry, Hull and
Ipswich alone hold 466 of those points.

**Blocker and how it was resolved:** FBref sits behind Cloudflare bot
management. The chromedriver/Chrome version-mismatch diagnosis recorded on
2026-10-20 was WRONG -- driver 153.0.8010.52 matches Chrome exactly and renders
every other site. The page returns the challenge interstitial. No evasion
tooling was used; the four season tables were exported by hand from a normal
browser session into `data/external_manual/` and parsed by
`external.load_manual`.

**Measured in advance:** FBref publishes **no xG/npxG/xAG for the Championship
in any of the four seasons**. The prior is minutes, matches, goals, assists --
strictly weaker than the big-5 priors the model trains on (O9).

**Instrument 1 — unconstrained best-legal-XI points.**
Gate: improve in >=3 of 4 seasons; lose no more than 5 pts in any.
Result: +0.0 / +43 / -9 / +39 -> **2/4, FAIL.**
This gate was invalid as written -- every threshold sat below the noise floor
(M9) -- and the instrument has near-zero power besides: it picks from the whole
league with no budget, so Championship arrivals are never in the pool. 2023-24
moved by *exactly* 0.0 while 91 players gained priors.

**Instrument 2 — budget-constrained squad (100.0, 15 players, 1 FT no hits),
with a negative control.** Three arms: A baseline, B manual priors, C manual
priors SHUFFLED between the players who hold them (same players, same value
distribution, correspondence destroyed).
Gate: B beats A in >=3/4, AND B beats C in >=3/4, AND aggregate B-A > 2x C-A.

| season | A | B | C | B-A | C-A |
|---|---|---|---|---|---|
| 2023-24 | 1717 | 1717 | 1717 | +0 | +0 |
| 2024-25 | 2059 | 2086 | 2042 | +27 | -17 |
| 2025-26 | 1869 | 2004 | 1818 | **+135** | -51 |
| 2026-27 | 361 | 392 | **401** | +31 | **+40** |

B beats A **3/4, +193 aggregate** -- a clean pass against the baseline alone,
and what would have been reported without a control. B beats C only **2/4**,
and in the live season -- three promoted squads, where the effect should be
strongest -- the **shuffled control outscored the real priors**. Strip 2025-26
and B-A falls from +193 to +58 across three seasons, one an exact tie.

**VERDICT: FAIL.** Not from low power: low power explains a null, it does not
explain a shuffled control winning. See R26.

**What the run established anyway:** S9, and that the calibration gain is real
and lands where predicted (Championship arrivals 0.723 -> 0.776, +19% of their
gap closed) while the pooled figure moved only 0.847 -> 0.856 because 78 of 107
newcomers are unmatchable from a Championship table.

**Matching note:** surname+initial was replaced by **surname+club** for this
source. It had matched Hull's Nobel Mendy to Watford's *Nampalys* Mendy while
rejecting Hull's Mohamed Belloumi, who is FBref's *Bachir* Belloumi at the same
club. A surname appearing twice at the same club is dropped, not guessed.

---

### G8 — external priors for players arriving from other leagues
*Declared 2026-10-20, before the run.*

**Target:** new arrivals are **19.2% of points scored** and the model rates
them at **0.834** of their level, consistently under-rated in GW1-6 across
every season (0.977 / 0.972 / 0.929 / 0.834) and recovering only as
within-season data accrues. Their spearman is FINE (0.645, above established
players' 0.608) -- the ordering is right and the level is too low, so the
optimiser never buys them.

**Change:** per-90 priors from the player's previous league (Understat big-5):
`ext_xg90`, `ext_xa90`, `ext_shots90`, `ext_kp90`, `ext_min_per_match`,
`ext_minutes`, `ext_matches`, plus an `ext_available` flag. Two sources -- the
prior season for summer arrivals, and the same season in the other league for
**January arrivals**, whose foreign season is truncated at the transfer and so
is genuinely in the past.

**Known coverage limit, measured in advance:** soccerdata reaches the big-5
only. 47 of 188 new arrivals match (25% by headcount) but those 47 carry
**441 of 1,062 new-arrival points (41.5%)**. Championship, Eredivisie and
Primeira Liga arrivals -- Belloumi, Tzolakis, Ajayi, Rudoni -- stay invisible.
So the realistic ceiling for this layer is roughly **8% of the total points
pool**, not all of the 19.2%.

**PASS requires, in order:**
1. **Mechanism:** the NEW-to-PL GW1-6 ratio moves materially toward 1.0 from
   0.834, without degrading the established-player ratio (0.989).
2. **Component gate:** captain-added points improve in all three holdout
   seasons.
3. **Then G1 unchanged.**

**Stated in advance:** with ~42% points coverage, a full correction is not
achievable. A partial move is the expected outcome, and a partial move is still
a FAIL against the gate as written.

**RESULT — external priors WORK; mover flags REJECTED. Gate FAILS. 2026-10-20.**

New-to-PL ratio, GW1-6:

| season | before | after |
|---|---:|---:|
| 2023-24 | 0.977 | 0.980 (no priors in that fold) |
| 2024-25 | 0.972 | **1.000** |
| 2025-26 | 0.929 | **0.952** |
| 2026-27 | 0.834 | 0.847 |

Mover flags: spearman unchanged (0.454/0.465/0.622/0.525 ->
0.446/0.473/0.610/0.527); calibration worse in 2024-25 (1.075 -> 1.228).

The gate fails on 2026-27 (0.834 -> 0.847, not material). The cause is
**coverage, not the idea** -- 58% of that season's new-arrival points belong to
Championship arrivals soccerdata cannot reach.

**Kept:** external priors. **Dropped:** mover flags -- a flag that IDENTIFIES a
group is not a CORRECTION for its bias, and four features on ~60 players a
season is too thin for the model to learn the right sign from.

### G7 — coverage mask on uncollected expected-stats
*Declared 2026-10-20, before the run.*

**Defect, measured:** in 2022-23, **gameweeks 1-32 have 100% zero xG** among
players with >=60 minutes. The data was not collected. From GW33 the season
looks normal (44-51% zero, matching 2023-26). xA and xGC show the same break
(47% vs 21% zero; 36% vs 0%).

Those are missing values being read as "this player generated no threat". Any
model trained on them learns that a striker playing 90 minutes has zero xG.
This is the same defect the previous project found and fixed with
`V26_APPLY_COVERAGE_MASK`, which **passed its gate there** (ledger F2).

**Change:** for each (season, gameweek), if more than 95% of rows with >=60
minutes have xG == 0, set the expected-stat columns to NaN for that gameweek.
Detected from the data, not hardcoded to 2022-23, so it also catches any future
collection gap.

**Why this is not gate-shopping:** it corrects a known-bad INPUT with an
independently-validated remedy. G6b stays recorded as a FAIL. The gate
thresholds are unchanged.

**PASS requires:**
1. 2023-24 captain-added recovers toward its pre-xG baseline (242) rather than
   the degraded 169;
2. then G1 unchanged -- all three seasons, mean margin > +148.

**Stated in advance:** this cannot fix 2023-24 entirely. That fold trains only
on 2022-23, and masking removes 32 of its 38 gameweeks of expected-stats, so it
will train on very little. A partial recovery is the realistic outcome.

### G6b — same, with a 900-minute floor on the ceiling population
*Declared 2026-10-20, before the run.* Identical to G6 except a player-season
must contain **>=900 minutes** (ten full matches) to count toward the ceiling.
Same mechanism thresholds, same component gate, same G1. No other change.


**Known, stated in advance:** the 2023-24 fold trains only on corrupted
2022-23 xG (goals/xG 1.446, xGC mean 0.301, xGC scale 1.495 -- three
independent symptoms). It may fail for that reason. That is NOT grounds for
excluding the fold; the remedy is a coverage mask on the input, which is a
separate change with its own gate.

### G4 — predict xG/xA instead of goals/assists
*Declared 2026-10-20, before the run. Supersedes G3/G3b, which treated the
symptom (a long tail) rather than the cause (a spiky target).*

**Why.** The model predicts goals and assists directly. Those are low-count
spiky events; xG and xA are the smooth underlying quantities. Measured on
players with >=60 minutes:

| | sd/mean | sustained q99 | max |
|---|---:|---:|---:|
| goals/90 | 3.11 | 0.793 | 2.857 |
| **xG/90** | **2.09** | **0.639** | **1.070** |
| assists/90 | 3.18 | 0.653 | 2.250 |
| **xA/90** | **1.80** | **0.315** | **0.507** |

xG/xA are both **less dispersed** AND **more predictive** of future returns:

| trailing 5gw -> next gameweek | corr |
|---|---:|
| goals -> goals | 0.2405 |
| **xG -> goals** | **0.2625** |
| assists -> assists | 0.1224 |
| **xA -> assists** | **0.1628** |

And it explains the legacy model's well-behaved tail exactly: legacy predicts
`predicted_xg_per90` / `predicted_xa_per90`, and its maximum xA prediction
(0.289) sits on the sustained xA ceiling (0.315). Predicting assists directly
gives a ceiling of 0.653 -- the 2x gap in our maxima.

**Change:** targets become xG/90 and xA/90; predictions are converted back with
per-position factors fitted on the training seasons.

Conversion factors measured: goals/xG **1.00**, assists/xA **1.39**, both
stable across 2023-24/24-25/25-26. (2022-23 reads 1.446 / 2.115 -- an
independent confirmation of the known fabricated-xG problem in that season,
ledger F2.)

**PASS requires, in order:**
1. **Mechanism:** predicted assists/90 max falls to roughly the sustained xA
   ceiling scaled by the conversion factor (~0.44), and xP max drops materially
   from ~11.
2. **Component gate:** captain-added points improve in **all three** seasons
   (baseline 242 / 234 / 169).
3. **Then G1 unchanged.**

**Stated in advance:** the 2023-24 fold trains only on 2022-23, whose
conversion factor is corrupted. That fold may suffer for a data reason. It is
NOT grounds for excluding it after the fact.

### G3b — cap PREDICTIONS at the sustained-rate ceiling
*Declared 2026-10-20, before the run.*

**Change:** compute per-position ceilings as the 99th percentile of per-
player-season aggregated per-90 rates (training seasons only), and clip model
PREDICTIONS at them. Targets are left alone.

**PASS requires, in order:**
1. **Mechanism check:** predicted `assists_per90` max must fall below the
   sustained ceiling, and xP max must drop materially from ~11.
2. **Component gate:** captain-added points improve in **all three** seasons
   (baseline 242 / 234 / 169).
3. **Then G1 unchanged.**

**Declared in advance:** quantile 0.99, aggregation per player-season. No
tuning to rescue it.


### G2 — per-player reliability correction
*Declared 2026-10-20, before the run.*

**Claim:** scaling each player's xP by a shrunk ratio of his realised to
predicted points -- estimated from honest out-of-sample history -- improves the
forecast where it is specifically wrong, without flattening everyone (which
`shrink.py` did, and was rejected for).

**PASS requires, in order:**
1. **Component gate first.** Mean realised points of the top-20 must improve
   in **all three** holdout seasons versus the unadjusted signal. This is the
   metric the optimiser consumes (R16). If it fails here it does not reach G1.
2. **Then G1 unchanged:** beat legacy in all three seasons with a mean margin
   above +148.

**Declared in advance:** `alpha` (the shrink-toward-1 constant) and the clip
range are fixed at 20.0 and [0.60, 1.40] before seeing any result. If the idea
only works after tuning these, that is a FAIL, not a win.

**RESULT — FAIL on the component gate, 2026-10-20. Did not reach G1.**

| season | top-20 base | top-20 adjusted | delta |
|---|---:|---:|---:|
| 2023-24 | 4.229 | 4.100 | **-0.129** |
| 2024-25 | 4.630 | 4.600 | **-0.030** |
| 2025-26 | 4.312 | 4.280 | **-0.032** |

0/3. `alpha` was NOT tuned to rescue it.

A structural worry was stated in advance: 2023-24 has no honest prior season,
so it could have failed for that reason alone. **It did not.** Both seasons
that DID have honest out-of-sample prior residuals (2024-25, 2025-26) also got
worse. The idea is rejected on its merits, not on a technicality.

**NOTE ADDED O69 (2026-12-11): that last paragraph no longer reproduces.**
The features this gate consumed came from `fpl2_features.pkl`, which nothing
in the repo produced and which /tmp has since cleared. Re-run on features
rebuilt from `features.build_cached`:

| season | recorded 2026-10-20 | O69 rebuild |
|---|---:|---:|
| 2023-24 | -0.129 | 0.000 |
| 2024-25 | **-0.030** | **+0.064** |
| 2025-26 | **-0.032** | **+0.028** |

**The verdict is unchanged -- 2/3 is still a FAIL, the gate needs 3/3, and
`alpha` was not tuned.** But the sign flipped on BOTH seasons that have
honest priors, which is precisely the evidence the "rejected on its merits"
sentence rests on. On the rebuilt features the correction HELPS where it has
evidence to work with, and 2023-24 -- the season that cannot have an honest
prior -- is now the only one that fails, which is the technicality the
original note was written to rule out.

The base figures differ too (4.229/4.630/4.312 recorded vs
4.593/4.843/4.295 rebuilt), so the two runs did not see the same features.
**Which is correct is unknown and may be unknowable**: the artefact behind the
recorded run is gone. Do not treat either reasoning as settled until O70.
The REJECTION stands either way; only the stated reason for it is in doubt.

**WHY it failed — per-player over-prediction does not persist.** 528 players
with >=10 appearances in both 2024-25 and 2025-26, honest out-of-sample ratios
(actual/predicted) in each:

correlation across seasons: pearson **0.132**, spearman 0.135 (p=0.002)

| previous-season quartile | next-season ratio |
|---|---:|
| Q1 most OVER-predicted | **0.9421** |
| Q2 | 0.9504 |
| Q3 | 0.9446 |
| Q4 most UNDER-predicted | 1.0152 |

Significant but worth **1.7% of variance**, and **entirely asymmetric**: Q1-Q3
are flat to three decimals. All the signal is in the under-predicted tail.

**Over-prediction carries no information about next season.** A player the
model over-rated is no more likely to be over-rated again than an average
player -- which is precisely the correction the Salah case required. This
closes the whole family of approaches built on past per-player residuals, not
just this implementation.

### G1 — the rebuilt component model vs the legacy signal
*Declared 2026-10-20, before any comparison was run.*

**Claim to be tested:** the rebuilt component model (`fpl2`) produces a better
decision signal than the old pipeline's cached `expected_points`.

**Decision metric:** season total from `fpl2.simulate.simulate_season` under
real constraints (GBP 100m, 2/5/5/3, max 3 per club, one free transfer, no
hits), decisions on the signal, points on realised.

**PASS requires BOTH:**
1. the new signal beats legacy in **all three** holdout seasons, and
2. the **mean** margin exceeds **+148 points**, the measured noise floor
   (`fpl2/run_noise_floor.py`, 3 sd of the cross-season mean at 1% jitter).

**Anything else is a FAIL**, including a win in two seasons, and including a
three-season win whose mean margin is under 148. A fail is recorded here and
the legacy signal stays.

**Known complication, stated in advance:** the 2023-24 holdout trains on a
single prior season and its rate calibration is poor (goals ratio 0.433 vs
1.009 for 2025-26). This is a property of the data, not the model, and it
applies to the legacy signal equally — so it is NOT grounds for excluding that
fold after the fact.

**Secondary metrics, reported but NOT gated:** spearman, calibration ratio,
per-position bias.

**RESULT — FAIL, 2026-10-20.** Run with the gate exactly as declared.

| season | new | legacy | margin |
|---|---:|---:|---:|
| 2023-24 | 1,944 | 2,226 | **-282** |
| 2024-25 | 1,775 | 2,359 | **-584** |
| 2025-26 | 1,849 | 2,061 | **-212** |

0/3 seasons won, mean margin **-359** against a required **+148**. The loss is
roughly 2.4x the noise floor, so it is real rather than a reshuffle. **The
legacy signal stays in place. The gate was not adjusted.**

Diagnosis so far:
- the composed xP **under-predicts by ~10%** overall (ratios 0.880 / 0.899 / 0.905)
- almost all of it is **defenders**: 2025-26 per-position ratio DEF **0.757** vs
  FWD 0.972, GK 1.078, MID 0.973
- cause is a **data gap, not a model choice**: `tackles`, `recoveries` and
  `clearances_blocks_interceptions` are NaN in every season before 2025-26, so
  the defensive-contribution bonus (worth 1,443 x 2 = 2,886 points in 2025-26)
  cannot be learned from history. The formula itself is confirmed exactly --
  DEF = CBIT, MID/FWD = CBIRT, 100% match where the data exists.
- ranking is comparable (spearman 0.674 / 0.661 / 0.709 vs legacy 0.701), so the
  gap is driven by **calibration distorting squad selection**, not by worse
  ordering

The data gap applies to the legacy signal equally, so it does not excuse the
result -- but it does mean the DEF correction is the first thing to try.

**RE-RUN after fixing the defender gap — still FAIL, 2026-10-20.**

The defensive-contribution component was moved to within-season fitting
(expanding window, week k predicted from weeks < k). Calibration improved a
lot: overall ratio 0.905 -> **1.010**, DEF 0.757 -> **0.969**, all four
positions now within 8% of true. The gate was NOT changed.

| season | new | legacy | margin |
|---|---:|---:|---:|
| 2023-24 | 1,944 | 2,226 | -282 |
| 2024-25 | 1,775 | 2,359 | -584 |
| 2025-26 | 1,887 | 2,061 | **-174** (was -212) |

Mean -347. **Calibration was not the binding problem.**

**The real cause — top-end ranking.** Overall spearman is a dead heat
(0.704 vs 0.701) because 29,000 rows are dominated by players who score near
zero. Selection only cares about the top, and there the gap is large:

| top-k | new | legacy | gap |
|---:|---:|---:|---:|
| 5 | 4.663 | 5.095 | -0.432 |
| 20 | 4.113 | 4.696 | **-0.583** |
| 50 | 3.951 | 4.259 | -0.308 |
| 200 | 3.139 | 3.227 | -0.089 |

20 of the top 50 differ each gameweek. Players picked **only by the new model**
were predicted 3.99 and scored **3.37**; players picked **only by legacy** were
predicted 3.65 and scored **4.14**.

Composition of each top-50: new **DEF 8.2 / MID 29.6 / GK 5.0**, legacy
**DEF 15.1 / MID 24.6 / GK 2.8**.

Two named causes, both in hastily-built components:
1. **Saves are over-predicted** (ratio 1.134-1.187), inflating goalkeepers --
   five of them reach the new model's top 50 against legacy's 2.8.
2. **The clean-sheet model barely discriminates** (AUC 0.593-0.608), so good
   defenders never separate from bad ones and the top 50 under-weights them.

**Lesson (R16 candidate):** overall rank correlation is nearly useless as a
model-selection metric here. Judge the top-k realised points instead -- it is
what the optimiser consumes.

**THIRD RUN — fixture awareness added. Still FAIL, 2026-10-20.**

Found that the player feature set had **zero opponent features and `is_home`
set to NaN** -- the model was fixture-blind, while the docstring claimed
otherwise (the same sin as `horizon_sweep_clean.py`). Added 11 fixture-aware
features; leakage test extended to cover the opponent join and passes.

Components improved (saves ratio 1.187 -> 1.131, top-20 realised up) but the
gate barely moved: mean **-344** vs -347. **Forecast quality was not the
binding constraint either.**

**LOCALISED — half the gap is the OPENING SQUAD.** Running both signals from an
identical opening 15 so only weekly decisions differ:

| season | own opening squad | shared opening squad | recovered |
|---|---:|---:|---:|
| 2023-24 | -251 | -131 | +120 |
| 2024-25 | -556 | -400 | +156 |
| 2025-26 | -226 | **-42** | **+184** |

With a shared squad, 2025-26 is **inside the noise floor** -- a tie on the
season with the most training data.

**ROOT CAUSE — cold-start over-confidence.** The opening squad is chosen on
gameweeks 1-5, when within-season evidence is absent and every feature is
carried from the previous season. The new signal is far more confident than
legacy (mean 4.056 vs 3.394) and wrong:

| bought only by NEW | cost | xP | season pts |
|---|---:|---:|---:|
| Salah | 14.5m | **6.33** | **123** |
| Alisson | 5.5m | 4.17 | 91 |
| Kilman | 4.5m | 2.90 | 36 |

| bought only by LEGACY | cost | xP | season pts |
|---|---:|---:|---:|
| B.Fernandes | 9.0m | 3.71 | **235** |
| Semenyo | 7.0m | 3.39 | **202** |
| Raya | 5.5m | 3.26 | **162** |

Legacy rates nobody above 3.71. Its flatness at the top is correct when there
is no current-season evidence; the new model extrapolates career rates for a
declining premium and spends 14.5m on it. Squad quality: 1,900 season points
vs legacy's 2,184.

**Shrinkage attempted — REJECTED, 2026-10-20 (ledger F15).**

Implemented `xp = w*model + (1-w)*prior(position, price)` with `w = n/(n+k)`,
n = appearances this season. At gameweek 1 n=0, so the forecast is entirely the
prior -- the intended fix for cold-start over-confidence.

First run used k=3 because the selection routine silently fell through to its
default (it splits by season but receives a single-season frame). Swept k
properly afterwards on cached out-of-sample forecasts:

| k | 2023-24 | 2024-25 | 2025-26 | mean | wins |
|---:|---:|---:|---:|---:|---:|
| 0 (none) | 4.229 | 4.630 | 4.312 | **4.390** | - |
| 3 | 4.193 | 4.713 | 4.120 | 4.342 | 1/3 |
| 5 | 4.139 | 4.736 | 4.143 | 4.339 | 1/3 |
| 15 | 4.097 | 4.684 | 3.991 | 4.257 | 1/3 |

**No k wins all three seasons; the mean is worse at every k than at k=0.**
Spearman fell ~0.68 -> ~0.59 and calibration flipped to over-prediction. The
gate also moved only -344 -> -327, inside the noise floor. Not kept --
flattening everyone costs more than the over-confidence it removes.

The underlying diagnosis stands and is still unfixed: a per-player reliability
estimate or an explicit decline/role model would target it without flattening.

**FOURTH RUN — cold-start appearance bug fixed. Still FAIL, 2026-10-20.**

Found that `season_appearances_so_far` (added for the rejected shrinkage
experiment, never reverted) was poisoning the minutes model: it is 0 for
everyone at gameweek 1 but means "never selected" mid-season, and `gameweek`
was not a feature so the model could not tell them apart. See R18, R19.

Adding a season-stage feature fixed it cleanly:

| gw | p_appear before | after | actual |
|---:|---:|---:|---:|
| 1 | 0.353 | **0.439** | **0.433** |
| 5 | 0.421 | 0.427 | 0.412 |
| 20 | 0.378 | 0.380 | 0.377 |

Season ratio 0.991, spearman 0.7074 (best of any version), GW1 p95 now 3.31
against legacy's 3.36. **The gate moved -344 -> -336.**

**WHY component fixes keep not moving the gate — the losses are in three
different decision layers, and a different one dominates each season:**

| season | XI+captain only (frozen squad) | + transfers | opening squad |
|---|---:|---:|---|
| 2023-24 | **+8** (new WINS) | -1 | -387 |
| 2024-25 | -150 | **-381** | -6 |
| 2025-26 | -115 | -114 | -118 |

- 2023-24: XI/captain selection **beats legacy**; the whole gap is the opening squad.
- 2024-25: transfers cost a further **-231** beyond XI selection; opening squad is fine.
- 2025-26: split roughly evenly between opening squad and XI selection.

Three component fixes (defenders +38, fixture awareness +3, cold start +8)
total ~50 points against a 495-point requirement, because **forecast quality
was never the binding constraint in any season.** Improving xP cannot fix a
loss that lives in how the signal is consumed.

## Transfer-rule investigation, 2026-10-20

**The greedy one-gameweek transfer rule is not reliably value-adding.** Same
opening squad, frozen (no transfers) vs the standard policy:

| season | signal | frozen | with transfers | delta |
|---|---|---:|---:|---:|
| 2023-24 | new | 2125 | 2225 | +100 |
| 2023-24 | legacy | 2117 | 2226 | +109 |
| 2024-25 | new | 2026 | 1978 | **-48** |
| 2024-25 | legacy | 2176 | 2359 | **+183** |
| 2025-26 | new | 1997 | 1947 | **-50** |
| 2025-26 | legacy | 2112 | 2061 | **-51** |

**In 2025-26 the rule destroys value for BOTH signals (-50, -51).** This is a
property of the policy, not of either forecast. The live pipeline runs the same
policy (`greedy_1gw_no_hits`), so this is worth testing against production, not
only against the rebuild. Flagged as O8.

**Transfer quality, realised over the next 6 gameweeks per swap:**

| season | new realised | legacy realised | new predicted gain | legacy predicted |
|---|---:|---:|---:|---:|
| 2023-24 | **+269** | +135 | 3.52 | 2.57 |
| 2024-25 | +109 | **+238** | 3.40 | 2.10 |
| 2025-26 | +5 | **+124** | 3.20 | 2.40 |

The new signal predicts **~40% larger gains every season** while realising less
in two of three: over-confident about the DIFFERENCE between players even
though the levels are calibrated (season ratio 0.991).

**The base layer is within-squad ranking.** Frozen, same 15, XI and captain
only -- and the XI optimiser is provably optimal given the xP -- legacy still
wins by **115-150 points** in two seasons. Global top-k ranking is a near-tie
(R16 measured this), but discriminating among fifteen players who are all good
enough to own is a finer problem, and that is where the signal is weaker.

**AND WITHIN THAT, ~85% IS THE CAPTAIN.** Frozen squad, XI and captain
decomposed separately:

| season | signal | XI pts (ex-captain) | captain adds | capture of ceiling |
|---|---|---:|---:|---:|
| 2023-24 | new | 1883 | **242** | 84.3% |
| 2023-24 | legacy | 1886 | **231** | 83.9% |
| 2024-25 | new | 1792 | **234** | 81.3% |
| 2024-25 | legacy | 1815 | **361** | 87.3% |
| 2025-26 | new | 1828 | **169** | 79.9% |
| 2025-26 | legacy | 1858 | **254** | 84.5% |

XI points excluding the captain are near-identical (1883/1886, 1792/1815,
1828/1858 -- differences of 3, 23, 30). The captain accounts for **-127 of the
-150** gap in 2024-25 and **-85 of -115** in 2025-26.

Both signals use the same rule, `argmax(xP)` within the XI. So the defect is
that the new signal's **argmax lands on worse players** -- the captain pick
samples the extreme upper tail, which is exactly where the new distribution is
too long (GW1 max 6.60 vs legacy 4.59; predicted transfer gains ~40% too
large). One underlying defect -- poor discrimination among similar players at
the top -- surfacing in both captaincy and transfers.

This also makes the old project's captaincy findings legible: there, ~half the
model's entire margin over dumb baselines came from captaincy (S8). Captaincy
is where a signal's top-end quality is cashed in, at double weight.

## Model-family sweep — RUN 2026-10-21 (design below was followed as written)

**Outcome: the design's own prior was WRONG, and its mandated control is why we
know.** The prior said "expect model family to be second-order... if a family
appears to win big, suspect the harness first." Family turned out to be
first-order. What saved the result from being dismissed on that prior was the
instruction to run the Ridge/GLM control FIRST -- which is exactly where the
effect was.

| family | top20 3/3 | captain 3/3 | mean vs legacy |
|---|---|---|---|
| baseline HistGB(poisson) | -- | -- | -267 |
| ridge (squared loss, linear) | 2/3 | 3/3 | -217 |
| xgboost | 2/3 | 3/3 | -194 |
| quantile q60 | 2/3 | 3/3 | -231 |
| **glm_poisson (alpha=1.0)** | **3/3** | **3/3** | **-57** |

Every alternative beat the baseline on captain-added 3/3 -- consistent with the
top-end over-prediction diagnosed in S11/G10, since the captain is `argmax(xp)`
and lives entirely at the top of the forecast.

**The first run FAILED its gate on a technicality of my own making**: the
third criterion was implemented as "beat LEGACY by 148" when the design's
wording ("the margin must exceed the noise floor on G1") could equally mean
"beat the BASELINE by 148", which +210 clears. **That ambiguity was NOT
resolved in the direction that passes** -- M3 is what happens when gates are
reinterpreted after seeing results. A separate replication with its own
pre-declared gate was run instead, and passed all four criteria.

**CAVEATS, which bound the claim:**
- **G1 still FAILS.** -57 is a deficit, not a win. The GLM loses to legacy on
  the season total in 2 of 3 seasons.
- **2024-25 is wildly unstable**: +94 at alpha=1.0, -18 at alpha=0.1, -445 at
  alpha=10 -- a 539-point swing in one season across one parameter.
- **One component swapped.** Minutes, team strength and the scoring composition
  are untouched; the sweep's own design calls for testing those separately.
- **Three seasons.** Four families were tried on one component; the design
  budgeted ~1.9 spurious 3/3 winners across the full 15-comparison sweep.

**The explanation above was WRONG and is retracted — see W13.** It read: "a
GBDT overfits the top of the distribution... a Poisson GLM is smooth and cannot
blow up the tail." O18 measured it directly and the GLM over-predicts the top
MORE than the GBDT (mean |1-ratio| 0.095 vs 0.070, closer to 1.0 in only 2 of 9
top-end cells). The win is real and replicated; the stated cause is refuted.

What the data supports instead is **ordering, not calibration**: top-20 realised
points 94.54 vs 90.08 and captain-added 7.54 vs 5.41. The GLM picks better
players at the top while being MORE wrong about their absolute scores. Those are
independent properties and conflating them is what produced the bad explanation.

### Original design (2026-10-20), preserved as written

## Planned: model-family sweep (designed 2026-10-20, NOT yet run)

Worth doing, but it is the single easiest place in this project to manufacture
a false positive, so the design is fixed in advance.

**Prior, stated honestly before running:** today's evidence says the TARGET
matters far more than the estimator. Switching goals -> xG and assists -> xA
changed the upper tail and the captain pick; three separate post-hoc
corrections to the same signal changed nothing. Expect model family to be
second-order. If a family appears to win big, suspect the harness first.

**Design**
- Same 96 features, same strict walk-forward, same three holdout seasons.
- Swap ONE component at a time, not the whole stack -- otherwise a win cannot
  be attributed. The components are: minutes hierarchy (4 models), rates
  (5 per position), team xGC.
- Judge on **top-20 realised points** and the **captain-added** decomposition
  (R16: overall rank correlation is near-useless here), then G1.

**Candidates**
| family | why it might help |
|---|---|
| XGBoost | already installed; different regularisation and split policy |
| LightGBM | leaf-wise growth, often better on wide tabular data |
| CatBoost | ordered boosting reduces target leakage on small data |
| Ridge / GLM on the same features | **the control that matters** -- if a linear model matches, the GBDT is not earning its complexity |
| Quantile regression | directly targets the upper tail, which is where the captain is decided |

**Multiple-testing budget, fixed in advance.** 5 families x 3 components = 15
comparisons. At the measured 0.125 rate of a null signal winning 3/3, that is
**~1.9 spurious winners expected by chance** (R3). So:
- a family must win on BOTH top-20 and captain-added, in all three seasons;
- and the margin must exceed the noise floor (~148 season points) on G1;
- a win on one metric only is recorded as NOT a result.

**Run the Ridge/GLM control FIRST.** If a linear model on these features is
within noise of the GBDT, that is the most useful finding available and it
changes what the rest of the sweep means.

## CORRECTION — the tail gap was mostly an artifact, 2026-10-20

Four gates (G3, G3b, G6, G6b) were aimed at closing an xP tail gap of
"11.02 vs legacy 5.04". **That comparison was not like-for-like.**

The fold cache stores **one row per player-FIXTURE**. The rebuild's panel
stores one row per player-GAMEWEEK and **sums double gameweeks**. Every one of
the top-6 xP predictions was a double (fx=2, ~171 expected minutes) -- Salah at
11.84 is two matches, which is arithmetically correct.

On a like-for-like per-fixture basis:

| | q99 | max |
|---|---:|---:|
| legacy | 3.94 | 6.23 |
| new, single-fixture rows | **5.04** | **7.44** |
| new, double-fixture rows | 10.01 | 11.84 |

The real gap is **+28% at q99**, not +120%. A tail difference exists and is
worth something, but it is far smaller than the four gates assumed, and the
mechanism thresholds those gates were judged against ("xP max below 8") were
meaningless for a panel that sums doubles.

**This is R20 applied to my own success criterion.** Three times the rule caught
a threshold estimated on the wrong population in the MODEL; this is the fourth,
in the GATE. State the unit of the quantity being compared before comparing it.

**What survives from those four gates** (each measured, each independently
defensible regardless of the tail):
- xG/xA targets: smoother and more predictive than goals/assists (G4)
- xGC team target: clean-sheet AUC +0.017 / +0.027 on clean folds (G5)
- conversion factors shrunk toward pooled: GK xA factor 4.533 -> 1.781
- ceilings from sustained rates with a 900-minute floor (R20)

**What this means for the captain diagnosis.** The captain gap is real
(242/234/169 vs legacy 231/361/254) but it was attributed to a tail that is
mostly an artifact. The attribution is now unsupported and must be re-tested
directly.

## NEW-PLAYER COLD START — confirmed, 2026-10-20

The rebuilt model under-rates players arriving from other leagues, and they are
**19.2% of all points scored** in 2026-27 to date.

| | players | model xP | actual | ratio |
|---|---:|---:|---:|---:|
| established | 362 | 1.880 | 1.919 | 0.980 |
| **NEW to PL** | **188** | **0.866** | **1.038** | **0.834** |

Individually: Vuskovic 40 actual vs 14.0 predicted; Belloumi 37 vs 16.6;
Tzolakis 36 vs 16.3 -- roughly 40% of what they scored.

Their **spearman is 0.645, HIGHER than established players (0.608)**. The model
ranks new arrivals correctly against each other and puts the whole group at too
low a level, so the optimiser never buys them.

**A first analysis rejected this as uncorrectable** because the whole-season
ratios flip sign (1.076 / 0.763 / 1.081 / 0.834). **That comparison was
confounded** -- the holdouts cover 38 gameweeks, by which time a "new" player
has 19 gameweeks of history and is not new. Restricted to the comparable
window the bias is consistent:

| season | GW1-6 | GW7-19 | GW20-38 |
|---|---:|---:|---:|
| 2023-24 | **0.977** | 0.954 | 1.170 |
| 2024-25 | **0.972** | 1.031 | 0.649 |
| 2025-26 | **0.929** | 1.050 | 1.140 |
| 2026-27 | **0.834** | - | - |

All four under-predict early and recover as within-season data accrues.
Established-player control over the same windows: 0.762 / 1.053 / 0.989 /
0.989 -- so it is specific to new arrivals, not generic cold start.

**This is R20 a fourth time** (a conclusion drawn from a badly-matched
population), and it was caught by the user, not by me.

**Implication:** the fix is information, not calibration. A fixed boost cannot
know whether a given transfer window delivered good signings. External priors
from the player's previous league can. This is what the legacy pipeline's
`external_xg_per90`, `external_minutes`, `external_role_score` and
`external_prior_reliability` columns exist for, and what its FBref/Understat
calls feed.

# Part 5 — Open questions

| # | Question | Why it matters | Status |
|---|---|---|---|
| O29 | **Is the minutes fix's +76/season real, or magnitude-driven noise?** | O28 conditioned on decisions instead of seasons: captain-changed gameweeks gain **+5.09** (n=44, t=2.15), XI-only changes **+0.27** (t=0.29, nothing), control **exactly 0.00** across 15 gameweeks. Overall +1.99/gw ~ **+76/season**, t=1.99. But both t-statistics sit at the 2.0 boundary and the sign test is weak -- **25W/18L, p~0.19**. The effect is carried by a few large wins rather than consistent small ones, which is the profile that fails to replicate. Needs 2026-27 to finish, or a bootstrap over gameweeks. | **Open. Probably real, not established.** |
| O28 | **Re-test F20 with more seasons.** | **DONE 2026-10-21 via a decision-conditioned gate (`run_o28.py`) -- see O29 and M15.** F20 failed its declared 3/3 gate at 2/3, and that stands. But S21 shows the 2/3 is not a coin-flip 2/3: the winning season improved SYSTEMATICALLY (30 captain changes, +219) while the losing season was INERT (2 changes, -38 of pure variance). A gate counting seasons cannot distinguish "the fix acted and worked" from "the fix did nothing and the noise went the wrong way". With only 3 holdout seasons and one of them inert, the test is underpowered by construction. Needs more seasons, or a gate conditioned on how much the fix actually changes decisions. | **Open. The fix is more promising than its 2/3 suggests, and that is not grounds to relax the gate.** |
| O27 | **Why does 2025-26 gain +219 from the minutes fix and 2024-25 lose 33?** | **RESOLVED 2026-10-21 -- see S21. The premise was backwards.** F20's whole mean rests on one season. 2025-26 is also the season where S13 found no dominant player (Haaland 239, 4 clear of second) while 2024-25 had Salah 344, 108 clear. A fix that corrects minutes for ever-present starters should matter MORE where one such player dominates, not less -- so the season-split runs against the mechanism. Either the mechanism is wrong or something else drives 2025-26. | **Open, and it decides whether F20 is real.** |
| O26 | **Fix the minutes over-shrinkage?** | **ATTEMPTED 2026-10-21 -- see F20. Failed its gate 2/3, shipped OFF.** S19/S20 give a mechanism and a verified case. The obvious move is to weight current-season start evidence above career history when the two disagree. **The prior is poor and should be stated:** calibration fixes failed three times on 2026-10-21 -- W13 (top-end calibration does not order performance), F19 (clean-sheet shrinkage improved calibration 0.226->0.173 and degraded the decision metric -57->-110), and R9 predates both. A minutes fix is another calibration fix. Gate it on the DECISION metric from the start, not on predicted/actual ratios. | **Open. Mechanism is solid; expect the fix to fail anyway.** |
| O24 | **LIVE 2026-27 through GW7: model 355, user 337, average 416.** | The model beats the user (+18) and loses to the average (-61). **The entire deficit is GW6-7**: level through GW5 (293 vs 299), then 62 vs 117. Diagnosis (`fpl2/diag_gw67.py`): the minutes model is FINE (1 blank per week); players play and do not return (1-2 of 11 reach 5 pts); and **Bruno Fernandes was captained three weeks running for 1, 1, 2 points**. The model's own ranking puts Bruno (11.8m, xp 5.89, **33 pts**) above Haaland (15.7m, xp 5.48, **58 pts**). **The captain RULE is fine (F18); the xP feeding it is not.** Those were conflated when O12 was closed. | **The live gap, now localised.** |
| O25 | **Do we under-predict CLEAN SHEETS?** | **ANSWERED 2026-10-21: no -- we OVER-predict the best defences (S18), and FIXING IT MAKES THINGS WORSE (F19).** Original framing below, kept because the 34% figure still motivates the work. Clean sheets are **34%** of the top defenders' points in 2026-27 (120 of 358) -- their single largest source, and more predictable than the rest. The cheap defenders the model does NOT own (De Cuyper 5.3m/59pts, Bogle 4.7m/45, Calafiori 6.0m/44) have 4-5 clean sheets in 7 games. **Caveat that bounds this:** those same players over-performed xA by ~3x (4.13 xA -> 12 assists), so a large part of their scoring is variance the model is RIGHT not to predict. Test the clean-sheet component on its own, not their point totals. | **Open. The one part of the live gap that is not variance.** |
| O31 | **Why does 2024-25 lose under EVERY chip policy?** | Calendar -97, secretary -156, and it has the smallest hindsight ceiling (+125 vs +348 and +109). It is also the model's best no-chip season (2420) and the one with Salah on 344 (S13). Hypothesis, UNTESTED: when a squad is already working, rebuilding chips destroy more than they add, and the wildcard benefit estimate -- best-available-15 minus my-15 over the horizon -- is not capturing that. If true, the rule is "do not wildcard a squad that is outperforming", which no policy here encodes. | **Open. The same season has now broken four separate tests (S13, F20, F21, this).** |
| O34 | **Ship D (assignment) or A (calendar)?** | A has the better mean (+69 vs +52) and D the better consistency (3/3 vs 2/3), and the difference between them is inside the noise floor. R2 says hold in every season, which favours D; the mean favours A. Both are fixture-only and cheap. A tie-break needs either more seasons or a variance-aware criterion, neither of which exists yet. | **Open. A real choice, not a measurement problem.** |
| O35 | **Why do forecast-driven chip policies keep losing to fixture-only ones?** | Four attempts (calendar-beating): secretary-stranding, secretary-forcing, multiweek projection, learned-gain. The one leaning hardest on xP (B, +24) placed last; the one ignoring it entirely (D, 3/3) is the most robust. Hypothesis, UNTESTED: a chip's value depends on the SHAPE of a gameweek (how many of my players have two fixtures, how many have none), which the fixture list states exactly and xP only blurs. If true, chip timing is a combinatorial problem over the calendar and the forecast is a distraction. | **Open, and it would redirect all future chip work.** |
| O33 | **Chip timing is unsolved: 3 policies, all stuck at ~24% of the ceiling.** | calendar **+47**, secretary-stranding +48, secretary-forcing +32, against a +194 hindsight ceiling. The crudest policy (fixture list only) is the best of the three. The per-chip benefit estimates -- captain xP, bench xP, best-available-XI gap, horizon squad gap -- evidently do not rank gameweeks well enough to beat a heuristic that ignores the forecast entirely. Next ideas, none tried: estimate benefit over a multi-week window rather than the current week; learn the benefit function from realised chip outcomes; or treat it as a constrained assignment (8 chips to 38 gameweeks) solved once per season on the fixture list. | **~145 pts/season sitting unclaimed. The largest known gap in the project.** |
| O32 | **Fix the chip-starvation bug and re-measure.** | **DONE 2026-10-21 -- see F22. The fix works and makes scoring WORSE.** | F21's policy fires at most one chip per gameweek in a fixed priority order, so chips later in that order can reach their deadline blocked and go unplayed -- 2 of 8 in 2024-25. Deferral is the expensive failure (S4, S23), so this is pure self-inflicted loss and the F21 vs calendar comparison is not clean until it is fixed. | **Cheap. Do before any further chip work.** |
| O36 | **Capture contemporaneous ownership in `live.py`.** | The historical CSV carries per-gameweek `selected` at 100% coverage; the live panel carries none, so the live season's ownership calibration cannot be measured without using a post-hoc snapshot, which is what produced M19. `selected_by_percent` is on every element of bootstrap-static and costs nothing to store each gameweek. Until then any live ownership claim is unmeasurable. | **CLOSED 2026-10-22.** `live.ownership()` added. The entry above assumed we would have to START storing `selected_by_percent` each gameweek and wait; that was wrong. `element-summary/{id}/history` carries a per-gameweek snapshot of `selected`, `value`, `transfers_in` and `transfers_out` going back to GW1, so the whole season was recoverable retroactively -- 668 players, 4,551 rows, 11 seconds. `value` also supplies the historical price the module docstring says FPL "does not expose in bulk", which retires the standing price caveat in `live.py`. |
| O30 | **Model the parts of the real game the simulator omits.** | S22 prices the gap at **~287 points/season**, larger than any modelling gain in this project. Genuinely missing: **chips** (8 per season -- 2 each of wildcard, free hit, bench boost, triple captain, split GW1-19 / GW20-38, confirmed from bootstrap-static; S4 prices deferral at ~92/season), **hits** (-4 for an extra transfer, currently forbidden outright), and **within-season price changes** (the simulator uses each player's first price all year, so no value is ever gained or lost). **NOT missing: across-season team value** -- FPL resets everyone to 100.0m each season, and an earlier version of this entry wrongly claimed otherwise. Also note part of the 287 may be proxy error rather than missing features: an ownership-signal squad built by the optimiser is not the template people actually own. | **Largest single opportunity; chips now being measured.** |
| O1 | **Why is the live season underperforming by ~10.7 pts/GW?** | -- | **LARGELY ANSWERED 2026-10-21 by S22.** The premise was wrong: the model is level with the average, not 10.7/gw behind it. Live 2026-27 through GW5 ran **59.2/gw against the average's 59.4** -- parity. GW6-7 (30 and 32 against 58 and 59) is variance on top of parity. The apparent season-long deficit was the simulator handicap (~287/season) being read as a model defect. |
| O1_OLD | **Why is the live season underperforming by ~10.7 pts/GW?** | 337 vs 412 after 7 GW; rank 3.2M → 8.5M. | **UNEXPLAINED.** xP, optimiser, squad quality, features and horizon all ruled out. Remaining: variance, or something specific to 2026-27. |
| O2 | Is the high-xP bias **−0.6 (historical)** or **+0.46 (live GW6–7)**? | Opposite signs. Determines whether the top of the forecast can be trusted. | Needs 4–5 more archived gameweeks. |
| O3 | Does the v2.4 upper-tail layer change decisions at all? | It degrades MAE and passes only via M3. | **UNRESOLVED after 4 attempts — see M8.** |
| O4 | Policy scorecard was selected with `WALK_FORWARD_INCLUDE_CHIPS = False` | `greedy_1gw_no_hits` may not be optimal under v2.6 semantics. | Deferred, expensive. |
| O5 | Set-piece / penalty roles never modelled | ~20–30 points per wrong call; a new penalty taker is invisible until history accrues. | Cheap, never done. |
| O6 | `optional_fbref_context: PARTIAL` on every recent run | The external feed we *have* is degraded, before adding new ones. | Unfixed. |
| O7 | Fix the role-change miscalibration (S7) | Firmest unfixed defect: +0.124 pts/GW, 3/3 seasons. | Not attempted. |
| O8 | **Does the greedy 1-gameweek transfer rule destroy value in production too?** | It cost both signals ~50 points in 2025-26 in simulation, and the live pipeline uses the same policy. | Untested against production. |
| O9 | **Would a Championship prior WITH xG close the remaining gap?** | FBref publishes no xG/npxG/xAG for the Championship in any of 2022-23..2025-26 — confirmed on all four tables. The big-5 priors the model trains on carry npxG and xAG, so Championship arrivals reach it with those columns NaN. That may be most of why F16's calibration gain stops at 0.776 rather than 1.000. | Needs a source with Championship xG (Opta/StatsBomb). Not available free. |
| O10 | **Established players at last season's BOTTOM clubs are over-predicted by 18%.** | 2026-27 GW1-6, tiers set from the prior season so the split cannot know the outcome: top6 0.983, mid 0.884, bottom **1.177**, promoted 1.023 (n=105, 826 pts in the bottom cell). Largest unexplained calibration number currently on the board. | Never tested. Note the first version of this split was circular — see M10. |
| O17 | **Swap the OTHER components to a GLM.** | -- | **RESOLVED 2026-10-21. `rates` is the whole story.** Minutes alone +17, team alone **-24** -- neither moves top-20 or captain. All three combined: mean **-102** vs legacy, beating every baseline seed, but see the gate correction below. Components are NOT additive (210+17-24=203 expected, 165 observed). |
| O21 | **Why is 2024-25 unstable in every test?** | -- | **RESOLVED 2026-10-21. It contains a 344-point outlier (Salah) that the GBDT barely identifies.** See S13. |
| O23 | **What does legacy do better than the GLM?** | **ANSWERED 2026-10-21: probably nothing measurable — see S16.** The GLM's -57 is within 1.5 sd of zero. Ten mechanisms were eliminated chasing a gap that is not distinguishable from noise. **Ruled out along the way:** overall ranking (S10), top-end calibration (W13), elite identification (S15 -- the GLM is BETTER), transfer count and the min_gain threshold (O13), self-normalised scale (O20), early-season signal quality (W16 -- ours out-ranks legacy in the candidate pool 2/3), signal shape (W16), and the opening squad as a general claim (W16 -- the GLM already closed it from 453 to 143). **What is left:** WHICH transfers get made (~100 pts, O13's frozen-squad arm), and the residual ~143 of opening-squad quality that does not convert. | **Still unexplained. Eight mechanisms eliminated.** |
| O22 | **Does the GBDT fail to identify ELITE players generally?** | -- | **CONFIRMED 2026-10-21 — see S14.** The first explanation of the day to survive its own test. Graded by tier (+12.7 / +7.1 / +0.4), so it is specific to the top rather than general ranking weakness, and the magnitude rules out a tie-break artefact. But see **S15**: it explains GBDT->GLM only, not legacy's advantage. |
| O18 | **Does the GLM fix the top-end over-prediction directly?** | -- | **RESOLVED 2026-10-21: NO.** The GLM over-predicts the top MORE (|1-ratio| 0.095 vs 0.070). S12 stands, its explanation is retracted (W13). |
| O19 | **Why does the GLM actually win?** | -- | **PARTLY RESOLVED 2026-10-21, `fpl2/run_o19.py`.** Quantile-matching both signals to an identical per-gameweek value distribution (same numbers, assigned by each model's own ranking) keeps **+119 of the +210**: the win is **57% ORDERING, 43% SCALE**. The ordering component is positive in **3/3 seasons** (+241/+39/+77); the scale component is volatile and sign-flipping (+8/+362/-98), supplying most of 2024-25's headline +401 and COSTING 77 in 2025-26. Quantile-matching made the result MORE consistent (3/3 vs 2/3 raw). Caveats: +119 is below the 148 floor, so the direction is established and the magnitude is not; and top-decile spearman moved only 2/3 (+0.073/-0.014/+0.006), so the two ordering measures disagree for reasons currently unknown. |
| O20 | **Feed the optimiser a QUANTILE-NORMALISED signal.** | -- | **REFUTED 2026-10-21, `fpl2/run_o20.py`.** `self_pooled` (the signal's own quantiles from PRIOR seasons -- the only leak-free, shippable template) LOSES for both arms on matched seasons: gbdt -252 vs raw -208, glm -85 vs raw -18. The volatile scale component is earning its keep, not adding noise. `legacy_gw` improves the GLM (-57 -> -21, best figure of the day) but HURTS the gbdt (-267 -> -304) and is inside the noise floor, so it reads as noise; it is also a hybrid in which legacy supplies the scale. **Gate bug worth recording: `self_pooled` has no 2023-24 value, so its 2-season mean was compared against raw's 3-season mean and printed a spurious PASS. Always compare on matched folds.** |
| O16 | **Re-run the contaminated model.py results.** | M14's leak was in 2 of 100 features for an unknown number of sessions. Every `model.py`-based number -- G1 -290, F17, G8, G9 -- carries it. No verdict flips (all were FAILs, and the leak inflates), but the magnitudes are wrong. | Cheap to redo; nobody should quote those figures until it is. |
| O13 | **The other ~150 points: transfers, XI and captain.** | -- | **CLOSED 2026-10-21, and its own decomposition was over-read.** O13 reported frozen-squad -53 vs transferring -146 and attributed ~90 pts to transfers. That 93-point difference is **inside the 148 floor** and was never measurable. S17 then scored ~110 transfers directly, outside the simulator: realised quality is identical (|t|<0.4 on every horizon). The whole item dissolves into S16 -- it was decomposing noise. |
| O14 | **Capture FPL's own strength/FDR fields.** | The API exposes `strength_attack_home/away`, `strength_defence_home/away` and per-fixture `difficulty` live, but the 56-column historical dataset has NONE of them, so fixture difficulty cannot be validated against history and our tiers are computed from prior-season goal difference instead. Starting to log them costs nothing and compounds. | Collector change, never done. |
| O15 | **Does shrinkage belong in the complex model too?** | In the simple model, empirical-Bayes shrinkage toward the position mean lifts opening-15 quality from 1858 to ~1950 (legacy 2136) -- mechanism confirmed, magnitude unmeasurable on season totals (the whole k-sweep spans 111 points against a 148 floor). Heavy k improves the squad but degrades in-season XI/captain, so modest k is principled. | k=10 kept in `simple.py`. Untested in `model.py`. |
| O12 | **Re-run the captain rules (F9) with a powered design.** | The captain is half to two-thirds of the model's whole margin (S8) and ~85% of the within-squad gap, and F9 closed it on a sign-flipping, sub-noise test (M12). | **RESOLVED 2026-10-21 — see F18.** Floor measured first (0.32-1.62 pts/gw). A real ceiling signal exists (z=3.83 vs shuffle) but the armband cannot exploit it (+19 pts over 4 seasons). F9's verdict stands; its reasoning does not. **The captain is not where the points are.** |
| O11 | **Is a season-total instrument capable of detecting a 40-player effect at all?** | Two instruments returned *exactly* +0.0 for 2023-24 while 91 players' features changed. With a ~150-point noise floor and effects of ~40, season totals may be structurally incapable of resolving this class of change. | Would need a metric scoped to the affected players, or a paired/variance-reduced design. |
---

## Price-band calibration (F24) — PRE-REGISTERED then REFUTED, 2026-10-22

**The observation (live season, 2026-27 GW1-7, UNDERPOWERED — n=28 and n=14 in
the top two price bands).** `xp/actual` by contemporaneous price:

| band | n | mean_xp | mean_pts | xp/actual | xp_per_£m | pts_per_£m |
|---|---|---|---|---|---|---|
| <5.0 | 2907 | 0.95 | 0.98 | **0.97** | 0.21 | 0.21 |
| 5.0-6.5 | 1420 | 1.84 | 1.91 | 0.96 | 0.32 | 0.34 |
| 6.5-8.0 | 182 | 2.91 | 3.28 | 0.89 | 0.39 | 0.44 |
| 8.0-10.0 | 28 | 3.98 | 5.50 | **0.72** | 0.43 | 0.60 |
| >10.0 | 14 | 5.40 | 6.50 | 0.83 | 0.39 | 0.47 |

**Why it would matter mechanically.** The optimiser maximises xp subject to a
£100m budget, so what governs selection is xp PER POUND, not xp. A bias that
grows with price flattens `xp_per_£m` (0.21 → 0.43 → 0.39) while the truth,
`pts_per_£m`, keeps rising (0.21 → 0.60 → 0.47). The optimiser therefore sees
no value advantage in a premium and buys fifteen mid-price players instead.
This predicts, and is consistent with, the following already-measured facts:

* Haaland was NEVER in the simulated XI in any of GW1-7, with xp rank 1, 2, 2,
  5 and 10 in five of those weeks, while the crowd held him at 69-77%.
* The GW7 captain was Bruno (xp 6.84) over Haaland (xp 6.18, actual 13).
* The simulated XI is populated by sub-5%-owned cheap defenders (Richards 0.6%,
  Muharemović 4.7%, Van Hecke 7.0%).
* `price` IS already a model feature, so this is not missing information. It is
  over-shrinkage — the same family as the minutes defect (S19/S20/S21).

**GATE, fixed before the holdout numbers are known (R24, R27, R2, R26).**

1. **Replication.** `xp/actual` must decline with price in ALL THREE holdout
   seasons measured independently (2023-24, 2024-25, 2025-26). Monotone within
   a 0.02 tolerance. If it holds in fewer than 3, the effect is not established
   and NOTHING is shipped.
2. **Magnitude.** The corrected model, run end-to-end through the
   budget-constrained simulator, must gain **≥ +100 points/season** on the
   3-season mean. That is ~2 sd of the 3-season mean (R1: sd 39-49), stated in
   noise-floor units per R24.
3. **Consistency.** Positive in at least 2 of 3 seasons.
4. **Negative control (R26).** A SHUFFLED correction — the same per-band
   multipliers, randomly reassigned to bands — must NOT pass gates 2 and 3. If
   it does, the gain is perturbation, not information.

**Stated directionally so it cannot be reinterpreted afterwards:** if the bias
replicates but the end-to-end gain is under +100, the finding is recorded as
REAL BUT NOT WORTH SHIPPING, not as a partial success. If the bias fails to
replicate 3/3, the live-season table above is recorded as an artefact of n=14.

---

## GW6-7 postmortem and the optimiser's objective — 2026-10-22

### F24 — the price-calibration hypothesis is REFUTED (gate above, written first)

| xp/actual | 2023-24 | 2024-25 | 2025-26 | monotone? |
|---|---|---|---|---|
| <5.0 | 1.018 | 0.879 | 0.990 | |
| 5.0-6.5 | 0.838 | 0.961 | 0.963 | |
| 6.5-8.0 | 0.747 | 0.968 | 0.988 | |
| 8.0-10.0 | 0.742 | 0.973 | 1.003 | |
| >10.0 | **0.591** | 0.870 | **0.957** | |
| | **YES** | no | no | **1/3** |

Gate 1 required 3/3 and got 1/3, so gates 2-4 were never run and nothing was
shipped. 2025-26 — the most recent and most relevant season — is well
calibrated in every band. The live-season table that motivated this had n=14 in
its top band; the pre-registration said in advance that a 3/3 failure would
make that an artefact, and that is how it is recorded. **The effect is real in
2023-24 only and is not a property of the model.**

Pre-registering the gate is what stopped this shipping. It is the first time on
this project that a hypothesis was killed by a threshold written before the
numbers existed rather than after. Keep doing it.

### S26 — GW6-7 were not anomalous; the squad is structurally high-variance

The question "why were GW6-7 so hard" assumed a defect that appeared in GW6.
Measured, it did not.

| | per-gameweek mean | sd |
|---|---|---|
| model | 52.4 | **25.4** |
| crowd | 59.4 | **11.9** |

GW6 is z = -1.00 and GW7 z = -0.81 against the model's own distribution. The
largest outlier in the season is GW2 at **z = +1.95** — our best week. The mean
gap to the crowd is **-7.0 ± 6.7 pts/gw, t = -1.05** over seven gameweeks:
not distinguishable from zero, and that is BEFORE chips, which S25 prices at
+87/season (~+2.3/gw).

The decomposition that looked damning is a base rate. "17 of the top-20 scorers
were not rated by us (xp rank >40)" is true in EVERY gameweek, including GW2
where we beat the crowd by +21:

| gw | ours | crowd | top-20 not rated | rated+owned |
|---|---|---|---|---|
| 1 | 44 | 50 | 17 / 201 | 1 / 10 |
| 2 | **102** | 81 | 13 / 142 | **4 / 60** |
| 3 | 46 | 51 | 16 / 169 | 1 / 8 |
| 4 | 67 | 69 | 16 / 182 | 1 / 17 |
| 5 | 49 | 48 | 15 / 177 | 2 / 22 |
| 6 | **27** | 58 | 17 / 184 | **0 / 0** |
| 7 | **32** | 59 | 17 / 179 | **0 / 0** |

The discriminating column is the last one. GW6 and GW7 are the only weeks in
which NOT ONE of the top-20 scorers was both rated and owned. That is a
property of a 12.7%-mean-ownership squad meeting two weeks in which the big
hauls went to players nobody owned (Hato 0.6%, Boscagli 0.3%, Ouattara 0.8%) —
a low-ownership squad has no systematic edge on those, and has given up the
template's floor.

**Conclusion: GW6-7 is the downside tail of a high-variance strategy, not a new
defect.** The same structure produced GW2's +21. The open question is whether
that variance is CHOSEN or ACCIDENTAL, which leads to O37.

### O37 — `optimise_squad` maximises squad xp, but only eleven players score

`optimise.optimise_squad` passes `c = -p[score]` to the MILP: it maximises the
sum of xp over all FIFTEEN selected players. FPL scores eleven. Consequences,
measured on the GW7 squad:

* the opening squad spends the full **£100.0m with £0 in the bank**; at GW7
  the XI costs **£78.1m** and the four-man bench **£21.9m**. A real manager's
  bench at £4.0-4.5m costs ~£17.5m, so **~£4.4m is stranded** where it cannot
  score. Two of the four benched players cost £6.8m and £6.0m — they are not
  bench fodder, they are real players bought to raise a sum that excludes them.
  (An earlier draft of this entry said £77.1m/£22.9m: that used GW7 MARKET
  prices rather than purchase prices. Corrected.)
* upgrading a £4.0m bench goalkeeper (xp 0.30) to a £5.0m one (xp 1.68) scores
  as a **+1.38 gain** to this objective and is worth **exactly zero** in play.
* mean XI ownership **12.7%**; Haaland was never selected in ANY of GW1-7
  despite xp rank 1, 2, 2, 5, 10 in five of them, at 69-77% crowd ownership.

This is a defect in the MEASURING INSTRUMENT, in the same family as S22 (the
simulator lacked chips) — it would be present with a perfect forecast, and it
is not a forecast bias: F24 establishes the forecast is well calibrated by
price in 2025-26. Note the ordering: the calibration hypothesis was the
attractive one and it was WRONG; the boring objective-function one was found
only after the gate killed it.

Fix is a standard two-variable MILP: binaries for squad membership and for XI
membership, `x_i <= s_i`, formation constraints on `x`, budget and club cap on
`s`, maximising `sum(xp_i * ((1-w)*x_i + w*s_i))`. `w = 1.0` reproduces present
behaviour exactly, so the change is parameterised rather than replaced.
**NOT YET BUILT. Gate must be pre-registered first, per F24.**

---

## XI-aware squad optimisation (F25) — PRE-REGISTERED then REFUTED, 2026-10-22

**The defect.** `optimise.optimise_squad` maximises `sum(xp)` over fifteen
players; FPL scores eleven. Measured consequences are in S26/O37 above.

**The change.** Two binary vectors instead of one: `s_i` (in the 15) and `x_i`
(in the starting XI), with `x_i <= s_i`, `sum(x) = 11`, formation bounds on
`x`, budget and club cap on `s`. Objective `sum(xp_i * ((1-w)*x_i + w*s_i))`.
Parameter `bench_weight = w`. **Default stays `w = 1.0`**, which is
algebraically the present objective, so every prior ledger result keeps its
meaning. `w` is NOT zero in the candidate: autosubs mean a benched player does
occasionally score.

**CORRECTNESS CHECK (not a result).** At `w = 1.0` the new code must reproduce
the current season totals EXACTLY, to the point. If it does not, the refactor
is wrong and no gate applies.

**GATE, fixed before any number is seen (R24, R27, R2, R26).**

1. **Primary, decision metric.** Mean season total across the three holdout
   seasons must improve by **>= +100 points/season** versus the `w = 1.0`
   control. That is ~2 sd of the 3-season mean (R1: sd 39-49), stated in
   noise-floor units per R24.
2. **Consistency, two tiers declared in advance so neither can be chosen
   afterwards.** 3/3 seasons positive -> SHIP. Exactly 2/3 -> recorded as
   **REAL BUT NOT ESTABLISHED**, shipped OFF, exactly as F20/O29 were handled.
   0/3 or 1/3 -> REFUTED.
3. **Dose-response.** `w` is swept over {1.0, 0.5, 0.25, 0.1, 0.0} and the
   WHOLE curve is reported. No value is selected on the run. A real mechanism
   should vary smoothly with `w`; a result that appears at one `w` and nowhere
   else is noise.
4. **Negative control (R26).** With `xp` SHUFFLED within (season, gameweek,
   position), the `w = 0.1` minus `w = 1.0` delta must sit inside the noise
   floor. If scrambled forecasts also gain, the gain is structural
   perturbation, not information.

**Also measured, not gated** (the user's request): five arms per holdout
season — legacy, legacy + fix, model, model + fix, FPL average. Legacy is a
cached forecast and exists for 2023-24/24-25/25-26 only, so 2026-27 carries
model arms and the real average only. The "FPL average" season equivalent of
**2257** is 59.4 pts/gw x 38, derived from 2026-27 and applied across seasons:
a PROXY, carried from S22/S23/S25, not a per-season measurement.

**Known un-fixed neighbour.** `simulate_season`'s weekly transfer rule compares
single-player xp deltas and is equally XI-blind — a transfer that upgrades the
bench scores as a gain. If squad construction is fixed but transfers are not,
the squad may drift back toward a flat structure over 38 gameweeks. XI spend at
GW1 vs GW38 will be reported to show whether this happens. NOT in scope here.

---

## F25 — the XI-aware objective is REFUTED, and O37's motivation was wrong

`fpl2/run_o37.py`, gate above written before the code existed.

**Correctness first (this is the part that passed).** At `w = 1.0` the new
two-variable formulation reproduces the recorded season totals EXACTLY:
model **2143 / 2420 / 2149** and legacy **2226 / 2359 / 2061**, identical to
F20's figures of 2026-10-21 to the point. Nothing in the ledger changed
meaning. The R26 negative control is perfect: with xp shuffled within
(season, gameweek, position) the w=0.1 minus w=1.0 delta is **exactly 0.0** in
all three seasons, so the harness invents no movement.

**The gate, failed at every dose.**

| w | 2023-24 | 2024-25 | 2025-26 | mean | positive |
|---|---|---|---|---|---|
| 0.5 | 0 | **-290** | -144 | **-144.7** | 0/3 |
| 0.25 | 0 | +44 | -148 | -34.7 | 1/3 |
| 0.1 | 0 | +46 | -194 | -49.3 | 1/3 |
| 0.0 | -14 | -88 | -64 | -55.3 | 0/3 |

Required >= +100 and 3/3. Got negative means and 0-1/3. **REFUTED.** At w=0.5
the mean is -144.7, roughly 3 sd of the 3-season mean (R1 sd 39-49), so that
dose is measurably HARMFUL rather than merely useless. The remaining deltas sit
inside the 112-125 single-season floor and should be read as noise in both
directions, not as a small loss.

**The motivation was wrong, which matters more than the gate.** O37 claimed the
bench weighting was why Haaland was never bought. Tested directly: at
**w = 0.0** — bench valued at nothing — the optimiser STILL does not buy him,
at any dose. His exclusion is a value-per-pound judgement on the forecast:

| player | xp | price | xp/£m |
|---|---|---|---|
| Haaland | 4.543 | £15.7m | **0.2894** |
| Thiago | 3.993 | £7.8m | 0.5120 |
| Calvert-Lewin | 3.482 | £6.0m | **0.5803** |

Forcing him in costs **-0.58 xp/gw** by the model's own arithmetic. Given its
forecast, the optimiser is behaving correctly. The forecast is what is wrong:
Haaland was predicted **4.54/gw against an actual 8.3/gw** over GW1-7, a 45%
under-prediction that persists WITH `RECENCY_K = 4.0` already shipped. That is
S20, still open, and it is the real target.

**Why a more correct objective loses points — hypothesis, NOT established.**
Concentrating budget in eleven players buys a £4.0m bench. Over 38 gameweeks
with injuries, rotation and blanks, autosubs promote that bench, and the
simulator allows one free transfer a week and no hits, so a concentrated squad
cannot be repaired quickly. The flat squad may be absorbing variance that the
single-gameweek objective cannot see. UNTESTED. It would be testable by
counting autosub events per arm, which the simulator does not currently model.

**Kept, shipped OFF.** `optimise_squad(bench_weight=1.0)` is the default and is
the old behaviour exactly; `simulate_season(bench_weight=...)` threads it
through. 11 new tests in `tests/test_optimise.py`, negative-controlled: run
against the unfixed objective the key assertion fails with max XI gain
**0.0000** on all 10 seeds, and passes at 0.05-1.09 with the fix.

**Five arms, as requested** (FPL average = 59.4/gw x 38, a 2026-27-derived
proxy carried from S22/S23/S25, not a per-season measurement):

| season | legacy | legacy+fix | model | model+fix | FPL avg |
|---|---|---|---|---|---|
| 2023-24 | 2226 | 2288 | 2143 | 2129 | 2257 |
| 2024-25 | 2359 | 2026 | 2420 | 2332 | 2257 |
| 2025-26 | 2061 | 1987 | 2149 | 2085 | 2257 |
| **mean** | **2215** | **2100** | **2237** | **2182** | **2257** |
| 2026-27 (7 gw) | n/a | n/a | 358 | **432** | 416 |

The live season is the only arm where the fix wins (432 vs an average of 416,
+74). It is 7 gameweeks against 0/3 on the holdouts and is NOT counted —
the same shape as F24 earlier today, where an n=14 live-season table motivated
a hypothesis the holdouts refuted.

**Two hypotheses pre-registered and killed in one day (F24, F25).** Both were
mechanically plausible, both were motivated by live-season tables with small n,
and both died on thresholds written before the numbers existed. The pattern is
now explicit enough to be a rule — see R30.

---

## S27 — a better opening squad does NOT produce a better season, 2026-10-22

`fpl2/run_o37_dense.py`. 16 values of `bench_weight` x 3 holdout seasons.

**Season total is CHAOTIC in w.** Roughness (sum of absolute step changes
divided by range; a smooth curve scores ~1.0): **1.56 / 2.27 / 2.30**. The
shape is flat plateaus with cliff edges — the MILP returns one integer squad
across a range of w, then flips. 2024-25 sits at ~2465 for w in [0.05, 0.25],
drops to 2130 for w in [0.30, 0.70], and returns to 2420 at w >= 0.80. Range
within a single season reaches **338 points**, three times the 112-125
single-season noise floor, driven purely by which squad the solver happened to
return. **`bench_weight` is therefore NOT optimisable**: there is no curve to
find an optimum on, and any 'best w' is the arm that forked well.

**The path-free metric behaves perfectly.** Mean opening-XI xp per gameweek
rises smoothly as w falls — 51.299 at w=1.0 to a peak of **51.985** at
w ≈ 0.15-0.25 (roughness 1.00 / 1.05 / 1.94). So the XI-aware objective does
exactly what F25 claimed mechanically: it builds a measurably better starting
eleven, worth ~**+0.69 xp/gw**.

**And it does not matter.** Correlation between opening-XI xp and season total,
WITHIN season, across the 16 arms:

| season | corr |
|---|---|
| 2023-24 | **-0.083** |
| 2024-25 | +0.214 |
| 2025-26 | **-0.290** |

(The pooled +0.479 is Simpson's paradox — it is driven by between-season
differences, not by w. The within-season numbers are the ones that answer the
question.)

**This is the most important result of the day and it reframes the project.**
Squad construction quality is swamped by everything that happens afterwards.
It explains F25 cleanly: the fix built a better squad AND lost points, which
is not a contradiction once construction and outcome are known to be
uncorrelated. It also retires a whole class of work — any further effort on
the opening squad, the horizon, or the selection objective is optimising a
quantity that does not propagate to the season total under the current policy.

**What it points at.** The thing between a good squad and a good season is the
TRANSFER POLICY, and `simulate_season`'s is myopic: one greedy single swap per
week, `min_gain = 0.30`, no planning, no banking, no hits. See O38.

### O38 — treat the season as the MDP it is

State (squad, bank, free transfers, gameweek, chips remaining); actions
(transfers, chip, XI, captain); reward (realised points); transition (prices,
injuries, fixtures). Exact DP is impossible — the state space is C(600,15) —
so the tractable method is **receding-horizon MILP / model-predictive
control**: time-indexed `s[i,t]`, `x[i,t]`, `buy[i,t]`, `sell[i,t]`, continuity
`s[i,t] = s[i,t-1] + buy - sell`, free-transfer accounting, hits at -4, budget
on selling prices, formation and club cap; maximise the discounted sum of XI xp
plus captain over the horizon; commit week t only and re-solve.

**HARD CONSTRAINT, from M17.** Horizon <= 4 gameweeks. M17 was precisely this
leak — a policy reading a fixture calendar that does not exist at decision
time — and `chips.py` already uses `KNOWN = 4` for the same reason. A longer
horizon re-introduces it. Any O38 gate must include the M17 negative control.

**Open, and motivated by a measurement (S27) rather than a story — unlike F24
and F25, both of which died today on exactly that distinction.**

---

## Receding-horizon transfer policy (F26) — REFUTED as built; the CONTROL is the finding, 2026-10-22

**Motivated by a measurement, not a story.** S27: opening-XI quality and season
total are UNCORRELATED within season (-0.083 / +0.214 / -0.290). The transfer
policy, not squad construction, is what converts a squad into a score. The
present policy is one greedy single swap per week at `min_gain = 0.30`, with no
banking, no hits and no planning.

**Formulation.** Time-indexed MILP over H gameweeks, re-solved every week,
committing week 0 only. Binaries `s[i,t]` own, `x[i,t]` start, `c[i,t]`
captain, `buy[i,t]`, `sell[i,t]`; continuous `hits[t] >= 0`; integer `ft[t]`.

```
max  sum_t ( sum_i xp[i,t]*x[i,t] + sum_i xp[i,t]*c[i,t] - 4*hits[t] )
s.t. sum_i s[i,t] = 15 ;  position quotas on s ;  club cap <= 3 on s
     sum_i x[i,t] = 11 ;  x[i,t] <= s[i,t] ;  formation bounds on x
     sum_i c[i,t] = 1  ;  c[i,t] <= x[i,t]
     s[i,t] - s[i,t-1] = buy[i,t] - sell[i,t] ;  s[i,-1] = current squad
     sum_i cost[i]*s[i,t] <= bank0 + value(current squad)
     ft[t+1] <= ft[t] - T[t] + 1 ;  ft[t] <= FT_MAX ;  hits[t] >= T[t] - ft[t]
```

**THE LEAK THIS INVITES, and how it is controlled.** At the week-t0 deadline we
do NOT possess the walk-forward forecast for t0+3: that forecast was built from
data in t0+1 and t0+2. Feeding it to the planner is M17 exactly — a policy
reading a calendar that does not exist yet. Two arms are therefore run:

* **honest** — future weeks reuse the week-t0 per-player xp, adjusted only by
  the published fixture list (zero for a blank, scaled for a double). Fixtures
  are confirmed ~4 weeks out, which is why `chips.py` uses `KNOWN = 4`.
* **oracle** — future weeks use each week's true walk-forward xp. LEAKY, an
  upper bound only, never shippable.

Reporting both is the control: if honest ~= oracle the honest arm is leaking
and the implementation is wrong; if honest << oracle the gap is the value of
knowledge we do not have, and the honest number is the only one that counts.

**GATE, fixed before the code exists (R24, R27, R2, R26, R30).**

1. **Primary.** Mean season total over the 3 holdouts, HONEST arm, must beat
   the current greedy policy by **>= +100 pts/season** (~2 sd of the 3-season
   mean; R1 sd 39-49).
2. **Consistency.** 3/3 positive -> SHIP. 2/3 -> REAL BUT NOT ESTABLISHED,
   shipped OFF. <=1/3 -> REFUTED.
3. **Horizon sweep.** H in {1,2,3,4}, whole curve reported, no H selected on
   the run. **H > 4 is forbidden** (M17). H=1 is a correctness check: it should
   land near the greedy policy, since both then optimise a single week.
4. **Negative control (R26).** With xp shuffled within (gameweek, position),
   MPC minus greedy must sit inside the noise floor. A planner given scrambled
   forecasts must not plan its way to points.
5. **S27 re-test.** If O38 passes, re-run the `bench_weight` sweep underneath
   it. S27 says construction does not propagate under the GREEDY policy; it may
   under a planning one. F25 would then deserve re-opening — but only then.

**Out of scope for v1:** chips (handled separately by `chips.py`), within-season
price changes (prices are frozen in this simulator, so buy price = sell price
and the budget constraint is a single linear row per week), and injuries.

---

## F26 / S28 — the planner works, the multi-week forecast does not exist

`fpl2/fpl2/mpc.py` + `fpl2/run_o38.py`, against the gate pre-registered above.

**Correctness, first.** `policy="greedy"` reproduces **2143 / 2420 / 2149**
exactly — the ledger's own figures. The MPC path is additive and off by
default. 7 tests in `tests/test_mpc.py`, including the M17 leak test: scramble
every gameweek after the one being decided and the honest plan must not move,
while the oracle plan MUST move (without that second clause a planner that
ignored its inputs would pass). Candidate-pool size was checked as a possible
handicap and is not one: 2360 / 2393 / 2324 / 2391 across a 10x range, all
inside the single-season floor.

**The gate, failed at every horizon.**

| | 2023-24 | 2024-25 | 2025-26 | mean | positive |
|---|---|---|---|---|---|
| honest H=1 | -18 | -57 | -88 | -54.3 | 0/3 |
| honest H=2 | +48 | -60 | -142 | -51.3 | 1/3 |
| honest H=3 | -90 | -57 | -202 | -116.3 | 0/3 |
| honest H=4 | -110 | -73 | -10 | -64.3 | 0/3 |
| **oracle H=4** | **+107** | **+66** | **+48** | **+73.7** | **3/3** |

**REFUTED as built.** But the M17 leak control, included to catch a mistake,
instead produced the best-replicating result of the day.

**S28 — MPC performance is monotone in forecast quality, and that is the
whole story.** Three arms differing ONLY in the forecast handed to the planner:

| forecast given to the planner | mean vs greedy |
|---|---|
| shuffled within (gameweek, position) — no information | **-143.3** |
| honest — this week's xp, flat, scaled by fixture count | **-64.3** |
| oracle — each week's true walk-forward forecast | **+73.7** |

Monotone, and the spread is 217 points. The planning machinery is not the
bottleneck; it is sound enough to convert better information into points at a
steady rate. What is missing is the information. **A genuine 4-gameweek-ahead
forecast is worth ~+138 pts/season over what we currently project**, and the
oracle arm is not a fantasy ceiling: it uses FORECASTS, not actuals — the
quality we already achieve at one week, available at four.

This also explains why planning further ahead made things worse (+48 -> -90 ->
-110 in 2023-24). Planning on a bad projection is worse than not planning: the
longer the horizon, the more weight the plan puts on numbers that are wrong.

### O39 — build the multi-week forecast

The honest projection reuses week t's xp scaled by week t+k's fixture COUNT. It
does not use week t+k's OPPONENT, although the fixture list is published four
weeks out and the model already carries `opp_conceded_r5`, `opp_scored_r5`,
`att_vs_opp_def`, `def_vs_opp_att` and `is_home`. The buildable version: freeze
every player-form feature at week t (they are strictly lagged, so they are
legitimately known), substitute week t+k's fixture and opponent columns, and
run `ComponentModel.predict` forward. Nothing about it leaks — it is the same
model applied to a known future fixture.

**Priced at up to +138/season by S28.** This is the first open item on the
project with a measured price tag rather than an argued one.

**Second-order, do not skip:** if O39 lands, F25 and the `bench_weight` sweep
deserve re-opening. S27 showed squad construction does not propagate to the
season total UNDER THE GREEDY POLICY. That may be a property of the policy
rather than of construction.

---

## Multi-week forward forecast (F27) — PRE-REGISTERED then REFUTED, 2026-10-22

**Priced by S28 at up to +138 pts/season.** MPC performance is monotone in
forecast quality (shuffled -143.3, honest -64.3, oracle +73.7). The planner is
sound; the projection it is fed is not. The honest arm reuses week t's xp
scaled by week t+k's fixture COUNT and discards the opponent entirely.

**The construction.** Every player-form feature is already a strictly lagged
aggregate, so its week-t value is legitimately known at week t. The fixture
list is published ~4 weeks out. Therefore, to forecast week t+k at week t:

* FREEZE every player-form and own-team-strength feature at its week-t value
* SUBSTITUTE `gw`, `n_fixtures`, `fixtures`, `is_home` from week t+k's fixtures
* SUBSTITUTE `opp_*` with week t+k's OPPONENT's strength **as known at week t**
* RECOMPUTE `att_vs_opp_def`, `def_vs_opp_att` from the two above
* for the team frame, replace every lagged column (`att_r5` ... `opp_xgc_career`)
  with that team's week-t values
* run `ComponentModel.predict` unchanged

Nothing is refitted and nothing reads a result after week t.

**GATE, fixed before the code exists (R24, R27, R2, R26, R30).**

1. **Leak test is a PRECONDITION, not a gate item.** Mutating every gameweek
   after t must leave the week-t projection for t+k bit-identical. A negative
   control must accompany it: the oracle path on the same mutation MUST move.
   If the leak test fails, nothing else is measured.
2. **Forecast quality, the direct test.** Projected xp for week t+k must beat
   the current flat projection on Spearman against realised points, for
   k = 1,2,3, in all three holdout seasons. This is a 9-cell table and it is
   reported whole.
3. **Decision metric, the gate proper.** MPC at H=4 using the new projection
   must beat the GREEDY policy by **>= +100 pts/season** on the 3-season mean.
   3/3 -> SHIP. 2/3 -> REAL BUT NOT ESTABLISHED. <=1/3 -> REFUTED.
4. **Second, weaker comparison, reported but NOT the gate:** new projection vs
   the flat projection, both under MPC H=4. Beating the flat projection while
   still losing to greedy would mean the projection improved and the policy is
   still not worth running — those are different conclusions and must not be
   merged.
5. **Negative control (R26).** Shuffle the opponent assignment in the fixture
   list — each team still plays someone each week, but the wrong someone. The
   new projection must then NOT beat the flat one on gate 2. If a scrambled
   opponent map forecasts as well, the gain is not opponent information.

**Stated in advance so it cannot be reinterpreted:** S28's +138 is an UPPER
BOUND derived from an oracle that uses true one-week-quality forecasts at four
weeks. A forward projection must be worse than that. If gate 3 fails but gate 2
passes, the recorded conclusion is **the forecast improved and it was not
enough**, not a partial success.

---

## F27 / S29 — the opponent is worth nothing, and S28's +138 is not about fixtures

`fpl2/fpl2/project.py` + `fpl2/run_o39.py`, against the gate pre-registered above.

| gate | result |
|---|---|
| 1 — leak (PRECONDITION) | **PASS**. Scrambling 22,027 player rows and 560 team rows after week t moves the week-t projection of t+3 by **0.000000000000**. Control: the same mutation moves the oracle path by **13.04**, so the test is not vacuous. |
| 2 — forecast quality | PASS **9/9** cells, but the deltas are **+0.0014 to +0.0055** spearman. Technically a sweep, practically nothing. |
| 5 — scrambled opponent map | **FAIL**. Real opponents **0.6446**, scrambled opponents **0.6456**. |
| 3 — decision metric | **REFUTED**. +75 / -109 / -66 vs greedy, mean **-33.3**, **1/3**. |
| 4 — vs flat (reported, not gated) | +185 / -36 / -56, mean +31.0, 1/3. Noise. |

**S29 — opponent identity carries no ranking value one to three weeks out.**
The control is the result. Scrambling WHICH opponent each team faces leaves the
forecast very slightly BETTER. This is not a plumbing failure: a dedicated test
(`test_the_opponent_actually_reaches_the_forecast`) proves the opponent does
change the projected numbers. It changes them without improving the ordering.
So gate 2's 9/9 was never opponent information -- it was model nonlinearity
beating a linear rescale, worth 0.003 spearman.

**This re-reads S28, and that is the real output of the day.** S28 measured an
oracle arm worth **+73.7 pts/season (3/3)** against greedy, a 138-point spread
over the honest projection, and the obvious reading was "build a better
multi-week forecast". F27 built exactly that, honestly, and it bought nothing.
Since the oracle and the projection differ in only two things -- future
OPPONENTS and future PLAYER FORM/MINUTES -- and S29 prices opponents at zero,
**the whole +138 must be the value of knowing players' near-future form and
minutes**. Who will be fit, who will be rotated, whose role is about to change.

That is not a modelling gap we can close by rearranging features we already
hold. It is an information gap: team news, press conferences, rotation
patterns, injury reports -- things a human manager reads and this pipeline has
never ingested. S20 is the same finding seen from the other end (Haaland
predicted 4.54/gw against an actual 8.3/gw).

**Kept, shipped OFF.** `project.py` is additive; nothing calls it unless a
caller passes `mpc_frames`. `simulate_season` defaults are unchanged and
`policy="greedy"` still reproduces 2143 / 2420 / 2149 exactly. 6 tests in
`tests/test_project.py`, two of which are negative controls.

### O40 — the only lever S29 leaves

If the remaining headroom is near-future minutes and availability, the next
move is DATA, not modelling: the FPL API's `chance_of_playing_next_round`,
`news`, `status` and `element-summary` transfer flows are contemporaneous
signals of exactly that, and `live.ownership()` (O36, closed today) already
proves the per-gameweek history is retrievable. **Unmeasured. Do not assume it
works -- four hypotheses were refuted today and three of them looked better
than this one going in.**

---

## Market signals as a proxy for team news (F28) — mechanism CONFIRMED, decision REFUTED, 2026-10-22

**O40 as first written is NOT MEASURABLE and that is recorded before anything
else.** `chance_of_playing_next_round`, `status` and `news` are absent from the
historical file -- they exist only as a current snapshot of bootstrap-static.
There is no holdout data, so those flags cannot be gated on this project at
all. Anything built on them would be live-season-only, which R30 says is a
hypothesis generator and not evidence.

**What IS historical, at 100% coverage across all four seasons:** `selected`,
`transfers_in`, `transfers_out`, `transfers_balance`. These are the crowd's
REACTION to team news. When a player is injured, suspended, or has lost his
place, his owners sell him before the deadline. That is a contemporaneous,
recorded proxy for precisely the quantity S29 isolated as the whole of the
remaining headroom: near-future minutes and availability.

**The hazard, stated because it is the one that would invalidate everything.**
It could not be established whether `transfers_in[N]` is accumulated BEFORE
gameweek N's deadline or DURING gameweek N. Haaland 2026-27 GW2 carries
balance -34,247 while `selected` rose 521,891 from GW1, so the two do not
reconcile and the convention is genuinely ambiguous. **Every feature is
therefore built strictly lagged (`.shift(1)`), which is safe under BOTH
readings.** A truncation-equivalence run is a PRECONDITION, not a gate item.

**Prior that must be stated up front:** F23/M19 already tried ownership
features and cost -83 pts/season. That attempt used a POST-HOC snapshot applied
retroactively and was circular. This one uses strictly lagged recorded history.
Different construction, same family -- so the burden here is higher, not lower.

**Features, all `.shift(1)` or longer:**
`sold_share` = transfers_out/selected, `bought_share` = transfers_in/selected,
`net_share` = transfers_balance/selected, each at r1 and r3; `owned_share` =
selected/(season-gameweek total); `owned_change`.

**GATE (R24, R27, R2, R26, R30).**

1. **PRECONDITION.** `truncation_equivalence` must return max_abs_diff < 1e-9
   for every new feature. If any leaks, nothing is measured.
2. **MECHANISM.** The claim is specifically about MINUTES, so it is tested
   there: the minutes model with these features must improve correlation
   between predicted and actual minutes in **3/3** holdout seasons. A features
   set that helps points but not minutes would NOT confirm the S29 story and
   must not be reported as if it had.
3. **DECISION, the gate proper.** Season total must improve by **>= +100
   pts/season** on the 3-season mean. 3/3 -> SHIP. 2/3 -> REAL BUT NOT
   ESTABLISHED. <=1/3 -> REFUTED.
4. **NEGATIVE CONTROL (R26).** Shuffle the new features within (gameweek,
   position). Gates 2 and 3 must then fail. If scrambled market signals also
   help, the gain is extra columns, not information.

**Declared in advance:** if gate 2 passes and gate 3 fails, the conclusion is
**S29 confirmed, the proxy is too weak to pay** -- not a partial success.

---

## F28 / S30 — the information is real and it still costs 113 points

`fpl2/run_o40.py`. The pre-registration named this exact outcome in advance:
"if gate 2 passes and gate 3 fails, the conclusion is S29 confirmed, the proxy
is too weak to pay -- not a partial success."

| gate | result |
|---|---|
| 1 PRECONDITION leak | **PASS**. All 8 new features at max_abs_diff **0.000000000000**; whole 108-feature set clean. |
| 2 MECHANISM (minutes corr) | **PASS 3/3**: +0.0035 / +0.0021 / +0.0017. Control **0/3** at -0.0009 / -0.0004 / -0.0008. |
| 3 DECISION (season total) | **REFUTED**: -58 / -163 / -119, mean **-113.3**, **0/3**. |
| 4 CONTROL | **PASSES**: shuffled -126.7, 0/3 -- scrambled signals do not pay. |

**S30 — a signal can be real, correctly measured, properly controlled, and
still cost points.** The transfer market does carry information about who will
play: three seasons, same direction, with a scrambled control that lands BELOW
baseline rather than merely failing to beat it. That is as clean a mechanism
confirmation as this project has produced. It improves minutes correlation by
0.002 and loses 113 points a season.

This is the fourth time the pattern has appeared -- R9, W13, F19 and now F28 --
each improving the quantity it targeted and degrading the decision. The cost is
not mysterious: eight extra columns dilute a ranking that was already close to
its ceiling, and xP ranking is what the squad is built on. **Elevated to R31.**

**O40 as originally conceived is dead and the reason is recorded:**
`chance_of_playing_next_round`, `status` and `news` exist only as a current
snapshot. There is no history, so they can never be gated on this project.
Any model using them would be live-season-only, which R30 forbids as evidence.

**Shipped OFF.** `features.MARKET = False` is the default and the feature count
stays at 100. `data.py` now carries `selected` and the transfer columns through
the panel regardless -- that is inert for the model and is what made F28
measurable at all.

---

## Variance-aware minutes recency (F29) — REFUTED on BOTH gates, 2026-10-22

**S20 re-measured on the SHIPPED model (K=4.0), and it still holds.**

| | xp as-is | xp with ACTUAL minutes | actual | minutes |
|---|---|---|---|---|
| Haaland | 5.475 | **6.691** | 8.29 | 71.9 -> 88.4 |
| B.Fernandes | 5.938 | 6.394 | 4.71 | 83.6 -> 90.0 |

As shipped, Bruno leads by +0.463 and is captained. With actual minutes
Haaland leads by 0.297 and is captained. **Minutes alone move the gap by
-0.759 and flip the armband.**

**What is NOT fixable, established first so it cannot be chased later.**
Haaland's remaining +1.59 pts/gw is finishing over-performance, and finishing
does not persist: corr(goals/xG season N, N+1) = **+0.0353** over 160
consecutive player-seasons, against controls of +0.6787 for xG/90 and +0.5085
for minutes. Top decile 2.108 -> **1.061** the next season; bottom decile 0.522
-> 1.051; population 0.996. Haaland himself 2.06 -> **0.91**. A per-player
conversion factor would fit pure noise. **`CONVERT` stays per-position. This
branch is closed.** Two other candidates also died in diagnosis: the rate cap
does not bind for him (predicted xg/90 0.740 vs cap 0.827) and the top
predicted-xp decile is not under-predicted at all (ratio 1.037).

**The defect.** `minutes.RECENCY_K` blends toward `minutes_r3` with
`w = n/(n+K)`, which counts appearances and ignores how CONSISTENT they were.
Haaland's last five were 90,90,90,90,90 -- zero variance, total certainty --
and he is still weighted 0.64 at n=7, leaving the model's 65-ish prediction a
36% say. A rotated player with the same n gets the identical weight.

**The change.** `K_eff = RECENCY_K * (F + (1-F) * min(sd5/45, 1))` where sd5 is
the strictly lagged rolling sd of minutes over 5 appearances and F is
`RECENCY_SPREAD_FLOOR`. Consistent minutes shrink K and raise w; erratic
minutes leave today's behaviour. **F = 1.0 reproduces the shipped model
exactly.**

**GATE (R24, R27, R2, R26, R30, R31).**

1. **PRECONDITION.** `minutes_sd_r5` must pass truncation equivalence at
   < 1e-9. Nothing is measured if it leaks.
2. **CORRECTNESS.** F = 1.0 must reproduce 2143 / 2420 / 2149 exactly.
3. **MECHANISM, named in advance.** Haaland's predicted live-season minutes
   must rise toward 88.4 AND the live Bruno/Haaland ranking must flip. If the
   minutes rise without the flip, that is recorded as mechanism-only.
4. **DECISION, the gate proper.** Season total vs the SHIPPED K=4.0 baseline
   (not K=0): **>= +100 pts/season**, 3/3 -> SHIP; 2/3 -> REAL BUT NOT
   ESTABLISHED; <=1/3 -> REFUTED.
5. **CONTROL (R26).** Shuffle `minutes_sd_r5` within (gameweek, position).
   Gate 4 must then fail.
6. **SWEEP.** F in {1.0, 0.5, 0.25, 0.1}, whole curve reported, nothing
   selected on the run.

**Declared in advance, because R31 was written today after its fourth
occurrence:** improving Haaland's minutes is a COMPONENT result. If gate 3
passes and gate 4 fails, the conclusion is **mechanism confirmed, does not
pay** -- the same verdict as F28, not a partial success. The prior here is
poor: F20 tested this exact mechanism and reached only 2/3.

---

## F29 / S31 — S20 is a COLD-START error, and the recency blend cannot reach it

`fpl2/run_o41.py`.

| gate | result |
|---|---|
| 1 PRECONDITION leak | **PASS** -- `minutes_sd_r5` max_abs_diff 0.0 |
| 2 CORRECTNESS | **PASS** -- F=1.0 reproduces 2143 / 2420 / 2149 exactly |
| 3 MECHANISM | **FAIL** -- Haaland 71.9 -> **72.2** minutes at F=0.1. Armband stays on Bruno at every dose. |
| 4 DECISION | **REFUTED** -- -8.0 / -20.7 / -185.7, 1/3, 1/3, 0/3 |
| 5 CONTROL | PASSES -- shuffled sd -37.3, 1/3 |

**S31 -- the whole of Haaland's minutes error is COLD START, and `w = n/(n+K)`
is structurally incapable of touching it.**

| gw | actual | F=1.0 | F=0.1 | n |
|---|---|---|---|---|
| 1 | 90 | 59.1 | **59.1** | **0** |
| 2 | 90 | 57.4 | 57.1 | 1 |
| 3 | 90 | 62.4 | 62.0 | 2 |
| 4 | 90 | 80.2 | 80.3 | 3 |
| 7 | 90 | 80.1 | 81.8 | 6 |

At gameweek 1, `n = 0`, so `w = 0` for ANY `k_eff` -- the blend returns the raw
model by construction. By gameweek 4 the model and the recency signal already
agree within a couple of minutes, so there is nothing left to correct. The
error lives at 59/57/62 against 90 in the first three weeks and the mechanism
has no reach there. **This is not a tuning failure; the functional form cannot
express the fix.** F=0.1 also costs -185.7 pts/season by over-trusting three
appearances for everyone else.

**What this says about S20, which is now substantially CLOSED as unfixable by
this route.** Haaland's 45% gap decomposes into: cold-start minutes (no
mechanism in this family can reach it), ~10% xG rate, and ~41% finishing
over-performance that is PROVEN non-persistent (corr +0.0353 against controls
of +0.6787 and +0.5085; top decile 2.108 -> 1.061). The only remaining route is
a genuine cold-start prior -- carrying LAST season's minutes forward explicitly
rather than letting rolling windows that span the season boundary dilute it.
The model already holds `minutes_career` and cross-season `minutes_r5` and
evidently discounts them. **O42, unmeasured.**

**Kept, shipped OFF.** `RECENCY_SPREAD_FLOOR = 1.0` is the default and is the
shipped behaviour exactly, as gate 2 proves. `minutes_sd_r5` is computed but
deliberately NOT in the model feature list (still 100), so the fitted model is
untouched.

**Six pre-registered hypotheses refuted in one day: F24, F25, F26, F27, F28,
F29.** Three of them (F26, F28, F29) had a confirmed or partially confirmed
mechanism and still failed the decision gate -- see R31.

---

## F30 — O42 refuted in DIAGNOSIS, and S20 is now closed, 2026-10-22

First hypothesis killed today before any code was written. The premise was
"carry last season's minutes forward explicitly, because the rolling windows
dilute them at the season boundary". Measured, the premise is backwards.

**Haaland's window really was poisoned, and that part of S31 holds.** His last
five gameweeks of 2025-26 were `[180, 90, 90, 90, 0]`. The single trailing zero
pins `minutes_r3` at **60.00** through 2026-27 GW1, GW2 AND GW3 -- it only
clears once three new appearances roll it out at GW4, which is exactly where
the prediction jumps 62.4 -> 80.2. So the model reasoned correctly from bad
evidence, not stubbornly from good evidence.

**But the general case runs the other way, and that kills the fix.** Grouped by
LAST season's minutes-per-appearance -- fixed before the season starts, so
membership cannot move with the treatment (R29):

| 80+ band | n | actual | mean_r3 | ratio |
|---|---|---|---|---|
| GW1-3 | 443 | **68.2** | 75.4 | **1.105** |
| GW4-8 | 706 | 62.5 | 65.7 | 1.051 |
| GW9+ | 3229 | 60.3 | 60.6 | 1.005 |

Established starters genuinely play FEWER minutes in the opening three
gameweeks than any trailing statistic implies. **The model's cold-start
discount is correct on average.** Candidate replacements, ratio to actual at
GW1-3 in the 80+ band:

| statistic | ratio |
|---|---|
| `mean_r3` (what the model already uses) | **1.105** |
| median r3 (robust to a stale zero) | 1.147 |
| `mean_r5` | 1.186 |
| median r5 | 1.224 |
| **last season's mean -- O42's proposal** | **1.253** |

Every alternative is further from the truth, and `prev_season` degrades as the
season runs (1.253 -> 1.367 -> 1.415). **Nothing was built.**

### S20 is CLOSED. Six routes, all measured, all dead.

| route | why it fails |
|---|---|
| rate ceiling truncates him | does not bind: predicted xG/90 0.740 vs cap 0.827 |
| general elite under-prediction | does not exist: top predicted-xp decile ratio 1.037 |
| per-player finishing factor | finishing does not persist: corr **+0.0353** vs controls +0.6787, +0.5085 |
| variance-aware recency (F29) | `w = n/(n+K)` is 0 at gameweek 1 by construction |
| robust/median window | worse than `mean_r3` at cold start (1.147 vs 1.105) |
| last season's minutes prior (F30) | worst of all (1.253), and degrades with time |

**The residual is irreducible with the information in this pipeline.** Haaland
is under-rated because one stale zero poisoned his window, because he
out-scored his own xG by 41% in a way that provably does not persist, and
because established starters really are rested in August -- he just is not one
of them. The first is bad luck, the second is unpredictable, and the third is
the model being right about a population to which he is an exception.

**That exception is exactly the information gap S29 named.** A human knows
Haaland is not rotated. The model applies a population-average discount and
structurally cannot know he is exempt. This is the same wall from a third
direction, and it is now well enough mapped to stop walking into it.

---

## Coverage mask restored (M20 / F31) — SHIPPED on correctness, 2026-10-22

**A genuine data-integrity BUG, not a modelling idea.** Found by investigating
why the model over-predicts B.Fernandes's assists.

`apply_coverage_mask` deliberately NaNs expected-stats for 2022-23 GW1-32,
where xG/xA were never collected -- in `raw`, **45.2%** of 60+ minute rows in
that window are NaN against **0%** after GW32. `build_panel` then aggregates
with `.sum()`, and **pandas returns 0.0 for an all-NaN group**. The mask is
silently undone: in the panel, NaN is **0.0%** and ZERO is **53.1%** in GW1-32
against 23.2% after. Absent data re-enters as a genuine-looking zero.

This is the SAME failure already fixed once on this project, in
`external.py` (all-NaN sum -> 0.0, fixed with `min_count=1`). It recurred.

**Two distinct harms.**
1. `conversion_factors` divides real goals/assists by xG/xA that includes those
   false zeros, inflating every factor: MID xA->assists **1.459 -> 1.339**,
   MID xG->goals **1.124 -> 1.025**, FWD xG->goals **1.072 -> 0.988**, DEF
   xA->assists 1.328 -> 1.252. Unevenly by position, so it distorts exactly the
   cross-position comparison the squad optimiser runs on.
2. Worse: those false zeros are TRAINING TARGETS for the xG/xA rate models.
   2022-23 GW1-32 is roughly 21% of all training rows, teaching the model that
   players who generated xG generated none.

**The fix.** `min_count=1` on the summed columns in `build_panel`, so an
all-NaN group stays NaN.

**GATE -- and the decision rule is stated FIRST because it differs from every
other gate today.**

1. **CORRECTNESS is the ship criterion, not points.** The mask must survive
   into the panel: NaN share in 2022-23 GW1-32 must go from 0.0% to ~45%, and
   the GW33-38 share must stay 0%. Training on data known to be absent, as
   zeros, is a defect by definition. **This ships if correctness passes, even
   if the season total falls.**
2. **Points effect is REPORTED, not gated.** Three holdout seasons, against the
   current (buggy) baseline of 2143 / 2420 / 2149.
3. **A declared alarm, so it cannot be rationalised afterwards.** If the fix
   costs MORE than the noise floor (mean worse than -150/season), that is a
   surprising result and gets recorded as **UNEXPLAINED**, blocking the
   wildcard rebuild until understood. Removing false zeros should not cost 150
   points; if it does, something else is wrong.
4. **Known consequence, accepted in advance.** Every season total recorded
   before today shifts, and `policy="greedy"` will no longer reproduce
   2143 / 2420 / 2149. That invariant was protecting against ACCIDENTAL change;
   this change is deliberate. The new numbers become the baseline and the
   ledger says so.

---

## M20 — the coverage mask was being undone THREE times, 2026-10-22

**Found by the user challenging two squad picks**, not by any sweep. He asked
why the optimiser wanted Donnarumma over Verbruggen and why it kept buying
B.Fernandes. The second question led here.

`apply_coverage_mask` NaNs expected-stats for 2022-23 GW1-32, where xG/xA were
never collected (**45.2%** of 60+ minute rows in raw, against 0% after GW32).
Three separate places then filled those NaNs back in with zero:

| site | what it did | effect |
|---|---|---|
| `data.build_panel` | `.sum()` returns **0.0** for an all-NaN group | mask gone from the panel: NaN 0.0%, ZERO 53.1% in GW1-32 vs 23.2% after |
| `rates.build_targets` | `.fillna(0.0)` on every rate target | xG TRAINING TARGET 0% NaN, **70.1% zero** -- ~21% of all training rows teach that players who generated xG generated none |
| `rates.conversion_factors` | `.fillna(0)` on the denominator | real goals divided by an expected total containing false zeros |
| `rates.rate_caps` | same | sustained-rate ceilings deflated |

**This is the SAME bug already fixed once on this project, in `external.py`**
(all-NaN sum -> 0.0, fixed with `min_count=1`). It recurred because `.sum()`
reads as obviously correct. Fixed in all four places; `saves`, `bonus` and
cards are deliberately still filled with zero, because a missing value there
really is zero.

**Conversion factors, before -> after:**

| | before | after |
|---|---|---|
| MID xG->goals | 1.122 | **1.018** |
| MID xA->assists | 1.461 | **1.343** |
| FWD xG->goals | 1.072 | **0.975** |
| DEF xA->assists | 1.342 | 1.234 |

**F31 -- the points effect. SUPERSEDED by S36: the -121 is not attributable; see M22/S36.**

| | buggy | fixed | delta |
|---|---|---|---|
| 2023-24 | 2143 | 2180 | **+37** |
| 2024-25 | 2420 | 2168 | **-252** |
| 2025-26 | 2149 | 2001 | **-148** |
| mean | | | **-121.0**, 1/3 |

The pre-registered alarm was "worse than -150 mean". It did not fire, so by
the rule written before the numbers existed, **correctness governs and the fix
ships**. But this is R31 for the FIFTH time -- calibration improved markedly
(xp/actual **1.002 / 0.929 / 0.974**, much closer to 1.000) while points fell,
and 2024-25's -252 is well outside the 112-125 single-season floor. The honest
statement: the model was scoring better partly BECAUSE it was over-predicting
attacking returns, and that is not a property worth keeping.

**BASELINE CHANGE, recorded loudly.** Every season total before 2026-10-22 was
produced on the buggy panel. `policy="greedy"` no longer reproduces
2143 / 2420 / 2149; the new baseline is **2180 / 2168 / 2001**. Results
recorded earlier remain valid as comparisons WITHIN their own run, because
both arms shared the bug, but absolute totals are not comparable across the
fix. 81/81 tests pass.

**Consequence for the live wildcard: B.Fernandes drops out.** His xp falls
5.49 -> 5.08 and at GBP 11.8m he no longer earns the spend. Six of fifteen
change. The player all three pipelines over-rated (S26) was partly an artefact
of absent data filled with zeros.

**Still unfixed and still visible in the same squad:** Donnarumma remains the
top-ranked keeper at 4.93 on a 0.614 clean-sheet probability, which is the S18
tail where the model says 0.542 and reality delivers 0.371. S18 is a separate,
measured, open defect.

---

## O44 / O45 — two live wildcard objections raised by the user, 2026-10-22

Both came from the user looking at the GW8 wildcard and saying the picks were
strange. One has already produced a real bug (M20, via the B.Fernandes
question). These two are still open.

### O44 — the squad build ignores the upcoming fixture run

The GW8 wildcard was built on GW7's single-week xp. The justification given was
S29 (opponent identity carries no ranking value one to three weeks out) plus
the absence of any blank or double in GW8-12. **That justification was
over-extended and the user caught it.** S29 measured whether opponent identity
improves a FORECAST's aggregate spearman. A wildcard commits a squad against
five SPECIFIC opponents for five gameweeks. Those are different claims.

The case in point, FPL's own FDR over GW8-12:

| player | club | mean FDR | run |
|---|---|---|---|
| Calvert-Lewin | LEE | **2.80** | SUN(A) BOU(A) TOT(H) CHE(A) COV(H) |
| Evanilson | BOU | 3.00 | replaced him in the corrected build |
| Barry | EVE | **3.40** | ARS(A) NEW(A) COV(H) BRE(A) LIV(H) |

LEE has the joint-softest run in the league; the build dropped him for a player
on the second-hardest. GW7's xp encodes GW7's opponent and nothing about what
is coming.

**Test under way:** rebuild with `project.project` across GW8-12, substituting
each future week's real opponent and venue while freezing player form at GW7 --
the construction whose leak test passes at 0.000000000000 (F27). GW8-12
fixtures are appended to the team-fixture table from the published list with
lagged strength rewound to GW7. **If DCL returns, S29 does not transfer to
squad construction and the horizon must be fixture-aware. If he does not, a
2.80 FDR run genuinely does not outweigh the rate difference.** Either answer
is worth having.

### O45 — Donnarumma is selected by the S18 bias

The corrected model still ranks him the top keeper at xp 4.93 on a clean-sheet
probability of **0.614**. S18 measured that exact tail: predicted 0.542 against
a realised 0.371, ratio 1.46.

| | raw | S18-adjusted |
|---|---|---|
| Donnarumma (MCI, £5.5m, 7.7% owned) | 4.96 | **4.02** |
| Verbruggen (BHA, £4.6m, 22.6% owned) | 3.29 | **3.41** |

The gap collapses from +1.67 to +0.61 for £0.9m. Realised GW1-7: Donnarumma
**4.14/gw**, Verbruggen **5.43/gw**. Verbruggen also gains under the correction
because he sits in the low-probability region where the model UNDER-predicts.

**S18 is measured and unfixed.** Until it is, keeper selection inherits it, and
the practical advice is to override by hand. A principled fix means applying
the measured S18 curve inside `team.TeamModel.predict` rather than the flat
`CONCEDED_SHRINK` that was tried and shipped OFF (F19) -- but F19 is the
cautionary precedent: it improved calibration and cost points, which is R31.
**Not attempted. Would need its own pre-registered gate.**

---

## S32 — legacy's edge is in TRANSFERS, not squad building, 2026-10-22

`fpl2/run_wc_ab2.py`, re-run on the fixed panel (M20). The user asked for this
re-evaluation on the correct grounds: the fix changed OUR model and not legacy
-- legacy is a cached notebook forecast, and actuals were never masked, so the
two arms are no longer on equal footing with the earlier run.

Wildcard built at gameweek 8 of each holdout, played to gameweek 38, same
budget and same simulator.

| | 2023-24 | 2024-25 | 2025-26 | mean | positive |
|---|---|---|---|---|---|
| model - legacy, **opening squad only** (both on model transfers) | **+17** | -65 | -11 | **-19.7** | 1/3 |
| same, BEFORE the M20 fix | -45 | -54 | -30 | -43.0 | 0/3 |
| model - legacy, **end to end** (each on its own signal) | -65 | -146 | -39 | **-83.3** | 0/3 |

**Two results, and the second is the important one.**

1. **M20 narrowed the gap to legacy by +23/season** (-43.0 -> -19.7) even
   though it cost us 121 points in absolute terms (F31). The buggy conversion
   factors were flattering both arms unequally. A fix can cost absolute points
   and still improve standing; the absolute number alone would have read as a
   regression.

2. **Our opening squad is level with legacy's (-19.7, inside the noise floor)
   while the full pipeline loses by 83.** The gap is four times wider end to
   end than at squad construction. Legacy's advantage is therefore in its
   TRANSFER decisions, not in the squad it builds.

This converges with S27 from the opposite direction. S27 showed opening-squad
quality does not propagate to the season total under the greedy policy; S32
shows the surviving difference between two pipelines sits in the transfers. The
transfer policy is the open frontier, and it is where F26 (receding-horizon
MPC) aimed and failed -- S28 priced its missing ingredient at ~+138/season of
multi-week forecast quality, and F27 then showed fixtures are not that
ingredient.

**Caveat on comparability:** both arms run through OUR simulator and OUR
transfer rule in the first row, so "legacy's transfers" in the second row means
legacy's xP driving the same greedy rule, not the old notebook's own policy.
The distinction matters and is not controlled here.

---

## Fixture-aware wildcard (F32) — REFUTED, and the CONTROL beat the treatment, 2026-10-22

The live GW8 build changed 7 of 15 when fixtures were priced in, and the
mechanism checks out: corr(xp change, mean FDR) = **-0.2557**, with easy runs
gaining +0.078 and hard runs losing -0.064, monotone across bands. But a
mechanism that works is not a result (R31, four prior occurrences). Whether it
SCORES more is a separate question and has never been measured.

**The test.** At gameweek 8 of each holdout season, build a wildcard two ways
and play both to gameweek 38 under an identical simulator and budget:

* **single** -- GW7 xp alone, the original construction
* **fixture** -- `project.project` summed over GW8-12, each week with its real
  opponent and venue, player form frozen at GW7

**GATE (R24, R27, R2, R26, R30, R31).**

1. **PRIMARY.** fixture minus single, mean over 3 holdouts, must be
   **>= +100 pts/season**. 3/3 -> SHIP as the default build. 2/3 -> REAL BUT
   NOT ESTABLISHED. <=1/3 -> REFUTED, and the live squad reverts to whichever
   construction is better justified on other grounds.
2. **CONTROL (R26).** A third arm, **scrambled** -- the same projection
   machinery run with the opponent map permuted. If scrambling the opponents
   scores as well as the real map, the gain is the 5-gameweek AVERAGING, not
   the fixtures, and that distinction decides what to keep.
3. **Reported, not gated:** squad overlap between arms, and mean ownership,
   since the live fixture-aware squad came out at 15.8% with two sub-1%-owned
   players.

**Declared in advance:** S29 already found opponent identity carries no ranking
value 1-3 weeks out. If this gate fails, S29 extends to squad construction and
O44 is answered NO -- the user's DCL objection would then be right about the
specific player (he is back in the squad) and wrong about the mechanism paying.
Note the live evidence already hints at this: Calvert-Lewin's own xp moved
**+0.02**; he returned because Man City defenders fell 1.4-1.7, not because his
soft run was rewarded.

---

## F32 / S33 — fixtures are worth nothing; the five-week AVERAGING is worth ~+85

`fpl2/run_o44.py`, against the gate pre-registered above.

| | 2023-24 | 2024-25 | 2025-26 | mean | positive |
|---|---|---|---|---|---|
| fixture - single | -11 | +61 | -5 | **+15.0** | **1/3** |
| **scrambled** - single | +93 | +62 | +101 | **+85.3** | **3/3** |

**F32 REFUTED.** Required >= +100 and 3/3; got +15.0 and 1/3.

**S33 -- the control outscored the treatment, 3/3 against 1/3.** Permuting the
opponent map and running the identical five-gameweek projection machinery beats
the single-week build in every season and beats the REAL fixture map on the
mean by 70 points. So the benefit is variance reduction from averaging five
forecasts, and real opponent identity contributes nothing -- possibly less than
nothing.

This is S29 from a second, independent direction. S29 measured scrambled
opponents forecasting very slightly BETTER on spearman (0.6456 vs 0.6446) and
that looked like a rounding curiosity; here the same sign appears in realised
season points across three seasons. Two different instruments, same answer:
**this model's opponent-strength features carry no usable fixture signal.**

It also explains the stability problem found in the live audit -- only 3 of 15
players survived rebuilding on GW5/GW6/GW7 forecasts. A single gameweek's xp is
a noisy estimate, and averaging several is simply a better one.

**DISCIPLINE NOTE, recorded because the temptation here is obvious.** The
scrambled arm is a CONTROL. It scored +85.3 at 3/3, which would clear this
project's consistency bar but not its +100 magnitude bar. **It is not promoted
to a shipped recommendation on this run.** "Project forward five weeks with the
opponent neutralised" is now a hypothesis generated by a control, and promoting
a control after seeing its number is exactly the post-hoc reasoning that R30
and the six refutations of 2026-10-22 exist to prevent. It needs its own
pre-registered gate, with the averaging and the neutralisation separated so the
contribution of each is measured rather than assumed. **O46, unmeasured.**

**Consequence for the live GW8 wildcard:** there is now NO measured basis for
preferring the fixture-aware squad to the single-week one -- +15.0 at 1/3 is
noise. The two squads differ by 7 of 15. The user's two objections are both
satisfied by the fixture-aware build (Calvert-Lewin returns, Donnarumma drops
out), but the reason is not the one assumed: DCL's own xp moved **+0.02** and
he returned because Man City defenders fell 1.4-1.7. Choose on grounds other
than measured superiority, and say so.

---

## Transfer threshold (F33) — REFUTED on the gate; the ASYMMETRY is the finding, 2026-10-22

**Directly motivated by S32.** Our opening squad is level with legacy (-19.7,
inside the floor) while the full pipeline loses by **-83.3 (0/3)**. The gap is
four times wider end to end than at squad construction, so the loss is in the
weekly transfer decisions. `simulate_season` commits a swap whenever the
predicted gain clears `min_gain = 0.30` xp -- a threshold that has never been
measured, only assumed.

If the transfers are what bleed, being more conservative should help, and the
question has a directly actionable answer for a human following the model.

**The sweep.** `min_gain` over {0.30 (current), 0.5, 1.0, 1.5, 2.0} plus a
**NEVER-TRANSFER** arm (the opening squad held for 38 gameweeks). Whole curve
reported; no value selected on the run.

**The never-transfer arm is the informative one.** It is a control, not a
candidate: if holding the opening squad all season beats our actual policy,
then every transfer we make is destroying value, and the honest instruction to
a human is "build well and sit still".

**GATE (R24, R27, R2, R30, R31).**

1. **PRIMARY.** Best threshold must beat `min_gain = 0.30` by **>= +100
   pts/season** on the 3-season mean. 3/3 -> SHIP as the new default.
   2/3 -> REAL BUT NOT ESTABLISHED. <=1/3 -> REFUTED, keep 0.30.
2. **Monotonicity is reported, not required.** A single threshold winning with
   neighbours losing is noise (the lesson of S27's jagged bench_weight curve,
   roughness 1.56-2.30).
3. **The never-transfer control is reported against ALL arms.** If it wins,
   that is recorded as the headline regardless of what the sweep does.

**Declared in advance:** this is a POLICY parameter, not a model change, so a
win here does not mean the forecast improved. It would mean the forecast is too
noisy to act on weekly -- which is the same conclusion S27 (squad construction
does not propagate), S29 and S33 (fixtures carry no signal) keep pointing at
from different directions.

---

## M21 — the O48 design did not isolate what it claimed, 2026-10-22

**Correction recorded first.** F31 claimed the M20 fix "improved calibration
markedly", citing post-fix holdout ratios of 1.002 / 0.929 / 0.974. **No
pre-fix baseline was ever measured, so that claim was unfounded.** Measured
properly on 2026-27 GW1-7, buggy against fixed:

| | buggy | fixed |
|---|---|---|
| \|calibration - 1\| | **0.0388** | 0.0418 |
| spearman, all | **0.6656** | 0.6653 |
| GK / DEF / MID / FWD | .7124 / .5898 / .6820 / .6854 | .7155 / .5843 / .6828 / .6833 |

**M20 changes nothing measurable about forecast quality.** It costs 121
pts/season and moves the model from +22 ahead of legacy (F20) to **-99 behind**
it, and from -20 to **-141** against the FPL average proxy. The only surviving
argument for it is correctness in principle.

**M20 did TWO things at once and they were never separated:**
1. cleaned the xG/xA TRAINING TARGETS (~45% of 2022-23 rows dropped from the
   rate fit)
2. deflated the CONVERSION FACTORS (MID xG->goals 1.122 -> 1.018, etc.)

Either could carry the loss, and they imply opposite remedies. (1) losing is a
DATA-VOLUME problem; (2) losing means the inflated factors were compensating
for a real under-prediction elsewhere.

**Four arms, on a panel that always preserves NaN (`min_count=1` stays -- that
part is not in question):**

| arm | targets | conversion |
|---|---|---|
| `both_old` | polluted | inflated | (pre-M20 behaviour) |
| `both_new` | clean | honest | (current) |
| `targets_only` | clean | inflated | |
| `conversion_only` | polluted | honest | |

**GATE.**
1. The arm that recovers **>= +100** of the 121 points while keeping the panel's
   NaN handling correct is adopted, 3/3 required to ship, 2/3 recorded as real
   but not established.
2. If `both_old` is the only winner, M20's two halves are not separable and the
   decision returns to the user as a straight correctness-versus-points call.
3. **Declared in advance:** recovering points by restoring a known-false input
   is NOT a success. If `targets_only` or `conversion_only` wins, the ledger
   records WHICH false input is doing the work, because that is a finding about
   a compensating defect, not a fix.

---

## F33 / S34 — our forecast is too noisy to act on weekly; legacy's is not

`fpl2/run_o47.py`.

| min_gain | MODEL mean | vs 0.30 | pos | LEGACY mean | vs 0.30 | pos |
|---|---|---|---|---|---|---|
| **0.30** (default) | **2116** | - | - | **2215** | - | - |
| 0.5 | 2116 | +0.0 | 0/3 | 2176 | -39.3 | 0/3 |
| 1.0 | 2129 | +12.3 | 2/3 | 2187 | -28.3 | 1/3 |
| **1.5** | **2176** | **+59.3** | 2/3 | 2090 | -125.7 | 0/3 |
| 2.0 | 2169 | +52.7 | 2/3 | 2108 | -107.3 | 0/3 |
| NEVER | 1941 | **-175.3** | 1/3 | 2135 | -80.3 | 1/3 |

**F33 REFUTED** on the pre-registered gate: best arm is +59.3 against a +100
bar, and 2024-25 alone contributes +170 of it (-8 / +170 / +16), which is the
single-season-driver pattern that has misled this project repeatedly.

**The NEVER-TRANSFER control answers its question cleanly.** Holding the
opening squad for 38 gameweeks costs **-175.3**. Transfers add real value; the
weekly policy is not destroying it. That kills the tempting "build well and sit
still" reading of S27.

**S34 -- the two signals want OPPOSITE thresholds, and that is diagnostic.**
Legacy is best at 0.30 and degrades monotonically as the threshold rises; our
model is worst at 0.30 and improves to 1.5. Same simulator, same constraints,
same transfer rule -- only the forecast differs.

A forecast you can act on at a 0.30 xp difference is one whose small
differences carry signal. Ours does not: acting below ~1.5 xp is acting on
noise. **This is the same conclusion as S27 (squad construction does not
propagate), S29 and S33 (no fixture signal), and the live audit (3 of 15
players stable across rebuilds), reached a fifth time by a different route --
our xp is a decent RANKING of the big differences and noise at the small ones.**

It also sharpens S32. Legacy beats us by -83 end to end and only -19.7 on the
opening squad; the extra loss is our noisier forecast being acted on 36 times a
season at a threshold tuned for a better signal.

**Practical, and the one piece of today's work that is directly followable:**
anyone acting on this model weekly should require a LARGE predicted gain before
transferring. Not shipped as a default (it failed the gate), but recorded.

---

## M21 / S35 — the M20 loss is in the FEATURE encoding, not the targets

**M21: the O48 experiment was mis-designed and its own control proved it.**
The four arms were meant to separate M20's two halves by flipping
`rates.MASK_TARGETS` and `rates.MASK_CONVERSION`. But `data.build_panel` keeps
`min_count=1` in every arm, so the preserved NaN also reaches the ROLLING
FEATURES (`expected_goals_r3` and the rest), which neither switch controls.

The tell was built in: `both_old` was supposed to reproduce the pre-M20 model
and scored **2075** against the recorded **2237**. A 162-point discrepancy in
an arm whose only job was to reproduce a known number.

| arm | 2023-24 | 2024-25 | 2025-26 | mean | calib | spearman |
|---|---|---|---|---|---|---|
| both_old | 2090 | 2089 | 2047 | **2075** | 1.016 | 0.689 |
| both_new (current) | 2180 | 2168 | 2001 | 2116 | 0.968 | 0.689 |
| conversion_only | 2230 | 2043 | 2113 | 2129 | 0.956 | 0.688 |
| targets_only | 2137 | 2260 | 2019 | 2139 | 1.033 | 0.690 |
| legacy | | | | **2215** | | |

**Lesson, and the reason an arm that merely reproduces a known number is worth
its compute:** without `both_old` as a reproduction check, the other three arms
would have been read as a clean decomposition of M20 and they are not. Spearman
is **0.688-0.690 across all four** -- every arm forecasts identically well, and
only the realised total moves, which is R31's signature yet again.

**S35 -- decomposition by difference:**

| | mean | change |
|---|---|---|
| true pre-M20 (zeros everywhere) | 2237 | |
| both_old (NaN reaches features) | 2075 | **-162** |
| both_new (+ targets and conversion masked) | 2116 | **+41** |

**The half of M20 that was deliberately fixed is worth +41.** The -162 is an
unintended side effect: NaN reaching the features, where the GLM's
`SimpleImputer(strategy="median")` substitutes a MIDDLING attacking threat for
a player whose threat was never recorded. Zero is also wrong, but it is a far
better stand-in for "nothing recorded" than the median of players who were
measured.

**O48b (running):** keep targets and conversion correctly masked, and zero-fill
the absent expected-stat FEATURES only. If that recovers the 162 while keeping
the +41, the correct configuration is mask-the-targets, zero-the-features, and
the model lands near 2278 -- which would put it ahead of legacy's 2215 for the
first time honestly. **If it does not, S35's attribution is wrong too and the
whole M20 question goes back to the user as a correctness-versus-points call.**

---

## M22 / S36 — the instrument cannot resolve the M20 question, 2026-10-22

**M22: the same design error twice in an hour.** O48's switches did not control
the FEATURES; O48b's zero-fill ran UPSTREAM of the targets, so
`MASK_TARGETS=True` had nothing left to mask and that arm silently reproduced
plain pre-M20 -- **2143 / 2420 / 2149, bit-identical**. Both times the
experiment measured something other than what was claimed. Both times the only
thing that caught it was an arm whose job was to reproduce a KNOWN number and
didn't. **Every decomposition design gets a reproduction arm from now on.**

**O48c finally ran the intended configuration** -- targets and conversion
correctly masked (verified: MID xG->goals 1.018, the honest value), rolling
features zero-filled (raw stays 45.1% NaN, rolling drops to 3.6%).

| configuration | mean | spearman |
|---|---|---|
| zeros everywhere (pre-M20, known-false) | **2237** | 0.689 |
| legacy | 2215 | - |
| NaN everywhere (M20 as shipped) | 2116 | 0.689 |
| masked targets + zeroed features (O48c) | **2068** | 0.689 |

**The more correct the data handling, the lower the score, monotonically.
There is no third option.**

**S36 -- and the reason that ranking must not be acted on.** Spearman is
**0.689 in every variant**; per-position 0.680 / 0.675 / 0.711 against 0.689.
**These configurations are indistinguishable as forecasts.** Only the simulated
totals move, and they move chaotically:

| | 2023-24 | 2024-25 | 2025-26 |
|---|---|---|---|
| pre-M20 | 2143 | 2420 | 2149 |
| M20 | 2180 | 2168 | 2001 |
| O48c | 2166 | 2095 | 1944 |
| **range** | **37** | **325** | **205** |

2023-24 barely moves; the other two swing 325 and 205 from an encoding choice,
against a 112-125 single-season floor. This is S27 again (bench_weight produced
a 338-point range within one season). With n = 3 and swings of that size, a
mean difference of 169 is not attributable to the encoding -- it is mostly
which arm forked well in 2024-25.

**CONCLUSION, and it decides M20.** The decision metric cannot resolve this
question, and selecting the configuration with the best season total would be
selecting on noise -- the exact failure R24, R30 and six refutations today were
built to prevent. **So the choice is made on correctness, because that is the
only axis on which these variants actually differ.** M20 stays shipped as
`both_new` (NaN preserved end to end, `ZERO_FILL_ABSENT_EXPECTED = False`).

**The honest cost statement: we do not know whether M20 costs points.** F31's
"-121 pts/season" is now withdrawn as unattributable. What is established is
that the pre-M20 model's apparent +22 edge over legacy rested on an encoding
the instrument cannot evaluate, so **no claim that this model beats legacy
survives** -- in either direction.

---

## S37 — a calibrated measuring instrument, 2026-10-22

`fpl2/fpl2/measure.py` + `fpl2/run_calibrate.py`. Built because S36 established
that the project's only decision metric could not resolve the questions being
asked of it.

**The diagnosis.** Season total through the simulator mixes four things:
the effect under test, the opening squad each arm happens to draw, the 38-week
transfer path forking from it, and the interaction of all three. Only the first
is wanted. Measured consequences: a data-ENCODING choice moved one season 325
points (S36) and `bench_weight` moved one season 338 (S27), against a
single-season floor of 112-125 and a 3-season-mean sd of 39-49.

**Metric 1, path-free.** Twelve neutral squads per season -- built from
prior-form points with multiplicative jitter, so they are realistic, diverse,
and IDENTICAL for every arm, meaning no arm is measured on a squad that
favours it. Each arm then makes only the XI and captain choices from those
fixed squads, scored on realised points. The squad never changes, so nothing
forks. n = 12 x 38 x 3 = **1,368 paired observations** instead of 3.

It is still a DECISION metric -- picking an XI and an armband is a real
decision scored on real points, not a component statistic like spearman -- so
it satisfies R31 while being affordable, which R31 and R24 together have never
been on this project.

**CALIBRATION, and one of the three tests was worthless.**

| test | result |
|---|---|
| NULL (arm vs ITSELF) | 0.000 exactly -- **degenerate**, `A vs A.copy()` is zero by construction. It validates the pairing and merge plumbing and NOTHING about noise. The MDE of 0.0 and the "123 billion x improvement" printed from it are artefacts and are discarded. |
| NULL' (same arm, DIFFERENT squads) | 2124 vs 2134 season-equivalent: squad choice alone moves **11 pts**, against 325 on the old instrument |
| SIGNAL (forecast degraded with noise) | 10% -> **+23.1**, 25% -> **+34.1**, 50% -> **+82.4** season-equivalent, t = 4.74 / 4.93 / 9.47. Monotone, all detected, correct sign. |

**Resolution, computed from a REAL comparison rather than the degenerate null:**

| | MDE (season-equivalent pts) |
|---|---|
| old instrument (3 season totals) | **123** |
| **new instrument (metric 1)** | **13.6** |
| improvement | **9.0x** |

**What it CANNOT see, by construction.** It fixes the squad and the path, so
squad-construction changes (F25 `bench_weight`, F32 fixture-aware) and
transfer-policy changes (F26 MPC, F33 threshold) are invisible to it. Those
need metric 2 -- `measure.restart_score`, season totals averaged over K
opening squads -- which is written but **NOT YET CALIBRATED and must not be
used until it is.**

**Lesson for every future instrument: a null test comparing a thing to a copy
of itself proves nothing.** The informative null is the same arm measured
through an independent draw of the nuisance variable, which is what NULL'
does. Write that one first.

---

## S38 — metric 2 calibrated; the old instrument's restart sd was 102 points

`fpl2/run_calibrate2.py`. Season totals WITH transfers, 20 restarts x 3
seasons, paired on restart id.

| test | result |
|---|---|
| NULL' (same arm, different restart squads) | 2143 vs 2130 -> restart choice alone moves **14 pts** |
| **within-arm sd across restarts** | **102 pts** |
| SIGNAL 10% noise | +58.4, CI [+32.7, +84.0], t 4.45 |
| SIGNAL 25% noise | +110.3, CI [+82.2, +138.5], t 7.69 |
| SIGNAL 50% noise | +233.9, CI [+191.2, +276.5], t 10.75 |

**MDE 36.7 pts/season** -- worse than metric 1's 13.6 (n = 60 against 1,368)
but **3.3x finer than the old 123**, and it SEES TRANSFERS, which metric 1
cannot. F25, F32, F26 and F33 are re-testable on it.

**The 102 is the number that explains this project's history.** Every season
total ever recorded on the old instrument was a SINGLE DRAW from a distribution
with that spread. Two arms differing by 100 points were routinely two draws of
the same thing. R1's "noise floor 112-125" was measuring exactly this and the
project treated it as a threshold to clear rather than as evidence the
instrument needed rebuilding.

## S39 — XGBoost is level with the GLM; S12's -194 was ~9x inflated

`fpl2/run_xgb.py`, metric 1 (MDE 13.6), identical fixed squads, n = 1,368
paired.

| arm | mean/gw | vs GLM, season-equivalent | 95% CI | t |
|---|---|---|---|---|
| glm | 55.887 | reference | | |
| hgb (shipped GBDT config) | 55.326 | **-21.3** | [-32.6, -10.0] | **-3.70** |
| xgb (depth 5) | 55.779 | -4.1 | [-14.7, +6.5] | -0.76 |
| xgb_shallow (depth 3, reg_lambda 5) | 55.992 | **+4.0** | [-5.2, +13.2] | 0.85 |

**S12 is right in DIRECTION and wrong in MAGNITUDE by about 9x.** It recorded
"the GBDT is actively hurting; a Poisson GLM beats it by ~194 pts/season". The
real figure for that configuration is **-21.3** -- statistically solid
(CI excludes zero) and practically small.

**And it is not a property of boosted trees.** XGBoost at depth 5 is
indistinguishable from the GLM, and the shallow heavily-regularised variant is
nominally ahead. The mechanism S12 proposed (the GBDT overfits these features)
is supported -- deeper is worse, shallower is better, monotonically -- but the
remedy is regularisation, not a change of model family.

**What this cost.** The project moved to a GLM on the strength of a 194-point
number that was mostly instrument noise. Nothing was gained or lost by the
move, because the families are equivalent once regularised; but it was decided
on a measurement that could not support the decision. **No action is proposed
on this today -- the arms are inside each other's intervals, so switching back
would be selecting on noise exactly as the original switch was.**

---

## S40 — nine refuted experiments re-tested on calibrated instruments, 2026-10-22

Every experiment below was REFUTED by the old instrument (MDE 123). Re-run on
metric 1 (MDE 13.6, path-free, n=1368) or metric 2 (MDE 36.7, with transfers,
n=24-60), all paired.

### Forecast arms, metric 1 — six nulls and one marginal

| arm | season-eq | 95% CI | t | verdict |
|---|---|---|---|---|
| F28 market signals | +6.1 | [-1.0, +13.2] | 1.68 | undecided -> see below |
| F29 spread 0.25 | -0.6 | [-2.1, +0.9] | -0.80 | null |
| F29 spread 0.10 | -0.4 | [-2.3, +1.5] | -0.40 | null |
| M20 zeros | **+0.4** | [-6.4, +7.3] | 0.12 | **null** |
| recency off | -2.1 | [-8.7, +4.5] | -0.63 | null |
| recency K=2 | -2.6 | [-4.5, -0.8] | -2.80 | worse (multiplicity: ~0.4 expected false positives over 8 arms) |
| recency K=8 | -0.7 | [-3.3, +1.9] | -0.52 | null |

**M20 at +0.4, bounded to +/-7.** The encoding question that consumed O48,
O48b and O48c and produced a 169-point spread was ZERO. S36 inferred fork
noise; this confirms it. Keeping M20 on correctness grounds was right.

### Squad and policy arms, metric 2

| test | old verdict | metric 2 | CI | t |
|---|---|---|---|---|
| F33 threshold | refuted, best +59 | **+3.4** | [-9.4, +16.1] | 0.52 |
| F25 bench_weight | refuted | -13.9 to -21.8 | all straddle 0 | |
| F32 fixture-aware | refuted, control +85 | -32.7 / -22.1 | both straddle 0 | |
| **F26 MPC H=2** | **refuted, -64.3** | **+78.5** | **[+29.5, +127.5]** | **3.14** |
| F26 MPC H=4 | | +56.7 | [+10.7, +102.7] | 2.42 |

### S41 — F28 resolved at higher power: the market signal is REAL

K=40 squads, n=4560. **+5.7 season-equivalent, CI [+1.7, +9.7], t=2.77.** The
point estimate barely moved from K=12 (+6.1); the interval tightened enough to
exclude zero. Small, but it is the one proxy with any history for what S29
isolated as the entire remaining headroom. The old instrument scored it -113.

### S42 — model vs legacy: THE GAP DOES NOT EXIST

| comparison | model - legacy | CI | t |
|---|---|---|---|
| shared squads | **+0.7** | [-28.1, +29.6] | 0.05 |
| each builds its own | **+7.8** | [-22.2, +37.8] | 0.51 |

Both null, model nominally ahead in both. **S32 is RETRACTED** -- "legacy beats
us -83 end to end, the gap is in the transfers" was a single draw from a
distribution with a 102-point restart sd. There is no gap to locate.

### S43 — CHIPS ARE WORTH +196.5, NOT +87

**+196.5, CI [+178.1, +214.8], t = 20.98.** The strongest result this project
has produced. Not marginal, not multiplicity-vulnerable, not carried by one
season. S25's +87 was less than half the truth.

**This is the only number today that grew under better measurement.** Everything
else shrank or vanished. For practical play it dominates: squad construction,
transfer thresholds, bench weighting, fixture awareness, model family and the
encoding question are collectively worth 0-25 points; chips are worth ~200.

## M23 — FOUR findings retracted today, all the same shape

| retracted | was | is |
|---|---|---|
| S12 magnitude | GBDT -194 | **-21.3** (direction right, 9x inflated) |
| S32 | legacy +83 end to end | **no gap** |
| S33 | scrambled fixtures +85.3, 3/3 | **-22.1**, null |
| S34 | legacy wants 0.30, ours 1.5 | **threshold has no effect** |

Every one was a single draw from a 102-point distribution, reported as a
measurement. S33 and S34 were called "the sharpest result of the day" and "the
single most valuable result" when recorded. **R1's "noise floor 112-125" was
measuring this exact sd and the project treated it as a bar to clear instead of
as evidence the instrument was unfit.** That single misreading shaped the whole
experimental program.

---

## S44 — F26 confirmed at K=20, but 2/3 not 3/3, 2026-10-22

`fpl2/run_f26_confirm.py`. The sign flip from the original -64.3 had TWO
possible causes -- the instrument, and my changing the squad construction to
shared neutral squads. Only the first is a legitimate improvement, so both
regimes were run at K=20.

| regime | arm | mean | 95% CI | t |
|---|---|---|---|---|
| neutral | mpc_H2 | **+52.3** | [+23.2, +81.4] | 3.52 |
| neutral | mpc_H4 | +36.9 | [+11.3, +62.6] | 2.82 |
| **model_xp** (original design) | mpc_H2 | **+30.9** | [+5.0, +56.7] | 2.34 |

**The design-change hypothesis is dead: BOTH regimes show MPC ahead.** The flip
is the instrument, not my test setup.

**But the per-season breakdown is the single-season-driver pattern again:**

| | 2023-24 | 2024-25 | 2025-26 |
|---|---|---|---|
| neutral | +13.8 | **+145.8** | -2.8 |
| model_xp | -13.7 | **+95.3** | +10.9 |

2024-25 carries it in both regimes; the other two seasons are at or below zero.
**2/3 by R2's standard, not 3/3.** That is the same shape as F33's +59, S33's
+85 and S34's asymmetry -- all retracted today. The pooled t is significant
because n=60 pools three seasons of which one has the effect.

The point estimate also shrank with power: **+78.5 at K=8 -> +52.3 at K=20**,
regression toward truth as more restarts are added.

**Verdict: REAL BUT NOT ESTABLISHED. Not shipped.** `policy="greedy"` remains
the default. What would settle it is more SEASONS, not more restarts -- the
variance that matters now is between seasons, and restarts cannot reduce it.
**O49: extend the holdout set beyond three seasons. That is the binding
constraint on every remaining question.**

---

## M24 / S45 — today's t-values ignored SEASON CLUSTERING. Two rescues withdrawn.

**M24, and it applies to everything reported on 2026-10-22.** Every paired test
today treated its observations as independent: n=60 for metric 2, n=1368 for
metric 1. They are not independent -- they are clustered in **three seasons**,
and F26's own per-season breakdown (+145.8 / +13.8 / -2.8) proved the effect
varies by cluster. The naive standard error is therefore too small and t too
large.

Cluster-robust variance for a mean over G clusters:
`Var = (G/(G-1)) * (1/n^2) * sum_g [sum_{i in g}(d_i - dbar)]^2`, evaluated on
**G-1 = 2 degrees of freedom**, where |t| must exceed **4.30** for p < 0.05.

| result | mean | naive t | **clustered t** | p | cluster 95% CI |
|---|---|---|---|---|---|
| **CHIPS (S43)** | **196.5** | 20.98 | **7.81** | **0.016** | [+88.2, +304.8] |
| model-legacy shared | 0.7 | 0.05 | 0.03 | 0.981 | [-114.0, +115.5] |
| model-legacy own | 7.8 | 0.51 | 0.16 | 0.885 | [-197.0, +212.6] |
| F26 mpc_H2 neutral | 52.3 | 3.52 | **1.11** | **0.382** | [-149.9, +254.4] |
| F26 mpc_H2 model_xp | 30.9 | 2.34 | **0.93** | **0.449** | [-111.1, +172.8] |
| F28 market K=40 | 5.7 | 2.77 | **1.38** | **0.302** | [-12.0, +23.3] |

**S44 and S41 are WITHDRAWN.** F26 and F28 were reported as rescued on naive
t-values. Clustered, neither is established. S44 already flagged F26 as 2/3 by
season; clustering is the formal statement of that same objection, and it
applies to F28 too.

**S43 (chips) SURVIVES** at p = 0.016. It is the ONLY finding of 2026-10-22
that withstands proper analysis.

**S42 (no model-legacy gap) is unaffected** -- it was null naively and is null
clustered, now with an honest interval.

### What this says about the instrument work

Metric 1 and metric 2 did exactly what they were built for: they removed the
WITHIN-season fork noise, taking the MDE from 123 to 13.6. That is real and the
calibration holds. **But pairing cannot manufacture between-season
replication.** With G = 3 the bar is |t| > 4.30, which only an enormous effect
clears -- and chips is the only candidate we have found.

**O49 is therefore not merely the next priority, it is the binding constraint
on every remaining question**, and it is BLOCKED: xG/xA begin at 2022-23 GW16
(64.1% of that season, 0% before it), and the rate model targets those
quantities. Extending the holdout set backwards requires an expected-stats
source for older seasons, not just more FPL rows.

**Standing rule, R32: report cluster-robust statistics whenever observations
are grouped by season, which on this project is always.** The naive SE answers
"would this arm win again on these three seasons", which nobody is asking. The
clustered one answers "would it win on a new season", which is the only
question that matters.

---

## S46 / M25 — ten seasons of data, and three process failures getting there, 2026-10-22

### S46 — the holdout set goes from 3 to 9

`fpl2/fpl2/legacy_seasons.py` now adapts **2016-17 .. 2021-22** (140,308 rows,
six seasons, each with 20 teams, 38 gameweeks and **zero null join keys**) from
the public FPL exports, joined by an EXACT `element -> code` map out of
`players_raw.csv`. No name matching, so the Mendy class of error cannot occur
on this path. With the shipped file that is **ten seasons, 2016-17 .. 2025-26**.

| | before | after |
|---|---|---|
| seasons | 4 | **10** |
| usable holdouts | 3 | **9** |
| cluster bar (R32) | \|t\| > 4.30 | **~2.31** |

That is the constraint M24/S45 identified as binding on every remaining
question, substantially relieved.

**Understat** supplies per-match xG back to 2014-15 and is joined by
`fpl2/fpl2/understat.py`: same date, same club, assignment not lookup, with
minutes agreement in the score. Measured on 2022-23 where both sources exist
(n=7,217): **xG ratio 1.030, spearman 0.9910** -- the same quantity. **xA ratio
1.231, spearman 0.690 -- a DIFFERENT quantity**, stable across three
independent join constructions, so it is the source and not the matching.

**FBref is NOT a usable alternative.** `soccerdata` exposes only
`standard / keeper / shooting / playing_time / misc` for it, there is no
`passing` table, and even `shooting` returns zero xG columns. The Expected
groups are unreachable. The only working FBref path on this project remains the
manual paste in `external.py`.

### M25 — three process failures in one stretch

**1. A 404 written to disk and parsed as data.** `teams.csv` does not exist for
2016-17..2018-19. `curl -sS -o file URL` wrote the body -- the literal string
`404: Not Found` -- into each file, which pandas then parsed as a one-column
frame. The adapter failed with `KeyError: 'id'`, naming nothing useful.
**A file existing is not a file being real: check the status, not the path.**
Resolved by dropping teams.csv entirely and taking team identity from
`players_raw`'s `team_code`, which is stable across seasons.

**2. Module state used as a loop variable.** The validation script assigned
`ls.SEASONS = (s,)` inside a loop, so a later `load_all()` saw a 1-tuple.

**3. A self-comparison that returned ratio 1.0000, correlation 1.0000.** The
FBref check auto-detected "xG-like" columns and matched `opta_xg` -- a column
of MY OWN aggregate -- so it compared FPL against FPL. This is R14 again. It
was caught only because perfect agreement between two providers is impossible;
the diagnostic had already printed `relevant cols: ['team','player']`, stating
plainly that no FBref xG column existed, and that signal was walked past.
**When a sanity line says the thing you need is absent, stop.**

### Deliberately NOT guessed

Six `team_code`s (25, 38, 80, 88, 97, 110) belong to clubs relegated before
2022-23 and never promoted since, so no source we hold names them. Season
patterns narrow them to pairs -- 25 and 88 both appear in 2016-17 only -- but
do not resolve them. They are labelled **`T<code>`** rather than guessed. The
label only has to be consistent; the Understat join matches clubs by
fixture-date pattern, not by name.

---

## S47 — Understat features vs FPL features: NO EFFECT, and the reason matters

`fpl2/run_us_features.py`. The best-powered test this project has run.

| | today's earlier tests | this one |
|---|---|---|
| holdout seasons (G) | 3 | **8** |
| cluster bar (R32) | \|t\| > 4.30 | **2.36** |
| paired observations | 1,368 | **3,030** |

Arms differ ONLY in the feature source. `fpl` uses Opta `expected_goals`;
`understat` uses `us_xg` across all ten seasons plus shots, key passes,
`xg_chain` and `xg_buildup`, which have no FPL equivalent (100 features
against 128).

| | mean | t | p | 95% CI |
|---|---|---|---|---|
| naive | +1.6 | 0.68 | | |
| **clustered** | **+1.6** | **0.70** | **0.509** | **[-3.7, +6.8]** |

**Not significant, and bounded.** This is not a failure to detect: the effect is
confined to a few points either way.

**Per season, and the pattern is the one that has burned this project all day:**

| | | | |
|---|---|---|---|
| 2018-19 | -0.8 | 2022-23 | +2.4 |
| 2019-20 | -1.9 | **2023-24** | **+16.5** |
| 2020-21 | +1.6 | 2024-25 | -3.1 |
| 2021-22 | -1.5 | 2025-26 | -0.7 |

Seven seasons inside +/-3.1 and one at +16.5. **At G=3 that single season could
have produced a "significant" result; at G=8 it cannot.** This is the first
occasion on this project where the extra clusters EARNED their keep by
preventing a false positive rather than by retracting one after the fact.

### The genuinely informative part

**In 2018-19 .. 2021-22 the FPL arm has NO xG AT ALL** -- Opta figures begin in
2022-23. Four seasons where that arm is entirely blind on the attacking side,
and the differences are **-0.8, -1.9, +1.6, -1.5**.

**Giving the model xG where it previously had none is worth nothing
measurable.** That is a far stronger statement than "Understat approximates
Opta well", and it converges with everything else measured: S27 (squad
construction does not propagate), S29 and S33 (fixtures carry no ranking
signal), and the seven forecast nulls of the re-run. **The xG component -- the
quantity this entire component architecture is organised around -- contributes
less than the noise floor.**

`USE_UNDERSTAT_FEATURES` stays **False**. The Understat pipeline is kept: it is
what makes ten seasons usable, and ten seasons is what made this test decisive.

---

## S48 — COMPONENT ABLATION: the model is a minutes predictor, 2026-10-22

`fpl2/run_ablation.py`. Metric 1, 8 holdout seasons, season-clustered (bar
|t| > 2.36). Each component replaced by the per-position mean of the REALISED
quantity over the TRAINING seasons only, so an ablation cannot leak.

| pooled arm | mean | t | p | 95% CI | verdict |
|---|---|---|---|---|---|
| no_goals | **+14.6** | 1.49 | 0.180 | [-8.6, +37.9] | no effect |
| no_assists | +2.4 | 0.88 | 0.406 | [-4.0, +8.8] | no effect |
| no_bonus | -4.6 | -3.17 | 0.016 | [-8.0, -1.2] | suggestive |
| no_saves | -0.3 | -0.34 | 0.745 | [-2.7, +2.0] | no effect |
| no_cleansheet | -9.0 | -1.10 | 0.308 | [-28.2, +10.3] | no effect |
| no_defret | -0.1 | -1.00 | 0.350 | [-0.5, +0.2] | no effect |
| no_minutes | -19.2 | -0.91 | 0.392 | [-69.0, +30.6] | no effect |
| **minutes_only** | **+0.3** | **0.02** | **0.988** | [-44.2, +44.8] | **no effect** |

**`minutes_only` is the headline. Flatten goals, assists, saves, clean sheets,
bonus and defensive returns -- keep ONLY the minutes hierarchy -- and the model
performs identically (+0.3, p = 0.99).** The entire rate architecture
contributes nothing measurable to the decision.

### Per position -- and this is what rescued the result

| component | GK | DEF | MID | FWD |
|---|---|---|---|---|
| no_goals | -0.1 | -1.4 | +4.6 | **+19.1** |
| no_assists | -0.1 | -1.7 | +1.8 | +3.4 |
| no_bonus | -0.1 | -1.7 | -1.3 | +1.2 |
| no_saves | -0.3 | 0.0 | 0.0 | 0.0 |
| no_cleansheet | +5.0 | -11.0 | -1.4 | 0.0 |
| no_defret | 0.0 | -1.2 | +0.5 | +0.7 |
| **no_minutes** | **+12.1** | -5.7 | **-37.8*** | **-31.1*** |

**The pooled `no_minutes` arm reads "no effect" at p=0.39 and that is an
AGGREGATION ARTEFACT.** Minutes matter enormously for midfielders and forwards
(-37.8 and -31.1, both significant) and NEGATIVELY for goalkeepers (+12.1) --
keepers play 90 or 0, so there is nothing to predict and modelling it adds
noise. Averaging those gives zero. **The per-position split was the user's
suggestion; without it the single real component in the model would have been
recorded as contributing nothing.**

**The goal model is ACTIVELY HARMFUL for forwards: +19.1 from removing it.**
Replacing each forward's predicted goal rate with the position average IMPROVES
XI selection. This is S47 from a second direction -- the xG component is not
merely neutral, it is counterproductive exactly where it is meant to work
hardest. S20's Haaland case was a symptom of this, not an exception to it.

**Multiplicity, stated plainly:** 28 per-position cells at alpha=0.05 expect
~1.4 false positives; two are starred. Both are the SAME component in the two
positions where minutes genuinely vary, which is a coherent mechanism rather
than scattered noise. `no_bonus` at p=0.016 does NOT survive Bonferroni across
8 pooled tests (0.05/8 = 0.006) and is recorded as suggestive only.

### What this means for the project

Months went into the rate layer -- conversion factors, ceilings, Poisson GLM
versus GBDT, per-position fits, xG sourcing. **S48 says none of it reaches the
decision.** It also explains every null of 2026-10-22: F24-F33 were tuning
components that do not propagate, which is why mechanisms kept confirming while
points never moved (R31, five occurrences).

The honest reconstruction of what this model is: **a minutes predictor for
midfielders and forwards, plus FPL's scoring rules.** Everything else is
decoration, and the goal-rate layer is worse than decoration for forwards.

**O50:** build the minimal model -- minutes hierarchy plus position-mean rates
-- and test it against the full one on metric 1 and metric 2. If it matches, it
is simpler, faster, and has far less surface area for the kind of data bug M20
turned out to be.

---

## S49 — the rate layer matters for TRANSFERS, not for line-ups, 2026-10-22

`fpl2/run_o50.py`. `ComponentModel(mode=...)` -- "full" (shipped), "minimal"
(rates -> per-position constants, team model kept), "strict" (clean sheets
flattened too, == S48's `minutes_only`). The rate layer is NEVER FITTED in the
latter two, which is a stronger construction than S48's ablation of a trained
model's outputs.

| | metric 1 (XI+captain, path-free) | metric 2 (with transfers) |
|---|---|---|
| minimal | **-11.8**, t -0.65, p 0.535 | **-61.2**, t -2.41, **p 0.047** |
| strict | **-1.4**, t -0.08, p 0.942 | **-66.1**, t -2.45, **p 0.044** |
| fit time | 210s -> 78s, **2.7x faster** | |

**The two instruments disagree, and the disagreement is the finding.** Metric 1
fixes the squad and measures only XI and captain choice; metric 2 lets the
model make 38 gameweeks of transfer decisions. **The rate layer contributes
nothing to picking an XI from a given squad, and does contribute to deciding
which players to own.**

**S48's headline is therefore QUALIFIED.** "The model is a minutes predictor;
the rate layer contributes nothing" is true FOR LINE-UP SELECTION and false for
transfers. S48 only ever tested metric 1 -- a limitation stated when it was
built, and the reason metric 2 was included here.

It also re-reads S48's most striking cell. "+19.1 from deleting the forward
goal model" is a statement about XI CHOICE. The forward goal model may still
earn its place when deciding who to buy, which is a different decision and the
one metric 2 covers.

**Significance, stated honestly:** p = 0.047 and 0.044 against alpha = 0.05,
with CIs reaching -1.2 and -2.4. Marginal. Neither survives Bonferroni across
the four tests here (0.05/4 = 0.0125). Recorded as **SUGGESTIVE, not
established**.

**NOT SHIPPED.** `mode="full"` remains the default. The 2.7x speedup and the
reduced surface area are real -- `rates.py` is where M20 hid in three separate
places -- but a consistent -61 to -66 on the instrument that includes transfers
is the wrong thing to trade for convenience.

---

## S50 — chips CONFIRMED on eight seasons, and S43's magnitude corrected, 2026-10-23

`fpl2/run_chips10.py`. Metric 2, 15 restarts x 8 seasons, paired on squad,
season-clustered.

| | mean | t | p | 95% CI |
|---|---|---|---|---|
| naive | +119.8 | 10.26 | | |
| **clustered** | **+119.8** | **3.04** | **0.0188** | **[+26.6, +213.0]** |

Bar at G=8 is |t| > 2.36. **CONFIRMED** -- the first finding this project has
established on eight independent seasons.

| | | | |
|---|---|---|---|
| 2018-19 | +44.1 | 2022-23 | +14.9 |
| 2019-20 | **-49.9** | 2023-24 | +244.3 |
| 2020-21 | +139.5 | 2024-25 | +259.4 |
| 2021-22 | +197.0 | 2025-26 | +109.2 |

**S43's +196.5 is CORRECTED to +119.8, a 40% reduction.** S43 measured three
seasons which happened to include two of the strongest in the record (+244 and
+259). This is the single-season-driver pattern once more -- and it appeared in
the ONE finding that had survived everything else, the number on which every
practical recommendation rested. **Re-measuring it was the right call and it
moved the answer.**

The interval is wide: chips are worth **somewhere between +27 and +213 a
season, best estimate ~120**. Seven of eight seasons positive, one negative.

**It remains an order of magnitude larger than every other lever measured on
2026-10-22**, all of which fell between -5 and +6.

### Closing position, 2026-10-22/23

ONE finding survives two days of testing: **play the chips.** Everything else
measured null on instruments that can now resolve 14 points where the old one
needed 123.

The rest of the value is negative knowledge, and it is worth having: nine
refuted experiments confirmed as genuine nulls rather than measurement
failures; four published findings retracted (S12 magnitude, S32, S33, S34); two
rescues withdrawn under clustering (F26, F28); one headline qualified (S48 by
S49); and one correction to the sole survivor (S43 by S50).

**For the live season:** four chips expire at GW19, none played, worth ~120
points at the clustered estimate -- which alone covers the user's -79 deficit.

---

## F34 / S51 — ownership weighting REFUTED, and it fails backwards, 2026-10-23

`fpl2/run_template.py`. Prompted by the user's objection, which was correct:
chips at +120/season are ~3.2 pts/gw, so over his seven gameweeks they explain
~22 of a 79-point deficit. The rest is captain picks and a squad that does not
hit -- and **our model shares that blind spot exactly**, having captained
B.Fernandes in GW4-6 for 1,1,2 while he captained the same player in the same
weeks for 2,2,1 and legacy did it in 3 of 4.

This is the first test on this project to measure RANK rather than points:
`beat%` = share of gameweeks above the crowd's template score.

| lambda | total | beat% | weekly sd | squad own% |
|---|---|---|---|---|
| 0.0 | 1873.8 | **0.323** | **16.77** | 13.9 |
| 2.0 | 1872.8 | 0.310 | 16.81 | 19.4 |
| 5.0 | 1890.8 | 0.303 | 17.10 | 23.8 |
| 10.0 | 1894.7 | 0.311 | 17.45 | 27.3 |
| 20.0 | 1892.6 | 0.298 | 17.49 | 29.2 |

| vs lambda=0 | d total | p | d beat% | p | d sd |
|---|---|---|---|---|---|
| 5.0 | +17.0 | 0.329 | **-2.03** | **0.042** | +0.33 |
| 20.0 | +18.8 | 0.546 | -2.54 | 0.189 | +0.71 |

**The mechanism works and every predicted benefit fails to appear.** Mean squad
ownership moves 13.9% -> 29.2%, so the objective is doing what it was told.
Season total does not move significantly. **beat% gets WORSE** -- the only cell
near significance is -2.03 at p=0.042, in the wrong direction. **And sd RISES**
(16.77 -> 17.49) when the entire argument was that template squads reduce
variance.

**S26's reading is therefore wrong as a prescription.** Our squads being
high-variance and low-ownership is real; buying ownership does not fix it.
Whatever makes the crowd's score stable is not reproduced by holding the
players the crowd holds.

**R33: a mechanism confirmed is not a benefit delivered -- and it may deliver
the opposite.** This is the sixth occurrence of the R31 pattern, and the first
where the targeted metric moved AGAINST the hypothesis while the mechanism
plainly worked.

### Two-day closing position

Fifteen things measured on calibrated instruments. **One survives: chips,
+120/season [+27, +213], 7/8 seasons, p = 0.019.**

For the user's actual deficit -- captaincy and squad -- **this project has
found nothing that helps.** Not the forecast (S47, S48), fixtures (S29, S33),
planning (F26), model family (S39), nor ownership (S51). The only thing that
beat our model, legacy and the user simultaneously was the crowd captaining
Haaland every week, which is not a model insight.

---

## M26 — the model forecast ZERO goals and ZERO assists on 5 of 8 folds, 2026-10-23

Found while scoping a from-scratch rebuild (O51). Not a tuning question: a
whole component of the architecture was silently absent from most of the
evidence this project has been deciding on.

**The mechanism.** `rates.RATE_TARGETS` maps `xg_per90 -> expected_goals` and
`xa_per90 -> expected_assists`. FPL publishes neither before 2022-23. A
holdout fold trains on seasons STRICTLY BEFORE the holdout, so:

| holdout | train rows (mins>=20) | xG rows | xA rows | us_xg rows | goal / assist model |
|---|---|---|---|---|---|
| 2018-19 | 18,069 | **0** | **0** | 17,425 | **no / no** |
| 2019-20 | 27,083 | **0** | **0** | 26,327 | **no / no** |
| 2020-21 | 36,292 | **0** | **0** | 35,396 | **no / no** |
| 2021-22 | 45,080 | **0** | **0** | 44,047 | **no / no** |
| 2022-23 | 53,730 | **0** | **0** | 52,536 | **no / no** |
| 2023-24 | 62,902 | 5,766 | 5,766 | 61,586 | YES / YES |
| 2024-25 | 72,196 | 15,060 | 15,060 | 70,771 | YES / YES |
| 2025-26 | 81,718 | 24,582 | 24,582 | 80,207 | YES / YES |

`RateModel.fit` skips a target at `ok.sum() < 200`; `predict` initialises every
output column to `0.0` and only overwrites it when a model exists. **So on
2018-19..2022-23 the shipped model predicts that every player in the league
scores no goals and makes no assists.** `pred_goals_per90 = pred_xg_per90 x
conversion = 0`. Verified by fitting folds 2019-20 and 2022-23 and listing
`RateModel.models`: `{GK: [bonus, saves, yellow], DEF/MID/FWD: [bonus,
yellow]}`. Fold 2024-25 has `xg_per90` and `xa_per90` in all four positions.

### What this does to S48

**S48 ablated components that were already zero on 5 of its 8 folds.**
Replacing an all-zero goal forecast with the per-position training mean is not
an ablation, it is an UPGRADE -- which is the straightforward reading of
`no_goals = +14.6` pooled and `no_goals@FWD = +19.1`. The headline "the model
is a minutes predictor wearing expensive decoration" is literally true of the
code as it ran, and it is a statement about MISSING DATA, not about whether a
rate layer can help. **S48's interpretation is withdrawn; its measurements
stand.** S49 inherits the same qualification.

### What this does to S47

S47 swapped the xG SOURCE to `us_xg` and measured +1.6 [-3.7, +6.8]. It did
not swap the xA source, because there was no `_xa_source` to swap -- so the
Understat arm ALSO had no assist model on those five folds. S47 bounds the
value of adding xG alone; it never tested adding xA. Its conclusion is
narrowed, not retracted: the CI is tight and nothing here predicts a large
effect.

### The fix

`rates._xa_source()` added as the twin of `_xg_source()`, plus `_targets()`,
`_convert()`, `_ceiling_sources()` and `_is_expected()` so the resolved source
reaches the TARGETS, the CONVERSION denominators and the CEILINGS -- three
places that each hardcoded `expected_assists`. Gated on the existing
`features.USE_UNDERSTAT_FEATURES`, so the default path is unchanged: verified
by re-fitting folds 2019-20 and 2022-23 with the flag off and getting the
identical (broken) model list, and 81/81 tests green.

With the flag ON, all eight folds now fit `xg_per90` AND `xa_per90` in all
four positions.

**How it hid for so long.** The project's holdouts were 2023-24..2025-26 until
2026-10-22 -- the three folds that DO have Opta data. Extending to ten seasons
(S46) is what put five blind folds into every measurement, and the ablation
built to interrogate the rate layer (S48) was the first thing to run on them.
**The extra seasons did not just add power; they changed what was being
measured, and nothing checked that.**

### Confirmed at the OUTPUT, on every fold, with a positive control

The table above is an argument from training-row counts. This is the model's
actual output. `run_bakeoff.py` prints the largest predicted goal and assist
rate anywhere in the holdout, every fold:

| holdout | max pred_goals/90 | max pred_assists/90 |
|---|---|---|
| 2018-19 | **0.0000** | **0.0000** |
| 2019-20 | **0.0000** | **0.0000** |
| 2020-21 | **0.0000** | **0.0000** |
| 2021-22 | **0.0000** | **0.0000** |
| 2022-23 | **0.0000** | **0.0000** |
| 2023-24 | 0.6057 | 0.3489 |

Not "small". Not "poorly fitted". **Exactly zero for every player in the
league, across 21,134 rows in the first fold alone** -- and then nonzero the
moment Opta data enters the training window. The check can fail and does fail,
in precisely the five folds predicted and no others, which is what separates a
control from a reassurance (R26).

### The same audit on the other components -- clean

Checked, because a defect of this shape is rarely alone:

| component | column absent early | behaviour |
|---|---|---|
| `minutes.MinutesModel` | `starts` (none before 2022-23) | **handled.** Detects it, sets `p_start = None`, falls back to `p_sixty`, and says so in a comment. |
| `team.TeamModel` | `expected_goals_conceded` | **handled.** `use_xgc = notna().mean() > 0.5`, else the target falls back to realised `conceded`. |
| `rates.RateModel` defensive | `defensive_contribution` (2025-26 only) | **handled by design.** Refit within-season on strictly earlier gameweeks. |
| `rates.RateModel` xG/xA | `expected_goals`/`expected_assists` | **NOT handled.** `continue`, leaving the prediction at its 0.0 initialisation. |

Three of the four fall back to a weaker but sensible quantity and one of them
documents it. The fourth falls back to a number that is not merely weaker but
false. **The difference is not sophistication, it is that `continue` inside a
loop over targets produces no object to inspect and no message.**

**R34: when a fold's training window moves, re-check which models actually
fit.** `usable()` filters features per fold and `fit` skips targets per fold.
Both are silent, both are correct in isolation, and together they can empty an
entire component without raising anything. A fitted model's `.models` keys are
one line to print and were never printed.

---

## M27 — S47 is RETRACTED. The ceiling zeroed the predictions it was capping.

S47 published **+1.6 [-3.7, +6.8], p 0.509** for Understat features and
concluded "giving the model xG where it previously had none is worth nothing
measurable". `USE_UNDERSTAT_FEATURES` was left **False** on that basis.

**Re-measured on the identical instrument -- K=10, the same 8 holdouts, seed=1
neutral squads, season-clustered -- the answer is +47.7 [+14.2, +81.2],
p 0.0119, winning 8 of 8 seasons.**

Two independent routes agree to four significant figures:

| | mean | t | p | 95% CI |
|---|---|---|---|---|
| S47 as published | +1.6 | 0.70 | 0.509 | [-3.7, +6.8] |
| fresh re-implementation (`run_bakeoff.py` family `s47`) | **+47.7** | 3.37 | 0.0119 | [+14.2, +81.2] |
| **S47's OWN script, re-run today** | **+47.7** | **3.37** | **0.0119** | **[+14.2, +81.2]** |

The harness was never the problem, which is why reading it found nothing.

### The defect, located and verified

`rate_caps` read the module constant `CEILING_SOURCES`, which hardcodes
`xg_per90 -> "expected_goals"`. With `USE_UNDERSTAT_FEATURES` on, the goal
model was FITTED on `us_xg` and then CLIPPED to a ceiling measured from
`expected_goals` -- a column that is entirely NaN before 2022-23. The ceiling
came out **0.0**, and `predict` applies it:

```python
ceiling = cap.get(name)
if ceiling is not None and np.isfinite(ceiling):
    pred = np.minimum(pred, ceiling)        # 0.0 is finite
```

Measured directly:

| fold | position | xG ceiling, pre-M26 | post-M26 |
|---|---|---|---|
| 2019-20 | MID | **0.0** | 0.495 |
| 2019-20 | FWD | **0.0** | 0.830 |
| 2022-23 | MID | **0.0** | 0.612 |
| 2022-23 | FWD | **0.0** | 0.863 |
| 2024-25 | MID | 0.426 | 0.628 |
| 2024-25 | FWD | 0.771 | 0.989 |

**S47's Understat arm fitted a working goal model and then multiplied its
output by zero.** Both arms predicted no goals for anybody, the comparison was
between two blind models, and +1.6 is what two blind models differ by.

Note the last two rows: even on folds WITH Opta data the old code capped a
`us_xg`-trained model at an `expected_goals`-derived ceiling, ~32% too low.
The bug bit on every fold; it was merely catastrophic on five.

### Same root cause, third location

M26 found expected-stat columns read by name without checking fold
availability in the TARGETS. This is the same mistake in the CEILINGS, and
`conversion_factors` was the third. All three are fixed by the same patch
(`_targets`, `_convert`, `_ceiling_sources`, `_is_expected`), which is why the
Understat arm went from worthless to +47.7 without any change to the model.

**R35: a clip is a silent multiply-by-zero waiting to happen.** `np.minimum`
with a ceiling of 0.0 destroys a prediction and raises nothing; `0.0` is
finite, so the guard admitted it. Any bound derived from data must assert that
the data it was derived FROM exists.

**R36: when a result cannot be reproduced, run the original artefact before
theorising.** Two careful readings of S47's harness against a fresh
implementation found nothing, because the harness was correct. Running it took
ten minutes and localised the defect immediately.

---

## S52 — THE BAKE-OFF: twenty arms, and the architecture question is a null, 2026-10-23

`fpl2/run_bakeoff.py` (fit, 5 families x 8 seasons), `run_bakeoff_score.py`
(score). Prompted by the user: "with the new seasons we have, can we start
over and try to build a new model and lets see how it competes?"

**Pre-registered before any arm was scored:** metric 1, neutral fixed squads,
K=10, 8 holdouts, paired on (season, squad, gameweek), season-clustered
(G=8, bar |t| > 2.36). BETTER requires the clustered CI to exclude 0 AND the
point estimate to exceed +13.6, the instrument's MDE at this n (R24).

### The arms

Full factorial over architecture, learner, data, position handling, objective:

| family | arms |
|---|---|
| baselines | `b_price`, `b_form5`, `b_form10` |
| component | `m_full_us` (shipped after M27), `m_full_fpl` (pre-flip), `m_gbdt_fpl`, `m_gbdt_us`, `m_pool_us`, `m_s47_xgonly` |
| direct | `d_glm`, `d_hgb`, `d_xgb`, `d_hurdle`, `d_per90`, `d_xgb_q80`, `d_xgb_pos` |
| ensembles | `e_rank_mdl_xgb`, `e_rank_fpl_us`, `e_rank_mean_q` |

### THE RESULT, against the repaired reference `m_full_us`

| arm | mean | t | p | MDE | seasons | verdict |
|---|---|---|---|---|---|---|
| e_rank_mean_q | +8.0 | 0.96 | 0.371 | 23.5 | 5/8 | equivalent |
| d_xgb | +7.3 | 1.04 | 0.332 | 19.7 | 5/8 | equivalent |
| d_xgb_fpl | +4.9 | 0.65 | 0.538 | 21.3 | 4/8 | equivalent |
| d_hgb | +4.4 | 0.48 | 0.645 | 25.8 | 4/8 | equivalent |
| d_hurdle | +3.8 | 0.42 | 0.685 | 25.4 | 5/8 | equivalent |
| d_per90 | -0.5 | -0.07 | 0.949 | 20.7 | 4/8 | equivalent |
| m_gbdt_us | -2.4 | -0.32 | 0.762 | 21.3 | 3/8 | equivalent |
| d_xgb_q80 | -2.9 | -0.36 | 0.732 | 23.0 | 3/8 | equivalent |
| m_s47_xgonly | -7.8 | -2.97 | 0.021 | 7.4 | 0/8 | — |
| d_xgb_pos | -11.5 | -1.41 | 0.201 | 22.8 | 2/8 | equivalent |
| **m_pool_us** | **-17.4** | **-4.62** | **0.002** | **10.5** | **0/8** | **WORSE** |
| d_glm | -19.1 | -2.93 | 0.022 | 18.3 | 1/8 | WORSE |
| e_rank_mdl_xgb | -21.0 | -1.83 | 0.110 | 32.2 | 2/8 | — |
| e_rank_fpl_us | -36.6 | -3.40 | 0.011 | 30.1 | 1/8 | WORSE |
| **m_full_fpl** | **-55.5** | -3.56 | 0.009 | 43.7 | 0/8 | **WORSE** |
| m_gbdt_fpl | -56.4 | -4.12 | 0.004 | 38.4 | 0/8 | WORSE |
| b_price | -61.8 | -6.65 | 0.000 | 26.0 | 0/8 | WORSE |
| b_form10 | -61.8 | -2.13 | 0.071 | 81.2 | 1/8 | — |
| b_form5 | -69.3 | -2.18 | 0.066 | 89.2 | 1/8 | — |

**NOT ONE ARM OF NINETEEN BEATS THE REPAIRED COMPONENT MODEL.** Zero BETTER
verdicts. The best challenger is +8.0 at p = 0.371, inside the gate and inside
the noise. **The component architecture is not the problem and never was.**

### Four results worth keeping

1. **Per-position rates earn their place.** `m_pool_us` -- identical model,
   rate layer POOLED -- is **-17.4, p 0.002, MDE 10.5, 0/8 seasons**. One of
   the best-powered positive findings on this project, and it validates a
   design choice (`RateModel._groups`) that had never been tested. Splitting
   the DIRECT model does not help either (`d_xgb_pos` -11.5), so the answer is
   position-specific to the architecture, not a general rule. **F7's rejection
   of per-position models stands for direct models and is INVERTED for the
   component rate layer.**

2. **GLM vs GBDT is a null on repaired data.** `m_gbdt_us` -2.4, p 0.762,
   MDE 21.3. S12 claimed +194; S39 corrected it to ~21; on data where the rate
   layer actually exists it is zero. **S12 is superseded. The question is
   closed.** Note `m_gbdt_fpl` measured -0.9 earlier against the broken
   reference: the estimator choice was never going to matter while the targets
   were absent.

3. **The xA half of M26 is real and tightly measured.** `m_s47_xgonly`
   (us_xg but FPL xA) is **-7.8 with MDE 7.4** -- wiring `us_xa` is worth
   +7.8 on top of the xG fix.

4. **The baselines are -62 to -69.** Against the BROKEN reference the same
   arms measured "equivalent" (b_price +1.0, p 0.98). Same data, same
   instrument, reference repaired. That inversion is the clearest single
   statement of what M26/M27 cost.

### Where the loss lived: MID and FWD, through the ARMBAND

Measured against the pre-flip reference, two decompositions agree.

**Per position** (arm's signal for one position, reference for the other three):

| arm | GK | DEF | MID | FWD |
|---|---|---|---|---|
| d_per90 | -0.4 | +0.1 | **+47.8*** | +26.4 |
| d_xgb | +0.7 | +0.2 | **+45.5*** | **+32.6*** |
| m_full_us | +0.7 | -1.9 | **+41.5*** | +28.2 |
| m_gbdt_fpl (control, same broken data) | +2.2 | -2.1 | -0.6 | -2.5 |
| b_price | **-25.6*** | **-59.7*** | +21.4 | -2.7 |

Nothing at GK, nothing at DEF, everything at MID and FWD -- exactly the two
positions that score goals and assists, and exactly what a missing
goal-and-assist model predicts. The clean-sheet model was never broken and GK
and DEF read +-2.6 across every arm.

**Captain vs XI** (XI held on the reference, armband only; and the reverse):

| arm | captain | XI | sum | actual total |
|---|---|---|---|---|
| d_xgb | +49.7 | +12.4 | 62.1 | 62.9 |
| d_xgb_fpl | +49.9 | +10.7 | 60.6 | 60.5 |
| m_full_us | +49.3 | +6.5 | 55.8 | 55.5 |
| e_rank_fpl_us | +15.7 (t 4.44) | +3.3 | 19.0 | 19.0 |

Additive, which is a soundness check on the measurement. **Every repaired arm's
captain term sits in +45 to +50 regardless of architecture** -- component,
XGBoost, hurdle, per-90, quantile, per-position. That band is what fixing the
attacking layer buys through the armband, and no architecture exceeds it.
Three arms (`d_glm`, `m_pool_us`, `b_price`) pick a WORSE eleven and still win
overall on the armband alone.

**This closes the user's standing objection from 2026-10-22** -- "my captain
pick and my general squad were not hitting". The squad half was approximately
right; the captain half was broken, and the cause was M26.

### The per-season split, which is the whole interpretation

Pre-registered before the run: if M26 explains the gap, it must shrink on the
three folds where the component model HAS a rate layer.

| arm | 2018-19..2022-23 (no goal/assist layer) | 2023-24..2025-26 (layer present) |
|---|---|---|
| d_xgb | +95.5 | **+9.1** |
| d_xgb_fpl | +94.2 | **+4.9** |
| e_rank_mean_q | +95.5 | +10.9 |
| d_hgb | +89.1 | +11.8 |
| m_full_us | +84.8 | +7.3 |
| d_per90 | +81.1 | +12.0 |

An 8-9x collapse; several arms go NEGATIVE on 2024-25. **The +55 to +63
headline was five crippled folds averaged with three honest ones.** The
prediction was made before the numbers and it held.

---

### WHAT M26/M27 DID **NOT** BREAK — the live model

Stated loudly because every headline above overstates the practical gain.

| holdout | max pred_goals/90 | max pred_assists/90 |
|---|---|---|
| 2018-19 .. 2022-23 | **0.0000** | **0.0000** |
| 2023-24 | 0.6057 | 0.3489 |
| 2024-25 | 0.7308 | 0.3976 |
| 2025-26 | **0.7417** | **0.4106** |

**The live model has always had a working goal and assist layer.** A model
trained for 2026-27 sees Opta xG from 2022-23 onward -- roughly 33,000 rows.
M26 and M27 destroyed the HISTORICAL EVALUATION on five of eight folds; they
never touched the forecast actually being used to pick a team.

So the honest value of turning Understat on, per season:

| | gain |
|---|---|
| 5 broken folds | +84.8 |
| **3 repaired folds** | **+7.3** |
| trend within them | +15.6 -> +2.7 -> +3.5, **declining as Opta data accumulates** |

**+55.5 is the average over folds the user will never play. The live number is
~+7 and falling toward ~+3.** The flip is still right -- it is free and
positive -- but it is not worth 55 points this season and must never be quoted
as if it were.

**This also means M26 does NOT explain the live underperformance.** The
2026-27 model captained Bruno over Haaland in GW4-6 *with a working rate
layer*. S20 stands, and is now a sharper question: not "the model cannot see
goals" but "the model can see goals and still gets this wrong".

**R40: a defect's blast radius is not its headline number.** The same bug was
worth +85/season on folds nobody plays and +3 on the fold that matters.
Always report the effect on the configuration that will actually run.

---

## S53 — THE OPTIMISER RACE: transfers null, bench weight null, 2026-10-23

`fpl2/run_opt_bakeoff.py`, `run_opt_bakeoff2.py`, `run_opt_bakeoff2_combine.py`.
User: "also we should look at ways we can improve the optimizer the same way we
are doing for the model." Signal held FIXED across every arm, so nothing here
is confounded with S52.

### Captaincy -- and the reason to re-run it on a repaired signal

| rule | on BROKEN signal | on REPAIRED signal |
|---|---|---|
| cap_xgb_mean | +49.7, p 0.010, 7/8 | **+0.6, p 0.909, 5/8** |
| cap_q80 | +46.6, p 0.014, 6/8 | **-2.6, p 0.582** (MDE 12.5) |
| cap_upside_05 | +17.1, p 0.022 | **-5.8, p 0.133** |
| cap_upside_03 | +11.2, p 0.023 | **-3.3, p 0.347** |
| cap_upside_10 | +12.5, ns | **-16.5, p 0.018, 0/8** |
| cap_premium | +29.8, p 0.095 | **-20.3, p 0.024, 1/8** |
| cap_form5 | +21.9, ns | **-27.6, p 0.022, 1/8** |
| cap_safe | -1.7 | -5.6, p 0.054 |

**`argmax(xp)` is the correct captain rule. All seven alternatives are null or
significantly worse.**

`cap_xgb_mean` collapsing +49.7 -> +0.6 is the whole story: once the signal has
a goal layer, choosing the armband with XGBoost is worth nothing over choosing
it with the component model. The +49.7 was a MODEL difference measured through
the armband, because that is where `argmax` concentrates it.

**F9 / O12 is CLOSED.** The ledger flagged variance-adjusted captaincy as
"highest-value reopen on the board". On the broken signal it looked alive at
p ~ 0.022; on the repaired signal both doses are null and the strongest
(lambda=1.0) is significantly NEGATIVE at 0/8. F9's original rejection was
right.

**`cap_premium` is REFUTED** (-20.3, 1/8). "Captain the most expensive player"
is worse than argmax. The crowd captaining Haaland was not a better heuristic;
our model simply could not see he would score, because it predicted nobody
would.

**The control earned its keep.** `cap_q80` changes BOTH the model and the
functional; `cap_xgb_mean` was added as the same-model control. `cap_q80 -
cap_xgb_mean = -3.1`: **the tail objective is worth nothing.** Without that
control a tail-aware armband would have been reported as a finding.

**R37: measure an optimiser change only on a signal you have verified.** Seven
captain rules were tested against a model that forecast zero goals for every
player on five of eight folds. Three came back at p < 0.025. Every one
inverted on the repaired signal. A decision rule cannot be evaluated through a
broken input, and the failure is not conservative -- it manufactures
significant results in the wrong direction.

### Transfers -- a genuine null with real power

| arm | mean | p | MDE | seasons |
|---|---|---|---|---|
| gain_0.0 | +1.5 | 0.422 | **5.0** | 1/8 |
| gain_1.0 | -0.1 | 0.987 | **10.0** | 1/8 |
| gain_2.0 | +5.2 | 0.504 | 20.9 | 4/8 |
| mpc_h2 | +13.6 | 0.655 | **81.4** | 3/8 |
| mpc_h4 | +18.5 | 0.483 | **70.0** | 4/8 |

The transfer threshold `min_gain` is **settled null** -- MDE 5-10 against
effects of 0-5. The MPC arms are **NOT null, they are UNMEASURABLE**: point
estimates +13.6 / +18.5 against MDEs of 70-81, because MPC reroutes the whole
transfer path and the variance explodes. Consistent with F26's withdrawal
under clustering. Reported as unresolved, not as no effect (R31).

### Squad building

`bench_weight` null at every value (0.0, 0.25, 0.5; MDE 70-132). **This retires
S27's "bench_weight swings 338 points"** -- that was fork variance, as
suspected when the calibrated instrument was built.

Useful anchor from the absolutes: a squad held all season averages ~1850;
with transfers ~2095. **Transfers are worth ~245 pts/season.**

---

## M28 — the opening-horizon sweep is F10's leak, reproduced at larger magnitude

`fpl2/run_opt_horizon.py`. The only non-null in the optimiser race was
`opening_horizon`, so it was swept at eleven doses, path-free:

| h | 1 | 2 | 3 | 4 | 5 | 6 | 8 | 10 | 12 | 15 | 19 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mean | -159 | -130 | -107 | -68 | ref | +30 | +83 | +137 | +204 | +234 | **+313** |
| seasons | 1/8 | 1/8 | 2/8 | 2/8 | — | 5/8 | 5/8 | 7/8 | 6/8 | 7/8 | **8/8** |

h=19: t 4.52, p 0.003, CI [+149, +477], 8/8 -- the largest effect ever
measured on this project, perfectly monotone across all eleven doses.

**It is a leak, and the ledger already recorded it.** F10: *"Longer decision
horizon (H = 2..12). Leaky version said +196/season. Leakage-free: H=2-10 all
worse."* The appendix even labels the scripts "(F10, M1 — both leak)".

`simulate._opening_squad` averages the signal over gameweeks 1..h. But the
walk-forward xp for gameweek 15 is computed from form data through gameweek
14; at the gameweek-1 deadline that forecast cannot exist. Longer horizon =
more future information. **A perfectly monotone dose-response with no
saturation is the signature of a leak, not of a strategy** -- a real strategic
parameter has an optimum.

Caught before it was shipped or acted on, but it was presented to the user as
a finding first and retracted ten minutes later.

**R38: a dose-response that never saturates is a leak until proven otherwise.**
Real effects have optima; monotone-to-the-boundary means the treatment is
correlated with something that keeps increasing, and "how much of the future
can I see" is the usual candidate. R26 demands a negative control for the
information; this is its dose-response twin.

**R39: search the ledger for the PARAMETER, not just the hypothesis.** F10
tested this exact parameter and recorded it as a leak. The sweep was written
and run without looking, because it arrived as "the only non-null in the
optimiser race" rather than as "let us test the decision horizon".

---

## S54 — the rate CEILING is innocent. Mechanism confirmed, benefit zero, 2026-10-23

`fpl2/run_ceiling.py`. Hypothesis, formed from M27: `rate_caps` clips every
per-90 prediction at the 99th percentile of sustained player-season rates, so
it must bind precisely on the players who ARE the 99th percentile -- the same
set worth captaining. Proposed as the live-model explanation for S20.

### The mechanism is real and it is dramatic

Diagnostic on holdout 2024-25:

| player | weeks clipped | raw xG/90 | cap | lost goals/90 |
|---|---|---|---|---|
| **Mohamed Salah** | **32 of 32** | 0.904 | 0.628 (MID) | **-0.278** |
| Erling Haaland | 8 | 1.087 | 0.989 (FWD) | -0.090 |

Salah is clipped in **every gameweek of the season**; the model wants to rate
him 44% higher and is not allowed to. The ceiling fires on 0.38% of played
rows and those rows are the two best attackers in the league.

It is also doing necessary work: on holdout 2025-26 it caught the GLM
extrapolating to **2478 xG/90** for a player with almost no history. So the
test is a dose-response on `WINSOR_QUANTILE`, not a deletion.

### The benefit is zero, and the measurement is the tightest on this project

Metric 1, 8 holdouts, K=10, season-clustered, reference `ceil_p99` (shipped).
All five arms share ONE fit per season with only the caps swapped, and the
`ceil_p99` arm reproduced `m_full_us` **bit-identically on all 8 seasons**.

| arm | mean | t | p | 95% CI | **MDE** | seasons |
|---|---|---|---|---|---|---|
| ceil_p95 | -3.9 | -1.61 | 0.151 | [-9.7, +1.8] | 6.8 | 4/8 |
| ceil_p99 | reference | | | | | |
| ceil_p995 | +0.1 | 0.15 | 0.883 | [-0.9, +1.0] | **1.1** | 4/8 |
| ceil_p999 | +0.6 | 1.25 | 0.251 | [-0.6, +1.8] | **1.4** | 5/8 |
| **ceil_none** | **+0.8** | 1.55 | 0.164 | [-0.4, +2.0] | **1.4** | 5/8 |

**Deleting the ceiling entirely is worth +0.8 pts/season against an MDE of
1.4.** Not "too small to detect" -- detectable to within +-1.4 and measured at
+0.8. No inverted U, no dose-response, nothing. REFUTED.

### Why it does not matter, which is the transferable part

The ceiling changes a player's LEVEL. Every decision in this pipeline --
`best_xi`, `pick_captain` -- is `argmax`, which depends only on RANK. Clipping
Salah from 0.904 to 0.628 removes 0.278 goals/90 from his xP and leaves him
exactly where he was: the highest-rated midfielder in the league. The armband
does not move. A per-position cap compresses the top of each position
together, and the ordering within that compressed group is almost entirely
preserved.

**R41: a level effect cannot move a rank decision.** Before testing a change
that shifts predicted VALUES, ask whether it reorders anything. Clipping,
shrinkage, calibration and scaling are all level transforms; `argmax` is blind
to every one of them unless they cross two players over. This retires a whole
family of candidate explanations at once -- and it is why S48 found the entire
rate layer contributing nothing to line-up choice while S49 found it mattering
for transfers, where the budget constraint makes levels bind.

**Seventh occurrence of R31** (mechanism confirmed, benefit absent), and the
most clear-cut: the mechanism here is not subtle or marginal, it is Salah
clipped 32 weeks out of 32, and it is worth +0.8 +- 1.4 points a season.

**S20 remains open with a seventh route closed.** The live model has a working
goal layer (S52), its predictions are not being suppressed by the ceiling
(here), and it still preferred Bruno to Haaland in 2026-27 GW4-6.

---

## S55 — IS THERE ANYTHING TO EXPLAIN? A -79 start is a 1-in-10 event, 2026-10-23

The question that was never asked. Months of this project have hunted for a
defect to explain the user sitting ~79 points behind the FPL average after 7
gameweeks of 2026-27. Nobody measured how much a 7-gameweek stretch varies
when NOTHING is wrong. It was listed as an untried angle in the 2026-10-21
handover ("Variance check -- two bad weeks in seven is not obviously
abnormal") and never run.

Measured from `metric1_m_full_us.pkl`: 2,550 seven-gameweek windows, each one
a FIXED squad scored by a FIXED model. No transfers, no chips, no manager
decisions, no model error differences. Pure outcome noise.

| 7-gameweek total | |
|---|---|
| mean | 401.7 |
| **sd** | **60.0** |
| 10th percentile | 324.0 (**-77.7** vs mean) |
| 25th | 363.0 (-38.7) |
| 75th | 441.8 (+40.0) |
| 90th | 475.0 (+73.3) |

**A -79 point shortfall over 7 gameweeks is 1.32 sd. It occurs in 9.5% of
windows with the same squad and the same model** -- and +79 occurs in 8.4%,
so the distribution is near-symmetric and this is not a tail artefact.

And the directly relevant comparison, two squads over the SAME seven
gameweeks with the SAME model -- i.e. you against a rival manager:

| \|difference\| | median | 75th | 90th | 95th |
|---|---|---|---|---|
| | 40.0 | 70.0 | 105.0 | 128.0 |

**One pair of managers in five is 79 or more points apart after seven
gameweeks, from squad composition alone.** These squads make no transfers and
play no chips, so real managers diverge at least this much.

### What this means

**The premise of the entire investigation may be false.** There is very likely
nothing to explain. A -79 start is an ordinary draw, not evidence of a defect,
and every mechanism hunted for it -- S20's captaincy, S29/S33's fixtures,
S48's components, S51's ownership, S54's ceiling -- was searching for a cause
of something that happens one time in ten by chance.

It also explains the shape of the last three days: **mechanisms kept
confirming and benefits kept vanishing** (R31, seven occurrences) because the
thing being explained was noise, and noise has no mechanism.

**R42: before explaining a deficit, measure the distribution it was drawn
from.** The cost of skipping it here was months. One query against data
already on disk answered it in seconds. If an observation sits inside the
inter-decile range of its own null distribution, there is no finding to chase
-- and chasing it manufactures exactly the reactive decisions that turn
ordinary variance into real losses (S51: chasing ownership moved beat%
BACKWARDS).

**Caveat, stated:** these windows are fixed-squad model scores, not the user's
realised points against the live FPL average. They measure how much a
7-gameweek stretch varies in this competition, which is the quantity that
decides whether -79 is unusual. They do not prove the user's particular -79
contained no error -- only that it needs no error to occur.

---

## S56 — CONDITIONAL BONUS: a 122x mechanism that reorders nothing, 2026-10-23

`fpl2/run_bonus.py`. **The user's hypothesis, from watching the live season**,
and the sharpest one anyone has brought to this project: B.Fernandes was
forecast 5.7-7.1 every week while returning 2,23,2,2,2,1,1, and the model
RAISED him to 7.1 after the single haul. His attacking rates are not the
problem -- 2.66 xG and 1.50 xA for 3 goals and 1 assist is performing TO xG.
The gap is BONUS: predicted 1.055/90 against an actual ~0.43/90.

And bonus is overwhelmingly conditional. 105,659 played player-gameweeks, ten
seasons:

| condition | P(bonus>0) | E[bonus] |
|---|---|---|
| points (ex-bonus) <= 5 | 0.024 | 0.038 |
| points (ex-bonus) > 5 | 0.523 | **1.099** |
| no goal or assist | 0.041 | 0.071 |
| 1+ goal or assist | 0.509 | **1.089** |

Per position, per 90, from training data only:

| | GK | DEF | MID | FWD |
|---|---|---|---|---|
| with a return | 0.768 | 0.686 | **1.095** | **1.457** |
| without | 0.091 | 0.013 | **0.009** | 0.000 |

**A midfielder who returns earns 1.095 bonus per 90; one who does not earns
0.009. A ratio of 122.** `rates` fits a single flat marginal rate, so the model
predicts "probably blanks" and "collects bonus anyway" for the same player in
the same fixture.

### Measured: nothing

Metric 1, 8 holdouts, K=10, season-clustered, reference `bon_flat` (shipped),
which reproduced `m_full_us` bit-identically on every season.

| arm | mean | t | p | **MDE** | seasons |
|---|---|---|---|---|---|
| bon_cond | -1.8 | -1.49 | 0.179 | **3.3** | 2/8 |
| bon_scale | -1.9 | -2.31 | 0.054 | **2.3** | 1/8 |
| bon_hard | -6.9 | -2.80 | 0.026 | 6.9 | 1/8 |

All three NEGATIVE, with a dose-response pointing the wrong way: the harder
the conditioning, the worse. MDEs of 2.3-6.9 -- this is not a failure to
detect.

### Why, and it generalises R41

| arm | rank rho vs bon_flat | mean rank shift | top-1 changed |
|---|---|---|---|
| bon_cond | **0.9998** | 2.4 places | 5% |
| bon_scale | 0.9995 | 4.3 | 18% |
| bon_hard | 0.9998 | 2.7 | 0% |

**P(return) is a monotone function of predicted goals + assists, which is
already the dominant term in xp.** Multiplying bonus by P(return) is therefore
approximately a monotone transform of the score being ranked, and `argmax` is
blind to monotone transforms. The correction is real, the arithmetic is
right, and it moves the ordering by 2.4 places out of ~600.

**R43 (strengthens R41): a correction that is MONOTONE IN THE EXISTING SCORE
cannot reorder it, however large the correction is.** R41 covered level
effects -- clipping, shrinkage, scaling. This is the wider class: any
adjustment whose size tracks the thing already driving the ranking. Before
building such a fix, compute the rank correlation between the old and new
signal. It costs one line and would have retired both S54 and S56 before they
were built.

**Eighth occurrence of R31**, and the second today where a mechanism measured
at better than 100x delivers nothing.

**The over-prediction is still REAL.** Bruno's bonus forecast is wrong and the
fix makes it less wrong. It simply does not change which player the armband
goes on, because everyone's bonus moves the same way at once. **An error that
is shared across the pool is invisible to a decision that only compares within
it.**

---

## S57 — the opening horizon, measured honestly: SHORTER is better, 2026-10-23

`fpl2/run_horizon_honest.py`. M28 found the leaky sweep monotone to +312.8 at
h=19 and identified it as F10's leak. This is the leak-free version, with the
leaky arm kept alongside as a control.

  leaky_h   mean of walk-forward xp over GW1..h -- week k's forecast used form
            data through week k-1, which the GW1 deadline cannot have
  honest_h  mean of `project.project(from_gw=1, to_gw=k)` -- form FROZEN at
            GW1, opponent and venue from the published list, opponent strength
            rewound to GW1 by `_strength_as_of`

| h | leaky | honest |
|---|---|---|
| 1 | — | **+65.5** |
| 2 | — | +38.4 |
| 4 | — | +10.4 |
| 5 | reference | reference |
| 10 | +75.9 | -47.9 |
| 12 | +134.7 | **-69.1** (p 0.044) |
| 15 | +160.3 (p 0.013) | -64.1 |
| 19 | **+235.4, t 6.23, p 0.000, 8/8** | -49.7 |

Absolute season totals:

| | h=1 | h=5 | h=19 |
|---|---|---|---|
| leaky | **1690** | 1906 | **2141** |
| honest | **1690** | 1625 | **1576** |

**The two arms are IDENTICAL at h=1 -- 1690 and 1690 -- because one week needs
no projection, and then diverge in opposite directions.** Same code, same
squads, same scoring; the only difference is whether week k's signal was
allowed to know about weeks 1..k-1. **The leak is worth +235 points a season
and the honest effect is the reverse.**

F10 replicates exactly: "Leakage-free: H=2-10 all worse."

**`opening_horizon = 5` is probably too long.** The best honest arm is h=1
(+65.5), though at MDE 157 no single row clears the bar; the TREND is
monotone and unambiguous where the individual rows are not. This also
vindicates `build_wildcard.py`, which collapsed the horizon to one week on
S29's argument -- that choice is now supported by measurement.

**Caveat, pre-registered and still pointing the same way:** the honest arm's
target fixture frame comes from the realised season, so it knows about doubles
and blanks in GW1..h, which FAVOURS long horizons. It loses anyway.

---

## M29 — FOUR defects in the LIVE path that no backtest could see, 2026-10-23

Found because the user asked a question nobody had asked: *"are we sure that
every time we run this, we pull updated data from the past gws, or are we
still basing this on data from the first gws?"*

The holdout path and the live path are different code. Eight seasons of
clustered evaluation say nothing about the second.

| # | defect | severity |
|---|---|---|
| 1 | `run_live_glm.py:50` — `if LIVE.exists(): read_pickle(LIVE)`, **no freshness check ever** | latent; correct that day only because GW7 was still the last finished. One gameweek from serving stale data for ever |
| 2 | trained on **four** seasons — `data.load_raw()` without `extended=True` | real, cost unmeasured |
| 3 | live season joined **ZERO** Understat rows | **real and active** |
| 4 | `understat.attach` returns `panel.assign(us_*=NaN)` when a season joins nothing, **wiping columns already present** | real |

**Defect 3 is the serious one and it was caused by that morning's own fix.**
`load_raw` derives `kickoff` from `kickoff_time`; the live frame comes straight
from the API and never passes through it, so after the concat every live row
has `kickoff = NaT`. `build_panel` folds that into `kickoff_first`, and
`understat.join_season` matches teams BY FIXTURE DATE -- so the live season
matched nothing, silently. Defect 4 then turned that silence into damage.

**Consequence: turning `USE_UNDERSTAT_FEATURES` on -- worth +7/season on
holdouts -- would have made the LIVE forecast WORSE.** The model trains on ten
seasons carrying 28 Understat features and would have predicted a live season
where all 28 were NaN, imputed to the training median: every player handed
identical attacking-threat inputs. Coverage after the fix: **0.0% -> 99.4%**.

**R44: a backtest cannot validate the live path, because it does not run it.**
Every result in this ledger is computed by `model.walk_forward` over a panel
assembled by `data.build_panel(data.load_raw(...))`. The live forecast is
assembled differently -- API rows concatenated onto processed history -- and
that seam is invisible to all of it. Any switch that changes what the model
consumes must be re-verified ON THE LIVE PATH, by printing coverage of the
columns it touches, before it is trusted for a real decision.

**R45: cache by CONTENT, never by existence.** `if path.exists()` is not a
cache policy. The fix asks the API which gameweeks are finished and rebuilds
whenever the cache disagrees. Three lines, and it turns a silent staleness bug
into a printed line.

### A fifth, in the decision layer

`plan_gw.py` filtered the TRANSFER POOL for availability and not the squad
already owned, so Calvert-Lewin -- status `d`, 50%, foot injury -- kept his
full 3.98 xp and was selected in the XI. The user caught it. Now every held
player's xp is scaled by chance of playing; he reads 1.99 and benches, and the
no-transfer XI fell from an inflated 50.74 to 50.30.

**R46: availability is a property of a PLAYER, not of a transfer.** The model's
`p_appear` is learned from minutes history and cannot know today's news, so the
news has to be applied wherever a player is scored -- including the ones you
already own.

---

## S58 — CLUB CHANGE: the model carries a player's old club with him, 2026-10-23

**The user's hypothesis**, from his own squad: Elliot Anderson is recommended
on 180 points scored at Nottingham Forest and now plays for Manchester City;
Enzo Fernandez carries 9,812 Chelsea minutes into the same move. Six of his
fifteen players had changed club.

### The bias is real and it lives in the RECOMMENDATIONS

Ranking players by xp within each gameweek, 8 holdout seasons, bias = actual
minus predicted:

| xp rank | moved | stayed | gap | t | seasons |
|---|---|---|---|---|---|
| **top 10** | **-0.851** | -0.208 | **-0.818** | **-2.36** | **7/8** |
| 11-30 | -0.355 | -0.166 | -0.239 | -0.88 | 5/8 |
| 31-60 | -0.257 | -0.071 | -0.212 | -1.85 | 5/8 |
| 61+ | +0.081 | +0.045 | +0.028 | +1.06 | 2/8 |

**A top-10-ranked player who changed club is over-predicted by 0.85 points a
gameweek -- about 32 points a season.** The gradient across rank bands is
monotone and REVERSES SIGN outside the top 60: the bias exists precisely in
the players the model tells you to own, and nowhere else.

### The axis is TENURE, not the calendar -- which is why it was never found

The user asked whether the effect decays through the season. By calendar
gameweek it does not, cleanly:

| gameweeks | 1-5 | 6-10 | 11-19 | 20-29 | 30-38 |
|---|---|---|---|---|---|
| gap | -1.248 | -0.640 | -0.474 | **-1.161** | -1.091 |

It falls then returns, because **January signings reset the clock**. Keyed on
tenure instead it is clean and monotone:

| fixtures at current club | 0-9 | 10-24 | 25-49 | 50+ |
|---|---|---|---|---|
| bias | **-0.952** | -0.516 | -0.474 | **-0.140** |

**A 7x decay from fresh signing to settled player.** n = 2,283 in the settled
band, so the floor is well measured.

**R47: when an effect decays, find the clock it decays on.** Season-long
averages dilute this one ~7x, and the obvious diagnostic cut -- early season
versus late -- actively HIDES it, because the natural covariate (calendar
week) is a noisy proxy for the causal one (tenure). Two separate reasons this
survived eight seasons of clustered testing.

### Why the model cannot see it

`features.py` carries three club-aware columns -- `changed_club`,
`history_at_current_club_r5`/`_r10`, `fixtures_at_current_club` -- but after
about five games at a new club `history_at_current_club_r5` reads 1.0 and
stops flagging anything, while the **21 `*_career` columns carry the old
club's output undiscounted for ever**.

### Manager changes: UNTESTED, not refuted

The user extended the hypothesis to managerial change, which alters the
starting XI and the style. No manager data exists in the panel and
`soccerdata`'s readers do not provide appointments. A proxy -- rolling churn
in a team's starting XI -- came back null (high minus low churn **-0.139,
t -0.91, p 0.395, 5/8**) and is too blunt to settle anything: mean churn is
0.325, so a third of the XI changes every match from ordinary rotation, which
swamps the ~10 genuine upheavals a season. **Testing it needs real appointment
dates**, after which `fixtures_under_current_manager` is the same construction
as `fixtures_at_current_club`.

### Scope and honesty

The "top 10" cut was chosen AFTER seeing the 150+-points result, so it is
post-hoc; t = -2.36 sits exactly on the bar and p = 0.050 is as marginal as a
result gets. The stayers are over-predicted too (-0.208), so part of this is
general top-end optimism rather than a pure transfer effect.

**The treatment is tested separately (O57) and a diagnosis is not a fix** --
S54 and S56 both had confirmed mechanisms far larger than this one and
delivered nothing.

---

## S59 / O57 — the tenure shrink WORKS and is worth +1.2 pts/season, 2026-10-23

`fpl2/run_tenure.py`. The treatment for S58: shrink all 21 `*_career` features
toward their TRAINING position mean by tenure at the current club,
`w = n/(n+K)` with `n = fixtures_at_current_club`. K=0 is the shipped model
and reproduced `m_full_us` bit-identically on all 8 seasons.

### The gate — NULL

Metric 1, 8 holdouts, K=10 squads, season-clustered, bar |t| > 2.36:

| arm | mean | t | p | 95% CI | MDE | seasons |
|---|---|---|---|---|---|---|
| ten_K5 | +1.2 | 0.34 | 0.745 | [-6.9, +9.2] | 9.5 | 4/8 |
| ten_K10 | +1.0 | 0.40 | 0.704 | [-4.9, +6.8] | **6.9** | 5/8 |
| ten_K20 | +1.3 | 0.36 | 0.731 | [-7.1, +9.6] | 9.9 | 5/8 |
| ten_K40 | +1.5 | 0.47 | 0.650 | [-6.0, +9.0] | 8.9 | 5/8 |

Captain-only is the same story: -1.6 to +1.4 against MDEs of 4.2-6.0.

### The treatment DOES work -- and my first measurement of that said the opposite

| arm | moved | stayed | gap |
|---|---|---|---|
| ten_K0 (shipped) | -1.019 | -0.201 | **-0.818** |
| ten_K5 | -0.943 | -0.245 | -0.697 |
| ten_K10 | -0.919 | -0.264 | -0.655 |
| ten_K20 | -0.891 | -0.301 | -0.590 |
| ten_K40 | -0.861 | -0.336 | **-0.525** |

**Monotone in K, closing the targeted gap by 36%**, movers improving and
stayers giving a little back -- exactly the designed trade.

**The first version of this table showed the gap WIDENING, and it was an R29
violation of my own.** It ranked the top 10 by EACH ARM'S OWN xp, so the
shrink demoted movers out of the band and the arms were scored on different
populations:

| arm | movers in the top 10 |
|---|---|
| ten_K0 | 195 (6.4%) |
| ten_K40 | 138 (4.6%) |

Fixing the population on the shipped arm's ranking reverses the conclusion.
**R29 is in this ledger, written on 2026-10-21, and I broke it anyway** -- the
rule is easy to state and easy to miss, because ranking by the arm under test
is the obvious way to write the query.

### Why a working fix is worth 1.2 points

Top-10 movers are 6.4% of top-10 rows -- about 0.6 players per gameweek across
the whole league, so a given manager owns well under one at a time. Removing
36% of a -0.818 bias from a fraction of a player is worth roughly a point a
season, and the gate measures +1.0 to +1.5 against an MDE of 6.9. **The
arithmetic agrees with the measurement.**

**Eighth occurrence of R31, and a distinct variety of it.** S54's ceiling and
S56's conditional bonus were mechanisms that did not convert -- they moved the
ranking by two places out of six hundred. This one converts correctly: it
reorders, it demotes exactly the players it should, it closes the gap it
targeted. **The quantity is simply small.** "Confirmed mechanism, correct
treatment, measurable improvement in the targeted diagnostic, no points" is a
failure mode worth naming separately.

**R48: size the affected POPULATION before building the fix.** The bias was
-0.85 pts/gameweek, which sounds material, and the population carrying it was
0.6 players per gameweek league-wide. The product was always going to be ~1
point. One query -- how many rows does this actually touch -- would have
priced the ceiling before the experiment rather than after.

**NOT SHIPPED.** `features.py` is unchanged. The diagnosis (S58) stands and is
worth keeping: it explains why a top-10 recommendation who just moved clubs
underperforms his forecast, which is useful for a human reading the output
even when it is not worth encoding.

---

## S60 / O58 — TEAM PLAYING STYLE is worth nothing, and the shuffle proves it

`fpl2/style.py`, `fpl2/run_style.py`. **The user's observation**: every team
feature the model carries is an OUTCOME -- `team_scored_r5`,
`team_conceded_r10`, the opponent twins. None describes HOW a side plays. A
possession team working the ball into the box and a counter-attacking side
crossing from deep can score at identical rates and offer their forwards
completely different chances.

36 features from match-level FBref: possession, shots, shots on target, SoT%,
**goals per shot (quality separated from volume)**, crosses, interceptions,
tackles won, fouls -- at r5 and r10, for the team and the opponent.

| comparison | mean | t | p | 95% CI | MDE | seasons |
|---|---|---|---|---|---|---|
| style vs shipped | -3.1 | -0.70 | 0.507 | [-13.6, +7.4] | 12.4 | 3/8 |
| SHUFFLED vs shipped | -3.2 | -1.14 | 0.293 | [-9.7, +3.4] | 7.8 | 3/8 |
| **style vs SHUFFLED** | **+0.1** | **0.02** | **0.988** | [-9.1, +9.3] | 10.9 | 4/8 |

**The real features and the same features scrambled between teams perform
identically.** The information is worth +0.1 against an MDE of 10.9.

### Why the control is the whole result

Both arms lose the SAME -3.1 / -3.2 against the shipped model. That is the
price of adding 36 columns to the fit, paid equally whether or not they mean
anything. **Without the shuffle this reads as "team style costs 3 points a
season", which is true of the columns and false of the information.** R26
exists for exactly this and it has now earned its keep twice -- F16's
Championship priors and this.

### What was verified before the gate

* **Leak test with a working negative control.** Every style value equals the
  mean of STRICTLY EARLIER matches: 1,060 rows, 0 mismatches, while a
  deliberately unshifted version fails 1,034 times.
* **`sty_off` reproduces `m_full_us` bit-identically**, so the arms differ
  only in features.
* **Team mapping audited by eye**, all 20 names for 2024-25, after two earlier
  approaches failed (below).

### Three data defects found getting here

1. **FBref returns `team` as NaN for this entire league.** The game id reads
   `"2024-08-16 Manchester Utd-nan"`, the nan always being the row's own team.
   Recovered by pairing each fixture's two rows on reversed scoreline and
   reading each side's team off the other's `opponent`. Validated at 20 teams
   x exactly 38 matches for all ten completed seasons.
2. **Date-overlap team matching fails here.** Within a season all twenty clubs
   play on roughly the same Saturdays, so the sets barely discriminate -- the
   attempt mapped **Everton to Sunderland** at 0.62. The Understat join works
   on dates because PLAYERS have distinctive date sets; teams do not.
3. **`kickoff_first` is 0% non-null from 2022-23 onward**, so any date-based
   join silently drops four seasons. The style join uses match ORDER within a
   team-season instead.

**R49: a join key that works for one entity can be useless for another.**
Fixture dates identify a player and cannot identify a club, because every club
in the league shares a calendar. The method was carried over from the
Understat join without asking whether the discriminating power survived the
change of entity.

**Coverage, stated:** 95.2% of panel rows; 99-100% from 2019-20, but 76-89%
in 2016-19 because the legacy adapter left placeholder names (`Team 110`,
`Team 25`...) for six club-seasons it could not resolve. Those seasons are
training-only for the gate's holdouts.

**NOT SHIPPED.** `features.py` unchanged. `style.py` is kept: the puller, the
team recovery and the leak-tested rolling are reusable if a better style
question comes along.

---

## S61 / O59 — F4 CONFIRMED: more data still wins, but not monotonically

`fpl2/run_window.py`. **F4** said: *"Recency: train on the last X gameweeks
only. More data wins MONOTONICALLY. Best X beats 'all' in 1/3 seasons.
Rejected."* Re-run because F4 was G=3 on the instrument S37 proved unfit, and
because M26/M27 removed its confound: when F4 ran, the rate layer had no xG
target before 2022-23, so "more data" literally meant "more Opta data".
Understat now covers all ten seasons, so the comparison is clean.

Arms train on the last N seasons before the holdout. FEATURES are unchanged
across arms -- a rolling career mean is a property of the player, not of the
training window -- so only the rows the estimator fits on differ.

| arm | seasons | mean | t | p | 95% CI | MDE | wins |
|---|---|---|---|---|---|---|---|
| win_1 | 1 | -4.9 | -1.26 | 0.248 | [-14.0, +4.3] | 10.8 | 2/8 |
| win_2 | 2 | -5.2 | -1.46 | 0.187 | [-13.7, +3.2] | 10.0 | 2/8 |
| win_3 | 3 | -4.3 | -1.32 | 0.227 | [-12.0, +3.4] | 9.1 | 2/8 |
| win_5 | 5 | **-5.5** | -2.59 | **0.036** | [-10.5, -0.5] | 5.9 | **0/8** |
| win_all | all | reference | | | | | |

**Every restricted window loses.** All ten seasons are worth ~5 pts/season
over the best alternative -- small, consistent, free. **F4's VERDICT is
confirmed and its MECHANISM is not.**

### The shape does not reproduce, and that is the informative part

F4 recorded the effect as *monotonic in window length*. It is not: -4.9,
-5.2, -4.3, -5.5 is flat, not graded. The monotonicity was almost certainly
the Opta confound -- in 2026-10-21's codebase a longer window really did mean
proportionally more xG coverage, so "more data" and "more attacking signal"
were the same axis. They are now separable and only the first survives.

**Checked automatically.** `verify.dose_response` returned
`monotone=False, peak_at_boundary=False -> suspect_leak=False`. The R38 test
ran without anyone remembering to run it, which is the entire point of the
harness.

### Standing

Fourth re-test of a pre-calibration finding today. **S47 reversed; F7, F9,
F10 and now F4 confirmed.** One reversal in five. That ratio is worth keeping
in mind before re-running the rest of the old ledger: the instrument change
mattered enormously for one finding and not at all for four.

---

## Verification harness — the ledger's rules as code, 2026-10-23

`fpl2/verify.py`, 13 tests in `fpl2/tests/test_verify.py`.

**Four rules were broken on 2026-10-23 by the person who wrote them**: R29
(a grouping whose membership changes with the treatment), R26 (no negative
control), R38 (a monotone dose-response is a leak until proven otherwise) and
R43 (a correction monotone in the score cannot reorder it). Each cost between
twenty minutes and two hours. **A rule you have to remember is a rule you
will break.**

| function | what it catches |
|---|---|
| `reference_identical` | an arm that should reproduce the shipped model and does not -- caught a real cross-arm state leak AND a non-bug (HistGradientBoosting is thread-count dependent: 0.0016 at 8 threads, 0.0000 at 4) |
| `reorders` | R43. Ceiling rho 0.9998, conditional bonus rho 0.9998 -- both would have been priced at zero BEFORE the experiment |
| `stable_population` | R29. The tenure test scored arms on 195 vs 138 rows and inverted its own result |
| `dose_response` | R38. Flags the horizon sweep's monotone-to-+313 |
| `price_ceiling` | R48. -0.85/gw on 6.4% of rows is ~1 point whatever the mechanism looks like |
| `strictly_lagged` | a leak test that also proves it CAN fail |
| `clustered` | refuses G=1 rather than dividing by zero, and always reports the MDE |

**Each test replays the real defect with the real numbers**, so the checks are
proven to fire rather than merely to pass. 94 tests green.

**R50: a rule that lives only in prose will be broken by its own author.**
Seven months of this ledger produced rules that were then violated the same
week they were written. The ones that now exist as functions cannot be
forgotten; the rest still can.

---

## S62 / O60 — the VICE-CAPTAIN rule is already right, 2026-10-26

`fpl2/run_vice.py`. Prompted by GW8 of 2026-27: the captain B.Fernandes played
ZERO minutes with `status=a`, no news, and a forecast of xp 5.79 /
p_appear 0.95. The armband passed to the vice, Palmer, who scored -1 -- the
insurance COST a point. `plan_gw` picks the vice as second-highest xp, which
appeared to ignore the only job a vice has.

### Priced BEFORE building — the first time on this project

`verify.price_ceiling`, written the same day:

    captain plays 0 minutes in   4.16%  of (squad, gameweek) decisions
    perfect-hindsight headroom   12.84  points per blank
    -> ceiling                    20.3  pts/season  against an MDE of ~14

**The prediction was pre-registered as NULL**, because even a rule capturing
the entire headroom is barely resolvable.

### The result

| rule | mean | t | p | 95% CI | MDE | seasons |
|---|---|---|---|---|---|---|
| vice_avail (xp x p_appear) | **-0.1** | -0.21 | 0.843 | [-1.1, +0.9] | **1.2** | 2/8 |
| vice_sixty (xp x p_sixty) | -0.1 | -0.11 | 0.916 | [-1.1, +1.0] | 1.3 | 3/8 |
| vice_mins (expected minutes) | **-2.5** | -2.45 | **0.044** | [-4.9, -0.1] | 2.8 | 1/8 |
| **vice_perfect (hindsight)** | **+10.1** | **7.83** | **0.000** | [+7.1, +13.2] | 3.6 | **8/8** |

**The proposed fix is -0.1 against an MDE of 1.2 -- the tightest null this
project has produced.** Picking by expected minutes is actively WORSE: it buys
availability by discarding quality.

### The ceiling arm is what makes the null interpretable

`vice_perfect` is **+10.1, 8/8 seasons**. The headroom is real; it is simply
unreachable by any availability-based rule. **If a captain's blank were
predictable from `p_appear` the model would have flagged B.Fernandes** -- it
had him at 0.95 with no news. The vice's value comes from guessing WHICH
player hauls in a specific week, which is exactly as unpredictable as the
captain pick itself (S53: all seven captain alternatives lost). Weighting
availability cannot help when availability was not the missing information.

**`argmax(xp)` in second place is already correct. NOT SHIPPED; nothing
changes.** Palmer at -1 was variance, not a defect, and calling it one on the
Sunday was wrong.

**R51: include a hindsight arm when gating a decision rule.** Without
`vice_perfect` this reads "availability weighting does nothing" and stops
there. With it, the finding is sharper and more useful: there are 10 points a
season here and no rule using information available at the deadline can
reach them. A null with a measured ceiling closes a question; a null without
one invites the same idea back next month.

### The harness caught its own bug on first real use

`price_ceiling` hardcoded a factor of 11 for an XI and priced this ONE-SLOT
decision at 223 pts/season instead of 20. Fixed with an explicit `slots`
argument and a test asserting the two cases differ by exactly 11x. The
harness is code, and code is wrong until tested -- 14 tests now.

---

## M30 — FOUR tools asked about the gameweek that had already happened

A single defect, found four times in three days, in four separate files:

| file | what it read | found by |
|---|---|---|
| `plan_gw.py` | `out[gameweek == max]` -- the last FINISHED week | the user, asking why the optimiser wanted a defender facing Chelsea |
| `build_wildcard_now.py` | same | me, after the above |
| `run_live_project.py` | projected only weeks already in the panel | me, "projected 1 frames" |
| `run_live_chip.py` | asked the chip policy about `last`, not `next` | me, 2026-10-26 |

The last is the most consequential. `chips.rolling_policy` is CALENDAR driven
-- its secretary rule observes the first 37% of each window -- so asking it
about GW8 while standing at the GW9 deadline does not merely use stale prices,
it asks a question whose answer is already fixed. **It returned PLAY NOTHING
for days. Asked about GW9 it returns WILDCARD.**

The pattern in all four: a live pipeline naturally holds data for weeks that
have HAPPENED, so `max(gameweek)` is the obvious handle and is always wrong.
The backtest path never shows it, because in a backtest the holdout season's
future weeks are already in the frame (R44).

**R52: name the gameweek you are deciding, never derive it from the data.**
Every one of these came from `max(gameweek)` or an equivalent. The deadline
being decided is a fact about the calendar, available from
`bootstrap-static`'s `is_next`, and it should be passed explicitly. Three of
the four tools now take `target`/`decide_gw` from the API and print it in
their header, so a wrong week is visible in the first line of output.

**Scope.** Every live recommendation made before 2026-10-23 priced the
previous week's fixtures. The holdout results are unaffected -- they use
`model.walk_forward`, which is given its holdout explicitly.

## S63 / M31 — the live forecast could not see the gameweek just played

Found by running the whole pipeline from scratch on 2026-10-30, after
re-scraping Understat for the live season. The refreshed source added all ten
GW8 matches. **The GW9 forecast did not move: Spearman 1.0000, mean delta
+0.000, sd 0.001 across 669 players.** That non-result was the finding.

### The defect

`run_live_project.py` read `gw = max(finished)` and passed it to
`project.project` as `from_gw`. But `project(from_gw=g, to_gw=g)`
early-returns `model.predict(feats[gameweek == g], ...)`, which is
byte-identical to what `model.walk_forward` does for week g -- so **`from_gw`
means the week being DECIDED, not the week last played.**

Every form feature is `shift(1).rolling(w)`. So the week-8 row averages weeks
5-7, and standing at the GW9 deadline the model was handed form through GW7.
Verified on the data rather than read off the code:

    points GW1-8    [6, 12, 3, 8, 14, 3, 0, 2]
    points_r3 at GW8 = 5.6667
      mean(GW5,6,7) = 5.6667   <-- MATCH
      mean(GW6,7,8) = 1.6667

5/5 players tested. This is M30's defect class -- `max(gameweek)` is the
obvious handle and is always wrong -- and M30's own entry records that only
*three* of the four tools were given an explicit decide-week. This was the
fourth. Its frame COUNT was fixed then; its `from_gw` was not.

### What it cost

Scored with the project's own instrument: neutral squads, XI + captain,
paired by (squad, gameweek), season-clustered on G = 8.

| arm | base row | form |
|---|---|---|
| A (shipped live) | `project(from_gw=g-1, to_gw=g)` | through g-2 |
| B (== `walk_forward`) | `project(from_gw=g, to_gw=g)` | through g-1 |

| season | B − A, pts/season |
|---|---:|
| 2018-19 | +46.9 |
| 2019-20 | +25.4 |
| 2020-21 | +50.3 |
| 2021-22 | +60.2 |
| 2022-23 | +14.3 |
| 2023-24 | +54.4 |
| 2024-25 | −13.7 |
| 2025-26 | +50.6 |

**+36.1 pts/season, se 9.0, t +4.02, p 0.005, 95% CI [+14.9, +57.4],
MDE 25.1, 7/8 seasons. Resolvable.** At G = 8 the bar is |t| > 2.36 (R32).

### The negative control is what makes this readable

Arm B must reproduce `walk_forward` EXACTLY, because it is supposed to BE
`walk_forward`. It did: `max|B − walk_forward| = 0.00e+00` on all seven
seasons the control could run on. Without that, "arm B scores higher" would
only mean the harness built something different, not something better.

**This is not a new feature.** Every number in this ledger was measured under
`walk_forward` semantics. The live path served the model a different input
from the one it was validated on, so the fix restores train/serve agreement
rather than adding anything.

### What it changes for GW9 2026-27

| | form thru GW7 | form thru GW8 |
|---|---|---|
| chip policy | wildcard | wildcard |
| captain | B.Fernandes 4.89 | Calvert-Lewin 4.11 |
| best transfer | Anderson → Manzambi +1.34 | Havertz → N.Jackson +1.86 |
| wildcard total | 53.56 | 49.93 |
| cost of max-2/club | −0.30 | **+0.00** |

B.Fernandes rank 2 → 36, Guéhi 23 → 180, Tzolakis 9 → 65. Haaland 1 → 1.
**The chip decision is robust to the defect; the squad is not.**

### The fix, and the assertion that keeps it honest

`gw` now comes from `bootstrap-static`'s `is_next` (R52). The decide-week
feature row does not exist, because that week is unplayed, so it is built from
the week-`last` rows with the gameweek advanced and every stat column blanked
-- the lagged windows then average the PLAYED weeks ending at `last`.

`run_live_project.py` now **raises** if that row is not
`mean(GW last-2 .. GW last)`. Negative-controlled by forcing `gw = last`, the
old behaviour, and confirming it fires.

**R53: a forecast that ignores fresh data is not stable, it is deaf.** The
Understat refresh changing nothing looked like reassuring reproducibility.
Reproducibility and deafness are indistinguishable from the output alone --
the question to ask is whether new information COULD have moved it.

---

## Pre-existing, not fixed — `walk_forward` cannot hold out 2025-26

Reproduced with shipped code only, three calls, no harness:

    walk_forward(feats, tf, names, "2025-26")  ValueError: window shape
                                               cannot be larger than input
                                               array shape
    walk_forward(feats, tf, names, "2026-27")  OK  (5220, 183)

`RateModel.fit` filters its design matrix through `features.usable()`
(`rates.py:271`), whose docstring names this exact sklearn error as the thing
it exists to prevent. `fit_defensive_within_season` (`rates.py:312`) then does
`sub[self.feats]` with **no such filter**, on a much smaller within-season
slice where a column that was informative across ten seasons can be constant
or all-NaN.

Consequence: the most recent completed season -- the only one carrying
defensive-contribution data -- cannot be used as a holdout. S63 therefore ran
its negative control on 7 of 8 seasons; 2025-26's arm B is unverified, though
its effect (+50.6) is in line with the rest.

Not touched here. Fixing it changes the fitted model.

---

## S64 / O61 — holding BOTH SIDES of a fixture: confirmed, and marginal

Raised by the user on 2026-10-30 after the GW9 wildcard squad came back with
**ten of fifteen players in six matches, five of those matches containing
players from both teams** -- Haaland (MCI) captained against Verbruggen and
De Cuyper (BHA) in the same fixture.

Nothing on squad-internal correlation existed anywhere in this ledger before
this entry. The optimiser maximises `sum(xp)` with no covariance term, so it
cannot see the structure at all.

### What was measured, and what needs no model

The claim is about the COVARIANCE of realised points between two players. That
is an outcome, not a forecast, so eleven seasons of results answer it directly
with no fitting. 400k within-match player pairs, points de-meaned by gameweek
(a high-scoring week lifts everyone and would read as positive correlation in
every group alike).

| pair type | corr | cov | seasons |
|---|---:|---:|---|
| opposite, attacker vs defender | **-0.182** | -1.47 | **11/11 negative** |
| opposite, defender vs defender | -0.126 | -0.88 | 11/11 negative |
| opposite, attacker vs attacker | -0.053 | -0.44 | 11/11 negative |
| same team, defender vs defender | **+0.417** | +3.32 | 11/11 positive |
| same team, attacker vs defender | +0.086 | +0.75 | 10/11 positive |
| same team, attacker vs attacker | +0.055 | +0.47 | 11/11 positive |
| **unrelated, different matches** | **+0.004** | +0.03 | 5/11 -- **CONTROL** |

**The control is the entry.** Two players in different matches in the same
gameweek cannot influence each other, so that row must come out at zero. It
does, on all three position classes, with the sign splitting 5/11, 6/11, 5/10
across seasons. Without it, "opposing players are negatively correlated" would
be indistinguishable from a position-mix or shared-week artefact.

A first pass truncated at 400k pairs while iterating in panel order, which drew
every within-match pair from the earliest four seasons and the control from all
eleven -- the two populations would have differed by era as well as by the
thing under test. Matches are now sampled at random across all eleven. The
correction moved att_vs_def from -0.234 to -0.182.

### What it does to the GW9 squad

`Var(total) = sum Var_i + 2 sum Cov_ij`, captain weighted x2 (so his variance
enters x4 and his covariances x2). Empirical per-player variance of realised
points, played only: GK 7.87, DEF 9.09, MID 8.29, FWD 10.67.

The XI has 8 within-match pairs, 6 opposing (-21.51) and 2 same-team (+7.58):

| | |
|---|---:|
| sum of individual variances | 132.29 |
| covariance contribution | **-13.94** |
| sd as built | **10.88** |
| sd if every pair were unrelated | 11.50 |

**10.5% of variance, 0.62 points of standard deviation.**

### The mean is untouched, and that is not a caveat but the point

`E[sum] = sum E[.]` whatever the covariance. The shipped 49.93 xp is correct
either way, and no amount of fixture conflict biases it. **The optimiser is
not wrong to ignore this** -- it is maximising expectation, and expectation is
linear. The only thing covariance moves is spread.

### Price of breaking it

Banning every Brighton player -- killing the captain's own conflict, the
largest single piece -- costs **0.11 xp** (49.93 -> 49.83) and swaps
Verbruggen + De Cuyper for Trafford + Murillo. It buys sd 10.88 -> 11.41.

So, FOR GW9 ALONE: 0.11 points of expected return for +0.53 of sd.

### The one-week price was the wrong frame, and the user caught it

That 0.11 is a ONE-WEEK cost for a FOUR-WEEK commitment, and a wildcard squad
is held. Priced across GW9-12 with the fixture list:

| over GW9-12 | keep BHA pair | swap to Trafford+Murillo |
|---|---:|---:|
| expected points | **196.51** | 194.60 |
| sd | 22.64 | 23.03 |
| conflict pairs | **15** | **19** |

**The swap costs 1.91 xp, buys 0.39 sd, and INCREASES conflicts from 15 to
19.** Worse on every dimension once the horizon is honest.

**Conflicts are structurally unavoidable.** Eleven players across nine clubs in
a ten-match gameweek always collide. Breaking one only relocates it: with
Murillo in, he faces Haaland in GW10, and Trafford's Leeds face Rogers'
Chelsea in GW11. There is no conflict-free squad to reach, so "reduce
conflicts" is not an objective -- it is a treadmill.

Recommendation RETRACTED. The squad ships as the optimiser built it.

### Verdict

**CONFIRMED MECHANISM, MARGINAL EFFECT** -- the R31 pattern again, for the
fifth time. 11/11 seasons on every within-match class is about as clean as
this project has measured anything, and it is worth 0.62 sd on a 50-point week
against a single-season noise floor of 112-125. It does not justify a
covariance term in the objective.

It IS worth surfacing in the output, like S58's club-change flag: a human
deciding between two near-equal squads can read "your captain plays your
goalkeeper" and a MILP maximising expected points cannot.

**R54: a confirmed mechanism with a tiny effect must be reported with its
SIZE, not its significance.** 11/11 seasons sounds decisive and the quantity
is 0.62 points. I flagged this to the user as the headline critical finding
before measuring it, which was wrong by an order of magnitude. Measure first,
then decide how loudly to speak.

**R55: price a HELD decision over the horizon it is held for.** The swap was
recommended off a GW9 number for a squad that stands four gameweeks, and the
sign of the advice flipped when the horizon was made honest (-0.11 -> -1.91,
and the conflict count rose). Same error class as M28/S57, where a one-week
reading of the opening horizon disagreed with the swept one. The user asked
"have you considered future gameweeks" and the answer was no.

---

## M32 — ten-season training silently deleted Understat from four seasons

Found 2026-11-05 while chasing an Understat outage. The two sources spell the
same instant differently:

    public exports (2016-17..2021-22)   2016-08-15T19:00:00Z
    historical_fpl.csv.gz (2022-23..)   2022-08-05 19:00:00+00:00

**Each parses at 100% ALONE.** `pd.to_datetime` infers ONE format from the
first non-null value, so concatenated with the exports first -- which is
exactly what `load_raw(extended=True)` does -- all **113,582 rows** of the
main CSV coerced to NaT under `errors="coerce"`.

`understat.join_season` matches on fixture DATE. With no kickoff there is no
date, so **2022-23, 2023-24, 2024-25 and 2025-26 joined ZERO Understat rows**
and trained on NaN `us_*` features. The four most recent complete seasons --
the ones closest to the live season -- were the ones that lost it.

| season | us_xg coverage before | after |
|---|---:|---:|
| 2016-17..2021-22 | 94.5-98.3% | unchanged |
| 2022-23 | **0.0%** | **97.8%** |
| 2023-24 | **0.0%** | **98.4%** |
| 2024-25 | **0.0%** | **98.9%** |
| 2025-26 | **0.0%** | **98.8%** |

Fixed with `format="ISO8601"` at all five parse sites (`data.load_raw`,
`understat.join_season`, `understat.staleness`, both live runners).

**Why it survived.** S46 turned on ten-season training and M27 turned on
Understat; neither is wrong alone and the defect exists only in their
intersection. `errors="coerce"` is the mechanism -- it converts a format
disagreement into silent data loss, and the column type stays datetime so
nothing looks broken. Coverage was only ever printed for the LIVE season,
which parsed fine, so every run reported a healthy number while four training
seasons sat empty.

Effect on the live forecast, GW10 2026-27: Haaland 6.34 -> **6.77**, and the
chip policy's answer changed.

**R56: when two sources are concatenated, assert the parse per source.** A
column that parses at 100% in isolation can parse at 0% after a concat, and
`errors="coerce"` makes that silent. The new test uses `extended=True`
deliberately -- the default fixture passes on the broken code and guards
nothing.

---

## M33 — the live chip policy had lost its secretary rule

`chips.rolling_policy` returns a STATEFUL callable. It closes over `seen`:
observe the first LOOK=0.37 of each window, record the best benefit, then fire
on the first week that beats it. `simulate.simulate_season` calls it once per
gameweek in order, so `seen` fills -- that is the version measured at +119.8
pts/season over 8 holdout seasons.

`run_live_chip.py` called it **once**, for the week being decided. `seen` was
empty, so past the observation cut the firing test

    b > seen.get(key, 0.0)

collapsed to `b > 0`. **Any chip with a positive benefit fired immediately.**
The live path has never run the policy that was measured.

At GW10 2026-27 it returned `bboost` on a bench worth 11.26 against a bar of
11.94 set in GW5 -- i.e. it would have spent a chip on a bench worse than one
already seen and passed over.

`chips.warm_up(policy, grid, gameweeks, squad_at, played)` replays the earlier
weeks. Wired into `run_live_chip.py`.

**The squad passed to the replay is the one held AT the deadline**, which is
the PREVIOUS gameweek's picks: FPL's `event/{gw}/picks/` reports the squad
AFTER that week's transfers. Measuring a chip week against its own post-chip
squad understates the benefit enormously -- GW9's wildcard reads **8.89**
against the new squad and **19.96** against the one actually held. My first
replay made exactly this error and concluded the GW9 wildcard had been wrong;
with the correct squad it beats its bar of 17.02 and **fires**, so the
decision was right under the measured policy too.

Negative control in `tests/test_chips.py`: a COLD policy must still fire on a
bench far worse than one already observed. If it ever stops, `warm_up` is no
longer what makes the difference and the other tests prove nothing.

**R57: a stateful policy measured in a loop cannot be called once.** The
backtest and the live path differed in how many times they called the same
function, and that alone changed the rule being applied. Same family as M31
(train/serve mismatch) and M30 (the gameweek being decided).

---

## M34 — the week being DECIDED reached the model with no opponent

Found 2026-11-06 because the user asked whether Trafford was the right
goalkeeper with Spurs in form. Checking it exposed the clean-sheet layer.

`project.project` short-circuits on `to_gw == from_gw`:

    if to_gw == from_gw or tgt_tf.empty:
        return model.predict(base, tf[... gameweek == from_gw])

In a BACKTEST that is right -- week `from_gw` has been played, so its rows in
`tf` carry the lagged strength columns (`att_r5`, `opp_def_r5`, ...).

Live, **the week being decided is UNPLAYED**. `run_live_project` appends it
from the published fixture list, which carries only gameweek / team /
opponent / is_home. Those strengthless rows went straight into
`model.predict`, and the clean-sheet model, with no opponent to price,
collapsed to ONE probability per venue:

| | GW10 (decided) | GW11 | GW12 | GW13 |
|---|---|---|---|---|
| distinct clean_sheet_prob | **2** | 20 | 20 | 20 |
| range | 0.190 / 0.275 | 0.099-0.533 | 0.086-0.401 | 0.105-0.498 |

Every away side 27.5%, every home side 19.0% -- and **backwards**: Hull away
at Arsenal was priced for more clean sheets than Leeds at home. GW11-13 were
unaffected because they take the full branch, which rewinds strength through
`_strength_as_of`.

**Scope: every defender and goalkeeper, in the only week that matters.** The
forward weeks, which nobody acts on directly, were correct; the week being
decided was not. Same shape as M31 -- the live path and the backtest path
diverged, and the backtest is where all the testing happened.

### The fix

Take the shortcut only when the target rows actually carry strength:

    _has_strength = (not tgt_tf.empty
                     and all(c in tgt_tf.columns for c in TEAM_LAG)
                     and tgt_tf[TEAM_LAG].notna().any(axis=None))
    if tgt_tf.empty or (to_gw == from_gw and _has_strength):
        ...shortcut...

Otherwise fall through and build the team frame like any other projected
week. `_strength_as_of` filters `gameweek <= from_gw` and `.last()` skips
NaN, so an unplayed `from_gw` correctly inherits the last PLAYED week.

### Controls

**The backtest path must not move**, because S63's entire result rests on
`project(g, g)` being byte-identical to `walk_forward`. Verified on six
gameweeks of 2024-25: `max|project(g,g) - model.predict| = 0.000e+00`.

`tests/test_project.py` carries both directions: a strengthless target week
must reach the model WITH opponent strength, and a played target week must
still take the shortcut. Reverting the fix fails the first with every
strength column NaN.

### What it changed for GW10 2026-27

| | before | after |
|---|---|---|
| XI + captain | 49.58 | **50.95** |
| best transfer | Muñoz -> Truffert +0.73 | Muñoz -> Truffert **+1.20** |
| goalkeeper | Trafford starts | **Verbruggen** starts, Trafford benched |
| Pickford (GK, EVE) | 2.91 | 4.45 |

The user's football read -- Spurs are scoring, Leeds are not, so Trafford is
a poor pick -- and the model agreed once it could see the opponent.

**R58: a short-circuit that is safe in the backtest is not automatically safe
live.** Three defects now (M31, M33, M34) have the same shape: a code path
whose assumptions hold for a PLAYED week, reused for an UNPLAYED one. Any
branch keyed on "this week" should assert what it needs is actually there
rather than trusting the caller to have populated it.

---

## S65 / M35 — when a free hit is worth playing, measured

`fpl2/run_freehit.py`. Asked by the user after GW10 2026-27: "how do we
measure when to take a free hit?" Nothing in this ledger had measured it --
S23 put the free hit "on the most-BLANK gameweek" as part of a calendar
policy and never priced the trigger itself.

### What a blank week costs

Within-squad: each neutral squad's score in a blank-affected week against its
OWN mean in genuinely clean weeks. That difference is what a free hit
recovers, and it is where the decision lives.

| your blanks | n | XI pts | baseline | **loss** | se | MDE |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 20 | 67.6 | 65.6 | -2.0 | 12.5 | 35.1 |
| 1-2 | 68 | 61.4 | 67.1 | 5.7 | 3.1 | 8.8 |
| 3 | 40 | 54.0 | 67.3 | **13.3** | 1.7 | 4.7 |
| 4-5 | 78 | 43.3 | 67.3 | **24.0** | 1.8 | 5.0 |
| 6+ | 106 | 32.0 | 66.4 | **34.4** | 4.4 | 12.3 |

3+ blanks: 26.8 (t 16.88), 4+: 29.9 (t 13.63), 6+: 34.3 (t 7.83). All
p < 0.0001 at G = 10, all **RESOLVABLE**.

**The penalty is CONVEX** -- roughly 3 points per blank below three, roughly
ten each above it.

Frequency: **3.9 four-plus-blank weeks per season**, 12 in GW1-19 against 27
in GW20-38, and only 5 of 10 seasons had one before GW19. The first-half free
hit expires unused about half the time.

### Two measurement traps, both of which gave a wrong answer first

**The compact panel OMITS blank rows.** Counting `fixtures == 0` on `panel`
reports ZERO blank gameweeks in eleven seasons, which reads as a finding and
is an artefact: a blanking team is ABSENT, not present with zero. Blanks must
be counted as teams missing from the gameweek.

**`with_blanks` reindexes a departed player into every remaining week.** He
then reads as blank for ever. **44 of 83** flagged four-plus-blank weeks had
NO team blanking at all -- 2024-25 alone contributed 22. Excluding them took
the count from 8.3/season to 3.9.

A third error was mine and not the data's: the first version gave BOTH sides
hindsight, comparing a perfect free hit against a perfect XI from the held
squad. That gap is ~84 points at every blank count and measures only that
foresight is valuable. The within-squad framing above replaced it.

### M35 — the free hit was priced as the best eleven in the game

`chips.rolling_policy` estimated it as `optimise.best_xi(pool, signal)` over
every player with a fixture. `best_xi` enforces position bounds and **neither
budget nor the club cap**, so the chip was valued at a squad nobody can buy.

Fixed: `_freehit_benefit` runs the MILP under the squad's own value and
`MAX_PER_CLUB`. **14 ms per call, 1.1 minutes over a full eight-season
backtest.**

**The effect is small.** On GW11 2026-27 the unconstrained benefit is 4.78
and the legal one 4.49 -- it overstated by 0.30 xp -- because the best eleven
by xp happened to cost GBP84.1m inside a GBP99.5m budget and already
respected the club cap. On realised points the gap is often exactly zero.
Correct, and not where the money is.

### BLANK_WEIGHT: miscalibrated, but not inert and not tuned

`BLANK_WEIGHT = 2.0` is hand-chosen and is PARTLY double counting -- a
blanked player already carries xp = 0, so the held XI has lost his points
before this is added. Not PURELY double counting, because the free-hit side
of the comparison also shrinks in a blank week, so the raw benefit does not
track blanks cleanly (85.8 / 81.9 / 77.9 / 80.8 / 92.1 across 0 / 1-2 / 3 /
4-5 / 6+ blanks). My first description of it as simple double counting was
wrong and is corrected here.

Before tuning a free parameter, ask whether it moves anything. Swept over
0, 1, 2, 4, 8, 16 across 20 (season, squad) runs: the first chip week and the
chip chosen were **unchanged in 17 of 20**. So it is LIVE but weakly so --
an 8x change moves 15% of decisions.

**Left at 2.0.** The measurement says the true penalty is convex and far
larger above three blanks, so 2.0 is the wrong number AND the wrong shape.
But S50's +119.8 pts/season was measured with it, S27 showed season totals
are chaotic in exactly this kind of knob, and I have not demonstrated that
any replacement WINS. `rolling_policy(..., blank_weight=w)` now takes an
override so the sweep is reproducible.

**R59: measure whether a free parameter moves any DECISION before tuning its
VALUE.** Counting decision flips is cheap; sweeping season totals is
expensive and, per S27, often uninterpretable. 17/20 unchanged says most of
the tuning effort would have bought nothing.

---

## S66 — a correctly SHAPED free-hit penalty is worth nothing

`fpl2/run_freehit_policy.py`. S65 measured the blank penalty as CONVEX --
about 3 points per blank below three, about ten each above it -- while
`chips.BLANK_WEIGHT` applies a flat 2.0 from the first blank. That says the
shipped shape is WRONG. It does not say correcting it WINS, and S27 is the
standing warning that season totals are chaotic in exactly this kind of knob.
So it was measured.

Penalty parameterised as a hinge, `w * max(0, blanks - threshold)`, with
threshold 0 reproducing the old linear form exactly.

| arm | penalty | season mean | diff vs A | t | p | **MDE** | seasons |
|---|---|---:|---:|---:|---:|---:|---:|
| A shipped | `2 * n` | 2164 | ref | | | | |
| B none | `0` | 2161 | -3.5 | -1.11 | 0.302 | 8.9 | 2/8 |
| C hinge | `8 * max(0, n-2)` | 2164 | -0.9 | -0.31 | 0.763 | 7.9 | 2/8 |
| D hinge | `10 * max(0, n-3)` | 2164 | -0.4 | -0.13 | 0.903 | 9.1 | 2/8 |

Metric 2, K = 10 restarts, paired on (squad, season), season-clustered,
G = 8 so the bar is |t| > 2.36. **Nothing is resolvable.** Every effect is
under 3.5 points against MDEs of 8-9, and no arm wins more than 2 of 8
seasons.

**Negative control.** Arm A must reproduce `rolling_policy()` with no
overrides bit-for-bit, or the harness is not comparing what it claims:
`max|A - shipped| = 0.000e+00` on all eight seasons.

### Why it cannot win, visible in the per-season rows

**2023-24 came out IDENTICAL across all four arms** -- the penalty changed no
decision at all that season. That matches S65.2, where an 8x sweep of
BLANK_WEIGHT moved the chosen week or chip in only 3 of 20 runs. A parameter
that rarely changes a DECISION cannot move a season total, however wrong its
value is.

The direction is also worth stating: all three alternatives came out slightly
NEGATIVE. Not significantly, but nothing suggests a better-shaped penalty is
being held back by noise.

### Standing

**Default unchanged: `BLANK_WEIGHT = 2.0`, `BLANK_THRESHOLD = 0`**, which is
byte-identical to what S50 measured at +119.8 pts/season. The hinge is wired
through `rolling_policy(..., blank_weight=, blank_threshold=)` so the sweep
is reproducible, and this entry is the record of why it is off.

**Sixth instance of R31** -- confirmed mechanism, unmeasurable effect. S65
established the shape is wrong; S66 establishes that fixing it buys nothing.
Both are true and only the second one decides what ships.

**R60: a parameter that rarely changes a decision cannot be tuned into a
result.** S65.2 said 17/20 decisions were unmoved by an 8x sweep; S66 then
spent 32 minutes of compute confirming the season total agreed. The cheap
decision-flip count predicted the expensive outcome, and should be run FIRST
whenever a free parameter is a candidate for tuning.

**Where the free-hit lever actually is: the TRIGGER, not the penalty shape.**
S65 measured it -- 4+ of your fifteen blanking is worth ~30 points, and such
weeks arrive ~3.9 times a season, 27 of 39 of them after GW20.

---

## M36 — a suspension lasts three gameweeks; the tools priced one

`chance_of_playing_next_round` is a SINGLE-WEEK field. Every tool here scaled
by it and stopped, so an absence spanning several gameweeks was charged to one.

At GW11 of 2026-27 Thiago (BRE) read **"Suspended until 5 Dec"**, covering
GW11 (23 Nov), GW12 (28 Nov) and GW13 (2 Dec); he returns for GW14 (5 Dec).
`plan_gw` zeroed him for GW11 and the projection carried him at **3.47 and
3.42 for two gameweeks he could not play**. The consequence was not cosmetic:

| transfer | GW11 | **GW11-14** |
|---|---:|---:|
| Muharemovic -> Khusanov (the one-week answer) | **+1.66** | **+0.34** |
| Thiago -> N.Jackson | +1.15 | **+15.04** |

The shipped recommendation was the one worth nothing over the horizon it
would be held for. Same class as R55.

### What is parsed, and what is a judgement

`fpl2/fpl2/availability.py`. The `news` field is free text but its shapes are
few and stable -- 198 players carried news on 2026-11-18:

    Suspended until 5 Dec                      hard date
    Hamstring injury - Expected back 2 Jan     hard date
    Knee injury - Unknown return date          NO date (59 players, status i)
    Ankle injury - 75% chance of playing       single-week doubt
    Has joined Juventus on loan for the rest   gone

A hard date and a departure are FACTS. **"Unknown return date" is genuinely
unknown**: the API carries no news ARCHIVE, so how long such absences last
cannot be measured from anything this project holds, and `UNKNOWN_WEEKS = 3`
is a stated judgement, exposed as a parameter so the assumption is visible.
It is deliberately conservative for a TRANSFER decision -- an injured player
with no return date is a liability -- and is NOT a measurement.

### Two traps in the parsing

**A percentage chance is about THIS round only.** Carrying "75% chance of
playing" four weeks forward would under-rate a player merely rated to
recover. It applies at `weeks_ahead == 0` and not beyond.

**A date already past is STALE NEWS, not next year.** "Expected back 31 Oct"
still showing on 18 November must yield no constraint. The first version
rolled the year forward unconditionally and turned it into an eleven-month
absence; `_ROLL_FORWARD_DAYS = 180` now separates staleness from a genuine
January return. Caught by its own test.

### Scope, deliberately narrow

Sections A-C of `plan_gw` are **unchanged and verified byte-identical** --
the XI you field is still a one-week decision and the one-week availability
rule is reproduced exactly at `weeks_ahead == 0` (its own negative control).
The new section D re-ranks the SAME candidate transfers with every
gameweek's availability applied, and prints explicitly when the one-week and
horizon answers DISAGREE, which at GW11 they did.

The model's raw xp is left raw. Availability is a fact about the calendar,
not a football forecast, and belongs where the decision is made.

**R61: a field named `..._next_round` prices one round.** Three defects now
(M30, R55, M36) have come from a one-week quantity being used for a decision
held for several. Ask what horizon a number covers before using it for one
that is longer.

### Checked for induced bias, after the user asked

The tool was built AFTER the conclusion was reached by hand, which is exactly
the setup in which a tool confirms its author. Three checks:

| risk | test | result |
|---|---|---|
| `UNKNOWN_WEEKS` chosen to fit | sweep 0..5 | **identical** -- Thiago has a hard DATE, so the parameter cannot touch him |
| horizon length chosen to fit | sweep GW11-11 .. GW11-14 | the same transfer wins at **every** length |
| candidate list restricted to section B's one-week top-10 | rank **all 2,185** legal transfers by horizon XI value | Thiago -> N.Jackson is **#1 of 2,185** |

The conclusion survives all three. **The MAGNITUDE did not.**

Section D first reported `hz_gain` as a PLAYER-LEVEL delta (N.Jackson's four
gameweeks minus Thiago's) and printed it beside section B's `gw_gain`, which
is an XI + CAPTAIN gain. Two different quantities in adjacent columns. For a
BENCHED player the gap is large: selling Thiago reads **+15.04** as raw points
and **+3.83** as a change in what the eleven actually score, because he was
never in the eleven. The +15.04 overstated the case roughly fourfold and was
the number quoted to the user.

Fixed: `hz_gain` now sums best-XI + captain across the horizon, the same
objective as section B. It reproduces the independent unrestricted search
exactly (+3.83 both ways).

The honest margin is also much tighter than first reported: the best transfer
that does NOT sell Thiago is Barnes -> Gross at **+3.13**, so the real edge is
**0.70**, not 15.

**R62: a comparison column must be the same quantity as the one beside it.**
The conclusion was right and the number was wrong by 4x, which is worse than
being obviously wrong -- a plausible inflated figure is acted on.

---

## M37 — the planner read a squad the user had not owned for a week

FPL sets `finished` only after the final bonus check, which lands DAYS after
the football. From Sunday evening until roughly Wednesday a played gameweek
reads `finished=False, is_current=True`, so

    max(e["id"] for e in boot["events"] if e.get("finished"))

returns the week BEFORE it, and `entry/{id}/event/{gw}/picks/` then returns
the squad as it stood before last week's transfers.

At GW12 of 2026-27 this handed `plan_gw` the **GW10** squad: it still
contained Thiago, sold in GW11, and a bank of GBP0.3m instead of GBP0.9m.
Every transfer suggestion was computed against a squad the user had not owned
for a week, and the entire transfer table was dominated by selling a player he
did not have. **The user caught it: "I dont have Thiago though".**

`run_live_chip` and `run_live_project` were already correct -- they treat a
week whose fixtures are all `finished_provisional` as played. `plan_gw` and
`build_wildcard_now` were not. Both now share `last_played(boot, get)` and
`plan_gw` prints `squad read from GW{n} picks` so the source is visible.

**Fourth tool in the M30 family**, and the first where the defect was in WHICH
SQUAD rather than which gameweek's fixtures.

**R63: `finished` is a bonus-check flag, not a "was it played" flag.** Any
code asking "what is the latest completed gameweek" must accept
`finished_provisional`, or it is a week behind for three days out of seven.

---

## S67 / O60 — manager data, at last; and a new manager IS worth something

O60 has sat unstarted since 2026-10-23 for want of appointment dates. The
user asked for them, retroactively, indexed by manager so questions like
"Pochettino managed Chelsea and now Manchester United -- more or less
attacking return?" can be asked.

### The log

`fpl2/pull_managers.py` scrapes Wikipedia's "List of Premier League managers":
**521 spells, 305 managers, 51 clubs, 1975-2026**, 122 caretakers flagged, 20
open spells -- which matches the 20 sitting managers, a free sanity check. It
is the only source found covering all eleven seasons AND the live one: on
2026-11-24 it already carried Pochettino at Manchester United from 18
November, six days old.

`fpl2/fpl2/managers.py` joins it onto the panel on CLUB NAME and DATE and
reaches **95.2%** of club-gameweeks -- **100% for 2026-27**, 99%+ for
2019-26. The shortfall is entirely the nine `Team NN` clubs the public
exports never named (S46); they are reported unresolved rather than guessed.

The alias table is EXPLICIT, with no similarity threshold. M25 matched De Gea
to David Raya on a shared first name and coverage ROSE while quality fell, so
here a club either resolves or is named as unresolved.

Two defects found building it, both silent:

  * Wikipedia footnotes a date as `30 August 2022[a]` -- LETTER markers, not
    the numeric ones stripped from names. `errors="coerce"` dropped **11
    spells**, among them Solskjaer at Manchester United and De Zerbi at
    Brighton.
  * the panel writes both `Coventry` and `Coventry City` depending on season,
    and aliasing only the short form dropped BOTH 2026-27 promoted clubs.

### Pochettino, which is what was asked

| club | season | GF | league | GA | league |
|---|---|---:|---:|---:|---:|
| Tottenham | 2016-17 | **2.27** | 1.51 | **0.70** | 1.49 |
| Tottenham | 2017-18 | **2.00** | 1.44 | **1.03** | 1.42 |
| Tottenham | 2018-19 | **1.83** | 1.48 | **1.08** | 1.39 |
| Tottenham | 2019-20 | 1.42 | 1.33 | 1.42 | 1.40 |
| Chelsea | 2023-24 | **2.11** | 1.63 | 1.75 | 1.69 |

**Attacking is a signature; defending is not.** Above the league average for
goals scored at every club, 1.99/game over 157 club-gameweeks and three
clubs, fourth of 71 qualifying managers. Defensively he ranged from
exceptional (0.70 at early Spurs) to WORSE than average (1.75 at Chelsea).
The solidity was a Spurs thing.

### The measurement, and its control

A league table of goals-per-game by manager measures **which clubs hired
them**, so that table is published as description only. The measurement is
within-club, before and after a mid-season change, clustered on club:

| | real | t | placebo | t | real - placebo |
|---|---:|---:|---:|---:|---:|
| goals scored | **+0.290** | 4.66 | +0.010 | 0.17 | **+0.280** |
| goals conceded | **-0.379** | -4.98 | -0.011 | -0.18 | **-0.368** |
| xG for | +0.062 | 1.68 | +0.036 | 1.16 | +0.026 |
| xG against | +0.002 | 0.03 | +0.061 | 1.58 | -0.059 |

91 real changes, G = 22 clubs.

**The placebo is the entry.** Clubs sack managers after bad runs, so the
"before" window is selected for being poor and mean reversion alone predicts
improvement. The control places FAKE boundaries mid-spell where nothing
happened: it comes out at +0.010 and -0.011, essentially zero. The real
effect is not regression to the mean.

**But the xG rows barely move.** Goals shift sharply while xG does not
(+0.062, t 1.68). Either the bounce is finishing variance and will decay, or
managers change outcomes through something xG does not capture. These data
cannot separate those. Note also that expected stats exist only from 2022-23
(with 2022-23 GW1-32 masked), so the xG tests run on far less data than the
goals tests.

**NOT YET A MODEL FEATURE.** This is a measured team-level effect, and S29
found opponent identity worth zero for RANKING while S60 found team style
worth +0.1 against a shuffle. A quantity can be real at team level and worth
nothing once it has to reorder 600 players. Whether a manager feature earns
its place is a separate gate.

**R64: when a treatment is assigned by bad outcomes, the placebo is the
experiment.** The before/after number alone (+0.29) is indistinguishable from
mean reversion; only the fake-boundary comparison makes it readable.

---

## S68 / O60 gate — the manager feature does NOT earn its place

`fpl2/run_mgr_signal.py`. The user's hypothesis, and it was a good one:
managers are more stable than clubs. A squad, a budget and a league position
churn; an approach travels with the man. If so, manager identity carries
information the club's own history does not -- and the place to look is the
moment he ARRIVES somewhere new, when the club's recent form belongs to the
previous regime.

### The test

For each (manager, club) spell, predict its first 8 gameweeks from two
strictly-lagged priors: the CLUB's output before the spell began (any
manager), and the MANAGER's output before it began at OTHER clubs.

| outcome | predictor | r | n |
|---|---|---:|---:|
| goals scored | **the club before** | **0.470** | 117 |
| goals scored | the manager elsewhere | 0.053 | 49 |
| goals conceded | **the club before** | **0.284** | 117 |
| goals conceded | the manager elsewhere | 0.160 | 49 |

Controlling for the club, the manager adds nothing:

| outcome | partial r | shuffled mean | sd | p |
|---|---:|---:|---:|---:|
| goals scored | -0.073 | -0.008 | 0.135 | **0.595** |
| goals conceded | +0.020 | -0.010 | 0.152 | **0.920** |

**The shuffle is the entry.** It keeps every spell and every club prior and
moves only WHICH manager's history is attached. The true partial r sits
squarely inside that null. Same construction as S29, same answer: scramble
the identity and nothing changes, because the signal was never the
identity's.

This also explains S67.2 retrospectively. Pochettino's sides score well
everywhere -- and so do the clubs that hire him. The per-manager table was
always mostly a table of WHO HIRES WHOM, which is why it was published there
as description and gated here.

### Promoted clubs: a real gap, but a CLUB effect

| group | spells | GF | GA |
|---|---:|---:|---:|
| arrived with a promoted club | 36 | 0.99 | 1.91 |
| everyone else | 111 | 1.35 | 1.54 |

Large and real -- and already visible to the model through the club's own
rolling features. The partial-r test is where a MANAGER contribution would
have appeared and it did not.

**This is where it differs from S9.** There the source-league effect survived
controlling for destination club: within the three promoted squads,
Championship-sourced players ran at **0.713** of forecast against **0.884**
for other sources. The manager equivalent leaves no such residual.

### What this does NOT establish

**n = 49** spells carry a usable manager prior, and the shuffle sd is 0.135
to 0.152, so a partial r below about **0.27** could not have been seen. This
is "not detectable at this sample size", not "proven zero".

The constraint is structural, not fixable by effort: only **34 of 108**
managers worked at two or more clubs across eleven seasons, and most of those
moved once. Only more seasons would move it.

### Standing

**NOT ADDED.** It fails its own prior test before reaching the expensive
decision gate, and R31 says a feature that cannot beat a shuffle on the
component metric will not survive the season total. Seventh instance.

The DATA stays. S67 found a real, placebo-controlled new-manager bounce
(+0.29 goals scored, -0.38 conceded), and `mgr_days` / `mgr_match_no` are now
available for the tenure question, which is a different claim from "manager
identity predicts".

**R65: a feature whose signal survives shuffling its own key is not that
feature's signal.** S29 scrambled the opponent, S60 scrambled team style,
S68 scrambled the manager; three of three came back at the null. Run the
shuffle BEFORE building the feature, not after.

---

## S69 — the FORM BLEND, re-tested on the repaired model. Still no.

`fpl2/run_form_blend.py`. The user asked whether players in good form should
be valued more. F5 answered that in the old regime -- "top-10 realised points
worse at EVERY weight in EVERY season, best weight = 0.0" -- and F4, F20/F29
and O54 each rejected a different flavour of the same idea.

**Why re-test anyway.** F5 was measured on THREE seasons against a model that
no longer exists: since then M26 fixed a forecast of zero goals on 5 of 8
folds, M27 retracted a ceiling clipping predictions to zero, S63 found the
live path served form through g-2 (+36.1 pts/season) and M34 found the
decided week reached the model with no opponent. S61 re-tested F4 after
repairs and S57 re-tested the horizon; this is the same move.

**What is actually being asked.** The model ALREADY uses form -- every
feature is a lagged rolling window. The question is whether to OVER-weight
recent points beyond what the fitted model chose:

    signal = (1 - w) * xp + w * k * form_r3

`k` rescales form onto xp's units so `w` blends rather than rescales.
Metric 1, K = 12 neutral squads, G = 8 seasons.

| weight | per season | t | p | MDE | seasons |
|---:|---:|---:|---:|---:|---:|
| 0.00 | reference | | | | |
| 0.10 | -2.4 | -0.73 | 0.489 | 9.1 | 3/8 |
| 0.20 | -7.8 | -1.23 | 0.258 | 17.6 | 2/8 |
| 0.35 | -15.7 | -1.19 | 0.274 | 37.1 | 1/8 |
| 0.50 | -25.9 | -1.49 | 0.179 | 48.5 | 1/8 |
| 0.75 | **-44.9** | -2.04 | 0.081 | 61.7 | 1/8 |

**No single arm is resolvable** -- the largest |t| is 2.04 against a 2.36 bar.
**The DOSE-RESPONSE is the finding.** Per-gameweek deltas run
-0.062, -0.204, -0.414, -0.682, -1.182: monotone decreasing, every increment
worse than the last, across eight seasons. A clean gradient in the wrong
direction is far more informative than any one arm, and it reproduces F5's
shape exactly on a model F5 never saw.

**2024-25 goes the OTHER way** (+2.8/gw at w=0.75), alone of the eight. That
is the warning: a three-season test that happened to include it and exclude
the rest would have reported a discovery. F5 was measured on three seasons
and got the right answer; it could as easily not have.

**Not added. Fifth refutation of the same idea** (F4, F5, F20/F29, O54, S69).
The fitted model's own weighting of recent form beats any hand-imposed blend.

---

## M38 — club concentration priced instead of forbidden

`fpl2/fpl2/concentration.py`. The user set a max-2-per-club rule at the GW9
wildcard, where it cost **0.00** against the max-3 optimum. It then eroded:
GW10's Muharemovic -> Truffert took BOU to three and **nothing flagged it**,
because the rule lived only in `build_wildcard_now`'s `WC_VARIANT` and
`plan_gw` enforces only `C.MAX_PER_CLUB = 3`, the FPL limit. By GW12 the
recommended transfer would have taken a SECOND club to three. **The user
caught it: "Is it not strange that we made a rule against 3 of the same team
and its the 3rd week where we have this?"**

**Why a price and not a rule.** Restoring max-2 at GW12 cost **2.81 xp over
GW12-15**, where honouring it at GW9 had cost nothing. A binary rule cannot
express "free is worth taking, 2.81 is worth discussing". And S64 already
measured what the risk IS: same-club pairs are POSITIVELY correlated (+0.417
for two defenders sharing a clean sheet), so concentration raises variance
rather than lowering expectation -- worth 0.62 points of sd on a ~50-point
week. Real, and small.

    penalty = CLUB_PENALTY * (players beyond CLUB_CAP at any one club)

charged on the CHANGE, so a squad already over the cap is not billed for
standing still, and **symmetric**: at cap 1 it credits +1.50 for selling from
a doubled-up club, not only charges for buying into one.

**`CLUB_PENALTY = 0.0` is the default and the output is BYTE-IDENTICAL to the
pre-change code** -- verified by diffing full `plan_gw` runs, because a
decision tool that silently changes its advice is worse than one that cannot
express a preference.

**What it cost in the week it was restored: -6 realised points.** Odegaard
returned 1 (57 minutes, substituted) against Rayan's 2, while the
points-optimal Barry -> Calvert-Lewin returned 7 against 2. The -2.81 xp
estimate was over four gameweeks; one week came in at -6. That is the spread
this instrument cannot resolve, and the reason the preference is the user's
to price rather than the model's to impose.

**R66: a preference expressed once must live in the tooling, or it decays one
decision at a time.** The max-2 rule was honoured at the wildcard, broken two
gameweeks later by a recommendation that never mentioned it, and only noticed
three weeks after that.

---

## S70 — a STALE Understat costs nothing measurable

`fpl2/run_us_stale.py`. understat.com went down on 2026-11-05 and has served
one 26,719-byte holding page since. `understat.staleness` reported the gap
honestly and every live run printed a warning, but for FOUR WEEKS the only
thing said about its cost was "I have not measured it". This measures it.

**The outage itself cannot be measured** -- there is no fresh data to compare
against. The SHAPE can, on seasons where Understat is complete: freeze it at
GW20, forecast GW21-30, compare against the same model with Understat
current.

| arm | per gw | vs fresh | per season | t | MDE |
|---|---:|---:|---:|---:|---:|
| fresh | 59.427 | reference | | | |
| **frozen** | 59.583 | **+0.156** | **+5.9** | 1.67 | 10.0 |
| none | 58.204 | -1.223 | -46.5 | -1.06 | 122.2 |

**A frozen Understat scored slightly BETTER than a current one**, nowhere
near resolvable. And there is **no dose-response**: cost by weeks past the
freeze runs +0.000, +0.271, -0.125, +0.535, -0.021. If staleness hurt, that
column would trend; it does not.

### The control refuses to bound it, and that is worth stating

`none` -- dropping Understat entirely -- came in at **-46.5/season with an
MDE of 122.2**. That is not a measurement, it is a shrug. The arm meant to
bound the problem is too noisy to bound anything.

So the claim is narrow and should stay narrow: **staleness is not detectably
costly**. Whether Understat is worth carrying AT ALL is a different question
this design cannot answer, and M27's +47.7 xG remains the evidence for it.

### Why G = 4, and why more seasons will not help

Expected stats exist only from 2022-23, and `data.apply_coverage_mask` NaNs
2022-23 GW1-32 where they were never collected (M20). Four seasons carry
usable Understat and that is all there will ever be. At G = 4 the bar is
|t| > 3.18; nothing here is close.

### What changed as a result

The live warning is now INFORMATION rather than an alarm. It had been phrased
as `!! UNDERSTAT IS STALE` since M32 -- before anyone knew whether that
mattered -- and the honest version says the data is old, not that the
forecast is wrong.

**R67: an unquantified risk repeated weekly becomes a fact by assertion.**
The staleness warning was printed on every run for four weeks and quoted in
every recommendation as a live caveat. It was never evidence; it was a
reminder that evidence was missing, and it read as the former.

---

## M39 — a rolling window that moves when nothing moves

Found because the user asked for Understat to be triple-checked rather than
re-reported. The outage itself was already known and already priced (S70);
what nobody had looked at was what the FEATURES do while it lasts.

`_lagged_roll` was, since the beginning:

```python
return g.shift(1).rolling(window, min_periods=1).mean()
```

`min_periods=1` means the window returns the mean of **whatever survives in
it**. Two consequences, and the second is the one that matters.

1. A feature named `_r10` can be built from a single observation and is handed
   to the model as a ten-week mean. Thin, but at least static.
2. **The value keeps CHANGING while no new observation arrives**, because the
   surviving subset is re-weighted as old rows slide off the back.

Live, 2026-27. Understat died after GW8, so GW9-13 carry no `us_*` rows at
all. Between GW11 and GW14 not one new Understat observation existed anywhere
in the world, and `us_xg_r10` did this:

| player | GW11 | GW12 | GW13 | GW14 | |
|---|---:|---:|---:|---:|---|
| Barnes | 0.2359 | 0.2610 | 0.2953 | **0.3360** | **+42%** |
| Haaland | 0.8806 | 0.8986 | 0.9340 | 0.9167 | +4% |
| Semenyo | 0.0596 | 0.0609 | 0.0476 | **0.0388** | **-35%** |

The model's view of Barnes's xG rate rose 42% on nothing. It is not noise and
it is not staleness: a stale feature is at least honest about standing still.

### How much of the model this touches

**35 of 119 features are Understat-derived -- 29%.** At the GW14 decide week:

| group | features | non-NaN at GW14 |
|---|---:|---:|
| `_r3` | 10 | **0.0%** |
| `_r5` | 10 | **0.0%** |
| `_r10` | 10 | 61.7%, computed from GW4-8 only |
| `_career` | 5 | 87.1% |

Twenty of the thirty-five are absent for every player. The `60.9%` coverage
figure the live runner prints is a season average over GW1-13 and hides the
cliff completely: GW1-8 sit at 98-100%, GW9-13 at **exactly zero**.

### What was checked and found NOT to be wrong

`attach` could have zero-filled, which would be far worse than NaN -- a
confident wrong number instead of an absent one. It does not. The docstring's
claim holds: Haaland, Barnes, Semenyo and Gakpo all carry `None` for GW9-13.
Verbruggen reads `us_xg = 0.0` throughout and that is a real goalkeeper zero,
not a fill. Checked before reporting, because the opposite conclusion was the
tempting one.

### The first fix did not work, and the measurement is why

`MIN_COVERAGE` requires a fraction of the window to be present:
`min_periods = max(1, ceil(window * MIN_COVERAGE))`. It reads like the
obvious answer and it is **the wrong mechanism**. Run against the live panel:

| MIN_COVERAGE | Barnes `us_xg_r10` at GW14 | understat features present |
|---|---|---:|
| 0.0 (default) | 0.3360 | 30.1% |
| 0.34 | 0.3360 | 23.0% |
| 0.5 | **0.3360 -- untouched** | 19.9% |
| 1.0 | NaN | **12.4%** |

Barnes's window holds exactly 5 real values of 10 and clears a 0.5 floor. The
drift happens BETWEEN 10/10 and 5/10, so the only coverage that abolishes it
demands an observation in every one of the previous ten gameweeks -- which no
rotated player ever has. A coverage floor bounds how degenerate a window may
be. It does not bound drift. **This was caught by running the fix against the
real panel rather than against the synthetic series it was designed on.**

### The second fix, which is the right shape

`MAX_STALENESS` masks a row whose newest available observation is more than N
gameweeks old -- age 1 meaning the previous gameweek was observed. It
expresses the invariant directly: a lagged feature must not change when no
new observation arrived.

| MAX_STALENESS | Barnes GW11-14 | understat present | **non-understat present** |
|---|---|---:|---:|
| 0 (default) | 0.2359 -> 0.2610 -> 0.2953 -> 0.3360 | 30.1% | 91.3% |
| 5 | 0.2359 -> 0.2610 -> 0.2953 -> **NaN** | 12.4% | **91.3%** |
| 3 | 0.2359 -> **NaN** -> NaN -> NaN | 12.4% | **91.3%** |

It is surgical: the non-Understat features are untouched at every setting,
because they are not stale. It also bites outside this outage and should -- a
player eight weeks injured has carried a `points_r3` built from his last match
all along.

### Both default to OFF, and the live path is verified byte-identical

`MIN_COVERAGE = 0.0` and `MAX_STALENESS = 0` reproduce the previous
expressions exactly. Verified twice: on the feature frame, and on the live
GW14 projection re-run end to end -- **2,708 rows, max |delta| 0.000000000000**.

This is M38's rule applied again. Masking swaps a wrong moving number for the
training MEDIAN, which is what the imputer fills, and **it is not obvious that
an average player is a better guess than a drifting one**. Switching the
default without measuring would be the same mistake in the other direction.
S71 is the measurement; until it reports, the knobs exist and are off.

**R68: a window that re-weights is not the same as a window that is stale.**
Staleness was measured (S70) and found harmless; the drift inside it was a
different quantity that nobody had looked at, hiding behind the same word. The
tell was that the number MOVED -- a frozen source cannot move a feature, so
when it did, the feature was not reporting what its name said.

**R69: test a data fix against the data, not against the example that
motivated it.** `MIN_COVERAGE` passed a clean unit test built from a synthetic
outage series and did nothing at all to the real case it was written for. The
synthetic series was too short for the window to shed real values, which is
exactly where the drift lives.

---

## S71 — masking the drift is worth nothing during an outage, and the CONTROL is the finding

`fpl2/run_stale_mask.py`. M39 found that a rolling window re-weights while no
new observation arrives. This asks the only question that mattered for the
live run: with the source dead, is masking the drifting feature better than
letting it drift? It is NOT obvious -- the imputer fills NaN with the training
MEDIAN, so masking swaps a wrong moving number for an average player, and
either can be the lesser error.

S70's design reused: freeze Understat at GW20 on the four seasons where it is
complete, forecast GW21-30, vary only the masking. Metric 1, path-free,
paired on (squad, gameweek), season-clustered on G-1 df.

| arm | per season | se | t | p | MDE | seasons |
|---|---:|---:|---:|---:|---:|---:|
| fresh | reference | | | | | |
| **fresh_m3** | **+17.6** | 5.0 | **3.55** | 0.038 | 13.9 | **4/4** |
| frozen | +5.9 | 3.6 | 1.67 | 0.194 | 10.0 | 3/4 |
| frozen_m3 | +6.4 | 6.9 | 0.94 | 0.419 | 19.2 | 3/4 |
| frozen_m5 | -4.0 | 5.3 | -0.76 | 0.505 | 15.0 | 2/4 |
| none | -46.5 | 43.6 | -1.06 | 0.365 | 122.2 | 2/4 |

### The question asked: REFUTED

| contrast | pts/season | t | MDE | |
|---|---:|---:|---:|---|
| frozen_m3 - frozen | +0.5 | 0.05 | 27.0 | not resolvable |
| frozen_m5 - frozen | -10.0 | -1.50 | 18.7 | not resolvable |

Masking a drifting feature **during an outage buys nothing measurable**. So
`MAX_STALENESS` and `MIN_COVERAGE` stay at their OFF defaults for the live
path, which is the decision this was run to make. M39's mechanism is real and
its live cost is not resolvable -- the EIGHTH instance of the R31 pattern.

### The control arm was not supposed to be the result

`fresh_m3` exists only to make the difference-in-differences readable:
`MAX_STALENESS` masks every stale feature, not just the understat ones, so
`(frozen_m3 - frozen)` alone would credit staleness-masking with whatever
ordinary-absence masking does. The control came back at **+17.6 pts/season,
t 3.55, 4/4 seasons** (+17.1, +3.8, +26.0, +23.4) -- clearing both the MDE
rule and the G=4 bar of |t| > 3.18.

Masking stale features **when Understat is perfectly current** appears to be
worth real points. The mechanism is visible: with fresh data,
`MAX_STALENESS = 3` bites on about **6.9% of rows where the player actually
played** -- men returning from four or more weeks out, whose form features had
been carrying pre-absence numbers and drifting the entire time they were
gone. Roughly twenty players a week, re-ranked.

The difference-in-differences says the same thing from the other side:

    (frozen_m3 - frozen) - (fresh_m3 - fresh) = -17.1, t -2.86, MDE 16.7

the benefit of masking is +17.6 with the source alive and ~0 with it frozen.

### Why this is logged as OPEN and nothing has been switched on

1. **It was not pre-registered.** The arm was a control; the signal appeared
   IN the control. That is the forking path this project has rules about.
2. **One dose, no dose-response.** F10, M28 and S69 each established here
   that the dose curve is the finding and a single arm is not. `fresh_m5`
   was never run.
3. **+17.6 is an extrapolation.** Measured on GW21-30 -- the window the
   freeze design dictated -- then multiplied by 38. Early season carries far
   more short-history and never-played rows, so uniformity across a season is
   assumed, not shown.
4. **G = 4 for an inherited reason.** The holdouts came from S70, which needed
   seasons with Understat. This effect is mostly about NON-understat
   features and could run on eight seasons at roughly double the power.
5. **No shuffle control**, and p = 0.038 on 3 df is fragile. Drop 2023-24
   (+3.8) and the picture changes; keep it and it still wins 4/4.

**O62: is masking stale features worth ~+17.6 pts/season in ordinary
operation?** The test that would settle it: dose-response over
`MAX_STALENESS` in {0, 2, 3, 5, 8, 12}, eight seasons, measured across the
whole season rather than GW21-30, with a shuffle control on the staleness
key. If it survives, it is worth more than anything else currently open.

### A reporting inconsistency worth naming

The script prints `RESOLVABLE` for the DiD at t -2.86. The house MDE rule
(|mean| > 2.8 * SE) is equivalent to |t| > 2.8, which is **weaker** than the
G=4 bar of 3.18. The two criteria disagree in exactly that band and the label
flatters the result. Both are quoted above so the disagreement is visible
rather than resolved by whichever is convenient.

**R70: a result found in a control arm is a hypothesis, not a finding.** The
control was designed to be subtracted, not interpreted; it had no
pre-registered prediction, no dose curve and no placebo. Everything that makes
an arm trustworthy here was built for the arms being TESTED. Promote it to its
own experiment or do not act on it.

---

## S72 — the XI split IS a decision, and the complaint that prompted it was wrong

`fpl2/run_xi_signal.py`. Choosing ELEVEN FROM FIFTEEN happens every week and
had never been measured. Chip timing has S25, transfers S17, captaincy F18,
the opening squad S57; this one was simply assumed. It was put on the table
because over GW9-14 of 2026-27 the hindsight-perfect XI beat the chosen one
by 50 points and the bench scored double figures in five weeks of six.

Metric 1, path-free: every arm selects from the SAME fifteen, so only the
ordering differs, and all are scored on realised points rather than on the
signal that picked them. Eight seasons, G=8, bar |t| > 2.36.

| arm | per gw | vs xp/season | se | t | p | MDE | seasons |
|---|---:|---:|---:|---:|---:|---:|---:|
| **xp** | **58.707** | reference | | | | | |
| price | 56.859 | -70.2 | 7.9 | -8.84 | 0.0000 | 22.3 | 0/8 |
| form3 | 56.681 | -77.0 | 22.2 | -3.47 | 0.0103 | 62.1 | 1/8 |
| minutes3 | 54.373 | -164.7 | 7.0 | -23.51 | 0.0000 | 19.6 | 0/8 |
| shuffle | 54.131 | -173.9 | 23.1 | -7.52 | 0.0001 | 64.8 | 0/8 |
| *hindsight* | *72.906* | *+539.6* | *11.5* | *46.75* | *0.0000* | *32.3* | *8/8* |

**The entry condition passes emphatically.** xp - shuffle = **+173.9
pts/season, t 7.52, 8/8 seasons**, against five independent random draws
whose means spread by only 0.259 pts/gw -- so it is not one lucky null.

### The pre-registered prediction was wrong, and that is the useful part

The docstring, written before the run, called `minutes3` "the genuinely open
one": inside a squad of fifteen the manager already chose, most of the
remaining variance might be WHO STARTS rather than who is good. It is not
close.

    minutes3 - shuffle:  +9.2 pts/season, t 0.42, MDE 61.1  -- NOT RESOLVABLE

**Picking whoever has been playing is statistically indistinguishable from
picking at random.** The forecast is doing work no cheap proxy replicates,
and it beats price, form and minutes with every contrast resolvable.

### The observation that prompted this does not survive a baseline

The complaint was "hindsight beat us by 50 points over six weeks". Across
eight seasons the hindsight gap is **14.20 pts/gameweek**, and it is
strikingly stable -- 494, 508, 512, 539, 549, 555, 578, 582 per season. Six
gameweeks of it is **85 points**.

**GW9-14 came in at 50. The XI selection was BETTER than the eight-season
average, not worse.** The number that looked alarming was below par for a
ceiling nobody had ever measured.

This is the same error the noise-floor work exists to prevent, committed on a
quantity the floor does not cover: 112-125 points is the floor for a SEASON
TOTAL, and it says nothing about how far a weekly XI sits below hindsight.
A new quantity needs its own baseline; borrowing a neighbouring one is not a
baseline.

### What the 713-point span is not

random 54.131 -> xp 58.707 -> perfect 72.906 per gameweek. xp captures
**24.4%** of that span and the span is 713 pts/season. **This is not a prize
sitting on the table.** Hindsight is unplayable by construction, and most of
the remaining 539 is variance nobody forecasts -- who happens to score on a
given Saturday. The honest reading is that the span bounds the question, not
that three quarters of it is recoverable.

### Three limits, the first material

1. **The captain is bundled in.** `xi_value` counts the armband twice and
   `pick_captain` runs on the same signal, so every contrast is XI PLUS
   CAPTAIN and the doubled pick carries disproportionate weight. +173.9 is
   not a pure XI-selection number. Separating them needs a re-run with
   `captain_score` pinned to xp across all arms.
2. **Bench ORDER is unmeasured.** `fixed_squad_score` does not model
   autosubs, so a non-playing starter scores 0 in every arm alike. The
   between-arm comparison stays fair and the absolute level is understated
   for all of them, but the ordering of the four benched players is invisible
   to this instrument. Half the original question is unanswered.
3. The squads are `neutral_squads` synthetics, so this is about the RULE in
   general and not about any particular fifteen.

**O63: decompose XI selection from the armband, and build an autosub model.**
Until the first is done the size of the XI effect is known only in combination
with the captain; until the second, bench order cannot be tested at all.

**R71: baseline the ceiling before reading a gap as a problem.** "Hindsight
beat us by 50" is not a finding, it is a number without a comparison, and it
pointed the opposite way once it had one. Every gap-to-perfect needs its own
measured distribution before it means anything -- and the instinct that a
large gap indicates a defect is exactly backwards when the gap is mostly
irreducible variance.

**R72: a wrong pre-registered prediction is worth more than a right one.**
`minutes3` was expected to be competitive and came back at the null. Because
the prediction was written into the script before the run, the refutation is
evidence about the model rather than a story told afterwards about why the
number came out as it did.

---

## S73 — XI or armband? Both, and the ordering is not resolvable

`fpl2/run_xi_decomp.py`, closing the first half of O63. S72 found the shipped
signal worth +173.9 pts/season against a random legal XI. That number could
not be read as an XI result: `xi_value` counts the captain TWICE and picked
him with the same signal, so every arm differed in both decisions at once.

**`measure.fixed_squad_score` now takes `captain_score`.** `optimise.xi_value`
has accepted that argument since the captain work and its docstring says
exactly why -- "allows a captain rule to be tested without also perturbing
squad and XI selection" -- but it was never plumbed through to the Metric 1
scorer. So **every Metric 1 result on this project has measured XI AND
ARMBAND together**: S64, S65, S66, S69, S70, S71, S72. None is invalidated,
because both sides of each contrast were affected equally, but none of them
can say which decision did the work.

Three measurements, same arms, same squads:

    combined   selection AND armband on the arm   -- reproduces S72 exactly
    xi_only    selection on the arm, armband PINNED to xp
    cap_only   selection PINNED to xp, armband on the arm

| arm | combined | t | xi_only | t | cap_only | t | sum | interaction |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| price | -70.2 | -8.84 | -52.9 | -7.68 | -14.3 | -3.06 | -67.2 | -3.1 |
| form3 | -77.0 | -3.47 | -37.0 | -1.87 | -36.0 | -6.72 | -72.9 | -4.1 |
| minutes3 | -164.7 | -23.51 | -63.5 | -6.39 | -92.6 | -8.35 | -156.1 | -8.6 |
| shuffle | -173.9 | -7.52 | -94.0 | -3.51 | -74.4 | -7.43 | -168.4 | -5.5 |

S72's headline splits as **XI +94.0** (t 3.51, 7/8, MDE 75.0) and **armband
+74.4** (t 7.43, 8/8, MDE 28.1), with an interaction of +5.5 -- about 3%, so
the two decisions are near-additive. The combined column reproduces S72
exactly, which is the check that the new plumbing changed nothing it should
not have.

### The pre-registered prediction was wrong again

The docstring said, before the run, that the armband would carry more: one
pick counted twice out of twelve scoring slots, and the spread between best
and worst captain is far wider than between the 11th and 12th best player.
The point estimates say the reverse -- **XI 54%, armband 43%**.

### But "XI matters more" does not survive being tested

    (XI effect) - (armband effect) = +19.6 pts/season, t 0.56, MDE 97.4
                                     -- NOT RESOLVABLE

**The two are indistinguishable.** And the ordering of PRECISION runs
opposite to the ordering of SIZE: the armband effect is the smaller number
but measured far more tightly (MDE 28.1 against 75.0, 8/8 against 7/8),
because XI choice is noisier week to week. Reading either ranking as the
answer gives a different winner, which is how it is known that neither
reading is sound.

The defensible statement: **both decisions are real and roughly comparable;
which is larger cannot be determined from eight seasons.**

### 2024-25 inverts XI selection, and only XI selection

| season | XI effect | armband effect |
|---|---:|---:|
| 2018-19 | +131.0 | +36.9 |
| 2019-20 | +108.8 | +46.6 |
| 2020-21 | +97.2 | +81.7 |
| 2021-22 | +79.0 | +84.1 |
| 2022-23 | +170.9 | +86.7 |
| 2023-24 | +146.4 | +65.1 |
| **2024-25** | **-78.3** | **+128.7** |
| 2025-26 | +99.1 | +65.9 |

A random XI with a sensible captain **beat** the model's XI by 78 points in
2024-25 -- the only season of eight where XI selection loses, and the whole
reason the XI t is 3.51 while the armband's is 7.43. Its armband effect is
simultaneously the largest of the eight. **The same season has now broken
S13, F20, F21, O31 and this**, and nothing here explains why.

### An incidental finding worth keeping

`price_cap_only` is only **-14.3** against **-52.9** for its XI. Picking by
price gives a good armband almost for free -- expensive players are sensible
captains even when the ordering is otherwise poor -- which is why `price` is
the strongest of the heuristic arms on the combined metric.

### The test that could not fail

The first version of the armband unit test built its alternative captain
signal as `reversed(xp)`, which happened to leave the armband on the same
player, so it passed whether or not the passthrough was wired. Replaced with
a signal spiked on a named XI member chosen at test time. Negative control:
5 of 7 fail against the unplumbed `measure.py`.

**O63 remains open on its second half: bench ORDER.** `fixed_squad_score`
does not model autosubs, so a non-playing starter scores 0 in every arm
alike. Nothing here can test the ordering of the four benched players, and
nothing will until there is an autosub simulator.

**R73: comparing two effects means testing their difference, not comparing
their separate verdicts.** XI had the bigger point estimate, the armband had
the bigger t, and each reading named a different winner while the difference
itself was null at MDE 97.4. Two significant effects are not thereby ranked.

**R74: a parameter that exists and is never passed is a measurement nobody
made.** `captain_score` sat in `xi_value` for months with a docstring
explaining its purpose, and every Metric 1 result in the meantime quietly
conflated the two decisions it was built to separate. The capability being
present read as the question being answered.

---

## S74 / S75 — 2024-25 is a FORMATION failure, and S72/S73's control was unfair

> **SUPERSEDED BY M40 (2026-12-11), SAME DAY.** The formation was the real
> mechanism, but its CAUSE was a data defect one layer up: `"AM"` (Assistant
> Manager) was mapped to `"MID"`, putting 20 football managers in the midfield
> pool. **S74 below is dead in full** -- both its arms ran on squads stuffed
> with managers, so neither "Salah refuted for the XI" nor "Salah halves the
> armband" survives; it is re-run as **S74b**, where the XI question turns out
> to be moot and the armband effect is Salah almost entirely (+179.8 -> +80.9,
> not the +126.1 -> +67.1 recorded here). **S75's 2024-25 column is dead** and is re-measured in
> M40. What survives unchanged: S75's finding that the free-formation shuffle
> arm is an unfair control, and `f343_xp - free_xp = -29.6, 0/8`. Read the rest
> of this entry as the investigation that FOUND M40, not as results.

`fpl2/run_2425.py`, `fpl2/run_formation.py`. The season had broken five
results (S13, F20, F21, O31, S73). S73's version: a random legal XI with a
sensible captain beat the model's XI by ~65-78 pts/season, the only season of
eight where XI selection loses, while its armband effect was the largest of
the eight.

**Four hypotheses, three dead.**

| hypothesis | verdict |
|---|---|
| Salah's 344-point outlier | **refuted for XI**, confirmed for the ARMBAND |
| the model mis-ranks that season | **refuted** |
| the defensive-contribution rule | **refuted -- it postdates the season** |
| the formation search | **CONFIRMED** |

### S74 -- Salah explains the armband and not the XI

Remove a player from the selectable pool and re-measure; the forecast is not
refitted, because the question is about squad composition, not training.

| 2024-25 | XI effect | vs base | armband | vs base |
|---|---:|---:|---:|---:|
| base | -65.2 | -- | +126.1 | -- |
| **-Salah** | -74.9 | -9.7 | **+67.1** | **-59.0** |
| -second (control) | -66.8 | -1.6 | +109.8 | -16.2 |
| 2023-24 -top (control season) | +165.6 | +0.1 | +71.0 | -1.6 |

Removing him had to move the XI effect **+65** to restore it. It moved
**-9.7**, the wrong way. For the ARMBAND it halves the anomaly against a
-16.2 control, and in a normal season removing the top scorer moves the
armband -1.6. So Salah is roughly half the armband story and none of the XI
story.

**A seed caveat that applies backwards.** S74's base XI effect is -65.2 where
S73 reported -78.3 -- same code, different shuffle seed. **Per-season XI
figures carry about +/-13 of seed noise**, so the -9.7 and -1.6 above are
both inside it and only the negative conclusion survives. S73's pooled result
is unaffected (8 seasons, 3,636 squad-gameweeks); its per-season column
should not be read to better than +/-13, which was not stated when it was
recorded.

### The cross-season correlation that had to be thrown away

`corr(top scorer's margin, XI effect) = -0.875` over eight seasons, which
reads as the whole answer. **Drop 2024-25 and it flips to +0.380**, and the
armband correlation flips from +0.663 to -0.825. 2024-25's margin is 108
where every other season is 2-21. A line through one point five times the
range of the others is that point. It was nearly quoted as the mechanism.

### The model ranks 2024-25 BETTER than any other season

| season | rank corr (all) | FWD | marginal 11th-vs-12th captured |
|---|---:|---:|---:|
| 2022-23 | 0.369 | 0.415 | 23.1% |
| 2023-24 | 0.361 | 0.451 | 17.9% |
| **2024-25** | **0.381** | **0.492** | **22.9%** |
| 2025-26 | 0.348 | 0.448 | 8.1% |

Best of eight overall, best forwards, second-best at the marginal decision
that actually drives XI choice. Whatever fails that season, it is not the
ordering of players.

### S75 -- it is the FORMATION, and pinning it removes the inversion

2024-25 sits at a corner of the legal formation space no other season
approaches:

| season | xp formation | truth would pick | DEF gap |
|---|---|---|---:|
| **2024-25** | **4.87-2.13-3.00** | 3.95-3.27-2.78 | **+0.92** |
| all seven others | 3.37-3.81 DEF | within 0.2 of truth | -0.07..+0.19 |

4.87 defenders is pinned against the legal maximum of 5; 2.13 midfielders
against the legal minimum of 2. Separate choosing the SHAPE from choosing the
PLAYERS -- selection effect = xp fill minus random fill, armband pinned to xp
throughout:

| season | free | formation pinned | fixed 3-4-3 | formation cost |
|---|---:|---:|---:|---:|
| 2018-19 | +131.0 | +114.8 | +109.3 | -34.9 |
| 2019-20 | +88.7 | +53.4 | +56.9 | -10.7 |
| 2020-21 | +125.6 | +86.0 | +86.6 | -14.9 |
| 2021-22 | +81.4 | +61.6 | +62.8 | -34.1 |
| 2022-23 | +189.9 | +138.4 | +115.2 | -30.7 |
| 2023-24 | +165.5 | +108.0 | +118.2 | -18.2 |
| **2024-25** | **-65.2** | **+41.4** | **+51.5** | **-128.6** |
| 2025-26 | +91.5 | +108.9 | +80.9 | -51.6 |

**Pin the shape and the inversion vanishes.** The formation choice costs
-128.6 that season, two and a half times any other.

**The fix is NOT to stop searching.** `f343_xp - free_xp = -29.6 pts/season,
t -5.22, MDE 15.9, 0/8 seasons`: the free search beats a fixed 3-4-3
everywhere, 2024-25 included by 17.2. A good mechanism that fails badly once.

### The correction to S72 and S73

| control | selection effect | t | MDE | seasons |
|---|---:|---:|---:|---:|
| free formation | +100.8 | 3.69 | 76.4 | 7/8 |
| formation pinned | +88.9 | 7.40 | 33.6 | **8/8** |
| fixed 3-4-3 | +85.1 | 8.99 | 26.5 | **8/8** |

Under a free formation `best_xi` lets the SHUFFLE arm choose the shape that
maximises its own random draw. That is not a random control: it hands the
null an optimisation the real arm does not get. Measured, it is worth
**+13.9 pts/season to the null, 6/8 seasons -- and +134 in 2024-25**, the
largest of any season and exactly where the control appeared to win.

**S72's +173.9 and S73's +94.0 both inherit this.** The direction and every
conclusion stand -- the forecast beats random and all three cheap heuristics
-- but the honest selection effect is **+85 to +89 with about a third of the
error bar and 8/8 rather than 7/8**. Both were reported without noticing.

### What is still unexplained

The model predicts defenders at **1.88** in 2024-25, the LOWEST of eight
seasons, and fields **4.87** of them. The route from one to the other is not
established, and without it there is a diagnosis and no fix. **O64.**

**R75: a null that optimises is not a null.** The shuffle arm was allowed to
pick its formation, so it was not "a random XI" but "the best XI for a random
draw". The giveaway was available all along: the free comparison had three
times the MDE of the pinned one and lost a season the pinned ones won.
Whenever a control is handed the same freedom as the treatment, check what it
does with it.

**R76: when a season breaks N results, suspect the instrument before the
season.** 2024-25 broke five. One of the five turned out to be the control's
artefact amplified by a real mechanism, and the real mechanism (formation)
was never about the season being strange -- the search simply hits a corner
there. Five independent failures looked like a property of the data and at
least partly were a property of how it was measured.

---

## M40 — "AM" is Assistant Manager, not attacking midfielder

`fpl2/fpl2/data.py:21`. One dictionary entry.

```python
_POS_MAP = {"GK": "GK", "GKP": "GK", "DEF": "DEF", "MID": "MID",
            "AM": "MID", "FWD": "FWD"}        # <-- AM is ASSISTANT MANAGER
```

FPL introduced the Assistant Manager chip in 2024-25 at GW23. A manager fills
a SEPARATE chip slot for three gameweeks: never one of the fifteen, never in
the XI. The raw export labels them position `"AM"`. It was read as "attacking
midfielder".

**What reached the panel.** 20 football managers -- Arteta, Guardiola, Slot,
Moyes, Postecoglou -- as midfielders:

| | managers | real players |
|---|---|---|
| price | **0.5 - 1.5** | FPL floor is 3.8 |
| minutes, all season | **0** | -- |
| points per gameweek | up to **9.14** | -- |
| rows scoring with 0 minutes | **242** | **0 of 253,692** |

312 panel rows, one season, all MID.

> **SCOPE CORRECTED 2026-12-11 by O66.** "One season" is true of the ROWS and
> FALSE of the EFFECT. Walk-forward TRAINS on prior seasons, so a holdout on
> 2025-26 trains on 2024-25 and inherits the contamination. The live 2026-27
> model does too. The damage travels through TRAINING, not selection -- see
> O66 for the control that showed 2024-25 itself unchanged while 2025-26 and
> 2026-27 moved.

**Why it broke exactly the XI measurements.** `neutral_squads` optimises prior
points per unit cost, so a free asset scoring six a week is the most
attractive thing that can exist -- it bought managers into nearly every
2024-25 squad. The model correctly forecast ~0 for someone with no minutes.
`best_xi` therefore played five defenders and the legal minimum of two
midfielders. **And a random XI beat it by fielding managers and collecting
points no footballer earned.**

The within-squad midfield ladder is the whole story:

| 2024-25 MID xp by rank | #1 | #2 | #3 | #4 | #5 |
|---|---:|---:|---:|---:|---:|
| before | 5.19 | 0.64 | **0.01** | **0.01** | **0.01** |
| after | 7.25 | 5.15 | 4.16 | 3.30 | 2.18 |
| every other season | ~5.5 | ~4.2 | ~3.6 | ~2.9 | ~1.9 |

**The fix.** Leave `"AM"` unmapped; the existing `d[d["position"].notna()]`
filter on the next line drops all 322 raw rows. Nine lines changed, eight of
them comment.

**What it does to 2024-25.**

| | before | after |
|---|---|---|
| formation (D-M-F) | 4.87-2.13-3.00 | **3.28-4.28-2.44** |
| DEF gap vs optimum | +0.92 | **-0.02** (cleanest of any season) |
| XI selection effect | **-65.2** | **+162.8** (2nd best of eight) |
| formation cost | -128.6 | **-41.0** (normal range -11..-54) |

**What it does to the pooled results** -- the bug was injecting NOISE into
every eight-season result spanning 2024-25, not creating the headlines:

| control | before | after |
|---|---|---|
| free formation | +100.8, t 3.69, MDE 76.4, 7/8 | **+129.6, t 9.14, MDE 39.7, 8/8** |
| formation pinned | +88.9, t 7.40, MDE 33.6, 8/8 | **+100.0, t 9.35, MDE 29.9, 8/8** |
| fixed 3-4-3 | +85.1, t 8.99, MDE 26.5, 8/8 | **+93.6, t 10.83, MDE 24.2, 8/8** |

`f343_xp - free_xp` is **-29.6, 0/8 in BOTH runs**, unchanged: the formation
search still earns its place against a fixed 3-4-3.

**Tests.** `fpl2/tests/test_assistant_manager.py`, 6 tests, negative-
controlled -- 4 failed against the unfixed code with the right symptom. A
seventh was written and DELETED: asserting `"AM" not in positions` passes both
before (AM became MID) and after (AM dropped), so it tested nothing.

The load-bearing one is `test_nobody_scores_without_playing`: FPL awards no
points to a player with zero minutes, true for all 253,692 real rows and false
for all 242 manager rows. It catches this defect without naming it.

### What M40 invalidates

| result | status |
|---|---|
| S74 (Salah) | **DEAD in full** -- both arms on corrupted squads |
| S73 per-season 2024-25 | **DEAD** -- the XI inversion was this bug |
| S75 2024-25 column | **re-measured above** |
| S13, F20, F21, O31 | **UNVERIFIED** -- the other four results 2024-25 "broke" |
| S64-S72 pooled | direction holds, error bars were inflated by this |

**R77: a season that breaks N results is a data defect until proven
otherwise.** R76 said suspect the instrument; that was right and aimed at the
wrong layer -- the measurement was fine, the panel was not. Five independent
failures in one season out of eleven is not a property of football.

**R78: price and minutes are free integrity checks.** FPL's floor is 3.8m and
no one scores on zero minutes. Both were violated 242 times in a panel that
had been measured against for months. Neither was ever asserted. A cheap
invariant on a loaded frame is worth more than a careful experiment on it.

**R79: a one-word gloss in a lookup table is a silent modelling decision.**
`"AM": "MID"` reads as a typo-level detail and was worth 228 points a season
in a headline result. Expansions of ambiguous codes belong in a comment at the
point of mapping.

---

## O65 — rebuilding the panel from source destroys the live season

Found while fixing M40. `data.build_panel(load_raw(extended=True))` produces
every season from the historical CSV, but the CURRENT season reaches the panel
only through the live FPL API in `run_live_chip.py`. A rebuild the documented
way silently dropped all **9,267 rows of 2026-27**, leaving a panel that looks
complete and ends in May.

Caught only because the row delta was -9,579 where M40 predicts -322. The fix
for M40 was then applied surgically to a backup instead, verified identical to
a full rebuild across all 37 columns for 2024-25 before writing.

**FIXED 2026-12-11.** `fpl2/fpl2/data.py`, purely additive (63 lines, 0
deletions; the first 210 lines are byte-identical):

| added | does |
|---|---|
| `live_season()` | the season in progress, from the live cache. Globs `fpl2_live*.pkl` rather than hardcoding `2627`, so next season needs no edit |
| `load_raw_live()` | `load_raw` plus the season in progress -- **37 call sites hand-roll this concatenation** |
| `write_panel()` | writes the shared cache, **raising** if the live season is missing |

**The guard is on the WRITE, not the build.** A historical-only panel is a
legitimate thing to construct -- reproducing an old result, or a negative
control -- while writing one over the shared cache never is.
`allow_incomplete=True` says you meant it.

9 tests, negative-controlled: all 9 failed against the unfixed module. The
refusal names the missing season, and one test asserts the live panel ON DISK
still carries it, so a future truncation is caught by the suite rather than by
a row count that happened to disagree.

Related to the S70 note that a cache with no producer ages silently -- this
was the same cache with a producer that quietly truncated it.

---

## M41 — twelve scripts read the live cache from `/tmp`, which no longer exists

Found while fixing O65. The live-season cache is referenced two ways:

| path | scripts |
|---|---|
| `C.cache("fpl2_live2627.pkl")` | 25 |
| **`/tmp/fpl2_live2627.pkl`** | **12** |

`/tmp/fpl2_live2627.pkl` **does not exist** -- `/tmp` is cleared on reboot --
so all twelve raise `FileNotFoundError` on their first data load:

`run_captain_squad.py`, `run_captain_rules.py`, `run_captain_floor.py`,
`run_captain_control.py`, `run_g8.py`, `run_g9.py`, `run_g9_detail.py`,
`run_g9_xi.py`, `run_g9_sim.py`, `run_ceiling_gate.py`,
`run_ceiling_minperiods.py`, `diag_new_players.py`.

Confirmed by direct read, not inferred from the path.

**FIXED 2026-12-11 (O67)** -- all twelve repointed at `data.load_raw_live()`.
Each diff is the intended two-lines-to-one and nothing else, verified file by
file against a backup; all twelve compile.

**It is NOT sufficient on its own, and the entry should not be read as "the
twelve now run".** Every one still needs at least one OTHER missing `/tmp`
artefact:

| missing | needed by | producer |
|---|---|---|
| `fpl2_captain_forecasts.pkl` | 4 captain scripts | `run_captain_floor.py` |
| `fpl2_ext_understat.pkl` | 5 ceiling/g9 scripts | `run_g9.py` and others |
| `fpl2_xp_2627.pkl`, `fpl2_ext_all.pkl` | `run_g8`, `diag_new_players` | `run_g8.py` |
| `fpl2_g9_arms.pkl` | `run_g9_detail` | `run_g9_detail.py` |

**Every one has a producer in the repo** and several scripts rebuild their own
cache when it is absent, so these results are RECOVERABLE -- there is an
implicit ordering (producer first, consumers after) that nothing documents --
rather than lost. That corrects this entry's original claim that they "cannot
currently be reproduced at all". **O68: document or encode that ordering.**

**Proven end to end:** `diag_new_players.py`, one of the self-healing ones,
now runs to completion in 95s.

### A bug I introduced into the O65 fix, and the tests that covered for it

The first `_live_cache_path()` globbed `fpl2_live*.pkl` and took the last
alphabetically. Four files match that glob:

```
fpl2_live2627.pkl        <- the season cache, wanted
fpl2_live_chip_out.pkl
fpl2_live_fixtures.pkl
fpl2_live_proj.pkl       <- what it actually picked
```

`load_raw_live()` therefore loaded the WRONG frame -- **115,976 rows instead
of 122,527** -- and `live_season()` still returned `"2026-27"`, because the
wrong file carries that season too.

**All 9 tests passed over it.** They asserted that the live season was
PRESENT and never that the RIGHT FILE supplied it. The failure surfaced only
because the end-to-end proof run crashed inside `walk_forward` on a 0-row team
frame.

Fixed with a strict `^fpl2_live\d{4}\.pkl$`, the trap documented at the point
of definition. Three tests added; negative-controlled by restoring the loose
glob, which fails exactly 2 of them while the other 10 pass -- the
demonstration that the original suite was blind to it.

**R85: a refactor's test is EQUIVALENCE with what it replaces, not a property
both versions happen to share.** `load_raw_live()` must be indistinguishable
from the two lines it was extracted from. That test catches this instantly;
"does it contain the live season?" never can. Third test-that-cannot-fail
today, and the only one that shipped inside a fix.

---

## S74b — S74 re-run on the corrected panel: the XI question is moot, the armband holds

`fpl2/run_2425.py`, unchanged, re-run after M40. S74's original question --
"does removing Salah restore XI selection in 2024-25?" -- **no longer has an
object**. There is no inversion left to explain.

| 2024-25 | XI effect | vs base | armband | vs base |
|---|---:|---:|---:|---:|
| base | **+162.8** | -- | **+179.8** | -- |
| -Salah | +134.4 | -28.4 | **+80.9** | **-98.9** |
| -second (control) | +165.2 | +2.4 | +160.5 | -19.3 |

| 2023-24 (control season) | XI effect | vs base | armband | vs base |
|---|---:|---:|---:|---:|
| base | +165.5 | -- | +72.7 | -- |
| -top | +165.6 | +0.1 | +71.0 | -1.6 |
| -second | +162.7 | -2.8 | +84.8 | +12.1 |

**2024-25 XI +162.8 vs 2023-24 XI +165.5.** The two seasons are
indistinguishable. Everything S73 recorded as a 2024-25 XI anomaly, and the
three hypotheses S74/S75 killed to explain it, were the `"AM": "MID"` line.

**The armband outlier is real and it is Salah.** 2024-25's armband effect is
+179.8 against 2023-24's +72.7, two and a half times. Removing Salah takes it
to **+80.9, landing on 2023-24's +72.7**. He does not explain half the excess
as the corrupted run said -- he explains essentially all of it.

Controls hold: removing the SECOND scorer moves it -19.3, and in a normal
season removing the TOP scorer moves it -1.6.

**Two caveats, stated because the corrupted version of this entry was read
more confidently than it deserved.** The -19.3 control move is comparable to
the +/-13 seed noise on per-season figures, so the control is "roughly
nothing" rather than cleanly zero; -98.9 is far outside it. And this rests on
ONE season against ONE control season, not on eight.

### What the corrupted S74 got right and wrong

| claim | corrupted | corrected |
|---|---|---|
| Salah refutes the XI anomaly | "refuted, moved -9.7 the wrong way" | **moot -- no anomaly exists** |
| Salah explains the armband | "roughly half, +126.1 -> +67.1" | **essentially all, +179.8 -> +80.9** |

The qualitative armband conclusion survived a defect that corrupted both arms
of the experiment. That is luck, not robustness: the managers inflated the
squads both arms drew from, and the contrast happened to survive it.

**R80: when a defect invalidates an experiment, re-run it before trusting the
half that still looks right.** The armband conclusion was correct and its
magnitude was wrong by a factor of nearly two. Reporting "S74's armband
finding survives M40" without the re-run would have carried the wrong number
forward.

### Still unverified after M40

S13, F20, F21 and O31 -- the four other results 2024-25 "broke" -- have not
been re-checked against the corrected panel. **O66.**

---

## O66 — the other four results 2024-25 "broke": one was M40, in a different season

M40 closed S73. The ledger said 2024-25 also broke **S13, F20, F21 and O31**,
and the obvious guess was that one bug explained all five. It does not.

**The control.** `_POS_MAP` reverted to `"AM": "MID"`, everything else held,
`data.py` restored afterwards and verified by checksum AND `git status`.

| result | verdict | attributable to M40? |
|---|---|---|
| S13 | **sound** | no |
| F20 | **recorded verdict confirmed** | **YES -- via 2025-26** |
| F21 | 2024-25 recovered | **no** -- F22's chip-starvation fix |
| O31 | **premise dead** | no |

### The mechanism is TRAINING, not selection

| F20, K=4 | 2023-24 | 2024-25 | 2025-26 | 2026-27 |
|---|---:|---:|---:|---:|
| with the bug | 2040 | 1969 | **1900** | **603** |
| with the fix | 2040 | 1969 | **1863** | **663** |

**2024-25 itself is byte-identical both ways**, in F20 and F21 alike. The
season that moves is the one AFTER it. Managers never entered a squad here:
the simulator picks on **xp**, which is ~0 for a player with no minutes.
`neutral_squads` picks on **realised points per cost**, which is why Metric 1
(S73/S74/S75) was destroyed and the simulator was not. The damage reached
2025-26 and the LIVE 2026-27 by poisoning the training data.

### F20: the bug was a live trap

| gate | with the bug | with the fix |
|---|---|---|
| K=2 | 3/3 +67 **PASS** | 2/3 +57 FAIL |
| K=4 | 3/3 +47 **PASS** | 2/3 +34 FAIL |
| K=8 | 3/3 +45 **PASS** | 2/3 +22 FAIL |

F20's recorded verdict is "fails its declared 3/3 gate at 2/3, shipped OFF".
The FIXED code reproduces that exactly. **Anyone re-running F20 on the buggy
code would have seen 3/3 PASS and shipped a fix that does not work.** The
contamination manufactured a passing gate in the one season that decides it.

### F21 and O31: not M40

F21's 2024-25 is **+258 in BOTH arms**. The recorded -156 was F22/O32's
chip-starvation bug (one chip per gameweek in fixed priority order, so
2024-25 played 6 of 8), already fixed. On current code all eight chips play
and 2024-25 is the BEST chip season, not the worst. O31 asked "why does
2024-25 lose under every chip policy?" -- it now loses under none (A +178,
B +35, C +101, D +156, secretary +258). **O31's premise is gone and its
untested hypothesis -- "do not wildcard a squad that is already
outperforming" -- never needed testing.** M40 did move F21's 2025-26, -1 to
+118, by the same training route.

### S13: sound, and argued rather than measured

S13 rests on a season-total ordering (Salah 344, second 236) and on how often
each model captains him (GBDT 15/38). Managers exist for 16 gameweeks so they
never enter a full-season top twelve, and the model forecasts ~0 for them so
it would never captain one. **Stated as reasoning, not as a re-run.**

### Two failures of my own, recorded because they cost an hour

**The first A/B was void.** I swapped `fpl2_panel_us.pkl` and got identical
results, and briefly read that as "no effect". `run_minutes_fix.py` and
`run_chip_policy.py` never open that file -- they build the panel from
`data.load_raw()` every run. Both arms ran the FIXED code and identical output
was guaranteed by the design. One `grep` for what the scripts load would have
caught it beforehand; I ran it afterwards.

**A wait-loop that could not terminate.** `until ... ! pgrep -f plan_gw.py`
matches the waiting shell itself, whose command line contains the string. It
span 72 minutes after the planner had finished in two.

**R81: a negative control must revert the FIX, not the artefact the fix
produced.** M40 lives in `data.py`; the panel is downstream of it. Swapping
the downstream artefact tests nothing when the code rebuilds it.

**R82: "one bug explains all N" is a hypothesis, not a simplification.** Five
results broke in 2024-25. One was M40 in 2024-25, one was M40 in 2025-26, two
were a different bug already fixed, one was never broken. The tidy story was
wrong in every particular except the count.

**R83: a defect in season S contaminates every holdout AFTER S.** Walk-forward
trains on the past, so bad rows propagate forward indefinitely. The blast
radius of a data defect is never the season it sits in.

### GW15 re-planned on the corrected model

Unchanged: **Muharemović -> Thiaw** (+2.11 over GW15-18), **Haaland captain**
(5.52), vice Barnes (4.44), XI 47.08 xp. All 15 verified available against the
API (`status == "a"`), not the planner's own column. The contamination did not
change this week's decision.

---

## S72b / S73b — S72 and S73 re-run on the corrected panel

Both use Metric 1 (`neutral_squads`), the instrument M40 destroyed, so both
needed re-running. `run_xi_signal.py` and `run_xi_decomp.py` unchanged.

### S72b — every conclusion survives and strengthens

| arm | vs xp, pts/season | t | MDE | seasons |
|---|---:|---:|---:|---:|
| shuffle | **-207.0** | -11.75 | 49.3 | 0/8 |
| price | -69.4 | -8.63 | 22.5 | 0/8 |
| form3 | -101.4 | -19.03 | 14.9 | 0/8 |
| minutes3 | -176.4 | -13.03 | 37.9 | 0/8 |
| hindsight | +530.4 | +38.61 | 38.5 | 8/8 |

**xp - shuffle: +173.9 -> +207.0, t 7.52 -> 11.75.** All three cheap
heuristics are beaten with every contrast resolvable at 8/8. xp captures
**28.1%** of the random-to-perfect span; the span is 737 pts/season.

### S73b — the decomposition

| | recorded (corrupted) | corrected |
|---|---:|---:|
| combined | +173.9 | **+207.0**, t 11.75, 8/8 |
| XI alone | +94.0 (54%) | **+121.2 (59%)**, t 11.41, MDE 29.7, 8/8 |
| armband alone | +74.4 (43%) | **+79.9 (39%)**, t 5.45, MDE 41.1, 8/8 |
| interaction | +5.5 | +5.8 |

### The ordering: still not resolvable, and now straddling the two bars

```
(XI effect) - (armband effect) = cap_only - xi_only, paired per squad-gameweek

  mean +41.3 pts/season   se 16.6   t 2.49   MDE 46.4   6/8 seasons

  t-bar at G=8 (|t| > 2.36)  ->  SIGNIFICANT
  MDE        (|t| > 2.80)    ->  NOT RESOLVABLE
```

S73's headline -- "the ordering is not resolvable" -- **stands, for a
completely different reason than when it was written.** Before: t 0.56,
nowhere near either bar. Now the gap has DOUBLED (+19.6 -> +41.3) and the
error bar more than HALVED (MDE 97.4 -> 46.4), and it misses the house bar by
5 points.

**This is the documented inconsistency in our own criteria surfacing on a live
result.** *(O80 resolved it: 2.8 is the G -> infinity limit and the correct
G = 8 factor is 3.261, so this misses by 12.7 rather than 5.1. The call below
was right and its margin understated.)* "Resolvable" is |mean| > 2.8*se, i.e. |t| > 2.8, which is STRICTER
than the G=8 t-bar of 2.36. A t of 2.49 falls in the window between them. By
the standard this repo uses, it is not resolved, and it is NOT reported as
resolved.

Per season, with the two dissenters marked:

| season | gap |
|---|---:|
| 2018-19 | +94.1 |
| 2019-20 | +62.3 |
| 2020-21 | +15.4 |
| 2021-22 | **-5.1** |
| 2022-23 | +84.1 |
| 2023-24 | +81.3 |
| 2024-25 | **-35.0** |
| 2025-26 | +34.2 |

2024-25 going negative agrees with S74b independently: that is the season
whose ARMBAND effect is the outlier (+179.8), so the armband outweighing the
XI there is one fact seen twice.

### The caveat that survives all of this

**S72b and S73b still use the free-formation shuffle as their null**, which
S75 showed hands the null an optimisation worth ~+13.9/season (it may pick the
formation that best fits its own random draw). These re-runs correct M40, NOT
that. **S75's pinned-formation figures (+100.0, t 9.35, MDE 29.9, 8/8) remain
the cleaner measurement of the same quantity.**

**R84: removing noise moves every effect the same way.** M40's correction
strengthened S72, S73, S75 and the S75 controls without reversing a single
direction, and shrank every error bar. A defect that flips a sign is a
different animal from one that adds variance; this was the second kind
everywhere except 2024-25's Metric 1, where it was the first.

---

## O68 — the /tmp artefact family: durable, and failures that name their producer

O67 fixed ONE `/tmp` path. Mapping the rest found **18 intermediate artefacts
under `/tmp`, of which exactly one still existed.** A reboot had taken the
captain, g8/g9, gate and noise-floor families with it.

### Three distinct defects

**1. The scratch directory.** 15 bakeoff-family scripts had

```python
SCRATCH = Path(os.environ.get("BAKE_DIR", "/tmp/bakeoff"))
```

`/tmp/bakeoff` did not exist and **nothing in the repo ever called
`SCRATCH.mkdir(...)`**, so on a fresh machine the first write failed. The
`BAKE_DIR` escape hatch was documented nowhere.

Fixed in `config.py`, mirroring the `CACHE` idiom immediately above it --
which exists because caches were moved out of `$HOME` for the same reason on
2026-10-29. `SCRATCH` now defaults to `data/scratch`, is created at import,
and `BAKE_DIR` still overrides. 15 scripts repointed at `C.SCRATCH`.

**2. The artefacts themselves.** 34 literal `"/tmp/fpl2_*.pkl"` references
across 16 files, moved to `C.cache(...)`. Producer and consumer move together,
so nothing can go half-migrated. Every changed line is a path swap or an
added config import, verified file by file against backups.

**3. The ordering was invisible at the point of failure.** `run_captain_squad`
needs a pickle only `run_captain_floor` writes; without help that is a bare
`FileNotFoundError` on a path. Added `C.require(path, produced_by)`:

```
data/cache/fpl2_captain_forecasts.pkl is missing. It is produced by
`run_captain_floor.py` -- run that first. (Intermediate artefacts are
producer-first; see O68.)
```

Wired into **9 call sites**. `run_captain_floor.py` is deliberately NOT
wired -- it PRODUCES the forecasts and must rebuild them, not raise.

### Still open: two genuine orphans

| artefact | read by | producer |
|---|---|---|
| `fpl2_features.pkl` | `run_g4.py`, `run_gate_g2.py` | **NONE in the repo** |
| `fpl2_featnames.pkl` | `run_g4.py`, `run_gate_g2.py` | **NONE in the repo** |

Nothing writes either. **`run_g4.py` and `run_gate_g2.py` cannot be run at
all**, and no ordering fixes that -- the producer was never committed, or was
an ad-hoc command in a past session. They are not wired to `require()`
because there is no producer to name. **O69.**

19 tests. Negative-controlled: 7 of the first 8 failed against the unfixed
config (the 8th is O67's regression guard, already green by construction and
labelled as such).

**R86: an escape hatch nobody documents is not an escape hatch.** `BAKE_DIR`
had been there all along and would have made every one of these scripts
survivable. Nothing mentioned it in any README, session note or docstring.

**R87: a default that points outside the project will eventually be cleared.**
`$HOME` in October, `/tmp` now -- the same defect twice, found both times
only after data had already been lost.

---

## O69 — the two artefacts nothing produced, and what running them revealed

`run_g4.py` and `run_gate_g2.py` opened `fpl2_features.pkl` and
`fpl2_featnames.pkl`. **Nothing in the repo wrote either.** They were an
ad-hoc command in some past session; when /tmp was cleared both scripts
became unrunnable, and no producer-first ordering (O68) fixes that, because
there was no producer.

They were never a missing cache. They are exactly what `features.build(panel,
tf)` returns -- a call made **64 times elsewhere in the repo**. Added
`features.build_cached(panel, fixtures, rebuild=False)`, which builds, writes
both files and memoises, and pointed both scripts at it.

Also wired `run_gate_g2.py`'s xp cache to `C.require(..., "run_g4.py")` --
`run_g4.py` writes `fpl2_xp.pkl` and `run_gate_g2.py` consumes it, so the
chain is now named at the point of failure. And three `print` statements
still announced `/tmp` destinations after O68 moved the files.

### `run_g4.py` now runs -- and does not reproduce its own docstring

228s, exit 0, forecasts written. The figures annotated in the script as the
expected baseline:

| | recorded in the docstring | this run |
|---|---|---|
| clean-sheet AUC | 0.6036 / 0.6177 / 0.6177 | 0.5923 / 0.6286 / 0.6246 |
| a90max | 0.289 | 0.473 / 0.489 / 0.484 |
| xp max | 5.04 | 9.67 / 10.02 / 8.50 |

The AUCs land within about +/-0.01 either way, so the team model is
recognisably the same. **The rate tails are not**: `a90max` is ~1.7x the
recorded value and `xp max` roughly 2x.

**I cannot attribute the difference, and will not guess.** The recipe is
INFERRED from how the frame is consumed, not recovered. Candidate causes
include `USE_UNDERSTAT_FEATURES` (now defaults True), a different panel era,
or a cap applied in the lost producer -- `xp max 5.04` has the look of a
capped number. Distinguishing them means rebuilding under each hypothesis and
comparing, which is **O70**, and even then there is no ground truth to check
against, because the artefact that produced the recorded figures is gone.

**Until O70 settles it, figures from `run_g4.py` and `run_gate_g2.py` are not
comparable to anything recorded before the artefact was lost.** That caveat
is in both scripts and in `build_cached`'s docstring, and a test asserts it
stays there.

8 tests, negative-controlled: 7 of 8 fail against the unfixed scripts.
The 8th (`test_no_script_announces_a_tmp_destination`) is a **weak** guard --
its regex `[^)]*` stops at the `)` inside an f-string format spec, so it never
matched `run_ceiling_gate.py`'s message. That one was found and fixed by hand,
not by the test. Recorded here rather than quietly left to look like coverage.

**R88: a stale baseline in a docstring is a claim, and running the code is
how you find out it is false.** These numbers sat in `run_g4.py` as "was
0.6036/0.6177/0.6177" through every session that could not run the script.

### The chain runs end to end -- and that is how this was found

`run_g4.py` (228s) writes `fpl2_xp.pkl`; `run_gate_g2.py` consumes it and
completes, printing the declared gate verdict. Both scripts work for the
first time since /tmp was cleared.

Running `run_gate_g2.py` is what surfaced the G2 discrepancy noted in that
entry above: same FAIL verdict, opposite signs on both honest-prior seasons.
**Nothing short of executing it would have found that** -- the script had
been unrunnable, so no session could check the recorded reasoning against
the code that produced it.

One correction to my own first reading: 2023-24's +0.000 is NOT structural.
`Reliability.apply` falls back to within-season evidence when the prior table
is empty, so a nonzero delta is possible there; the correction simply got no
purchase. The gate is not unpassable by construction.

**R89: "make it runnable" and "make it reproduce" are different jobs.** O69
did the first. Nothing yet does the second, and the artefact that would
settle it no longer exists.

**R90: an unrunnable script freezes its recorded conclusions beyond
challenge.** G2's reasoning stood unexamined from 2026-10-20 because the only
code that could test it would not start.

---

## O70 — the baseline cannot be reproduced, because the engine that made it was never committed

O69 left `run_g4.py` running but not reproducing its own annotated baseline.
O70 asked which feature recipe closes the gap. **None can**, and the reason is
not a recipe.

### Q1 — Mechanism 1 is feature-independent, proved by running it

`run_g4.py`'s clean-sheet mechanism consumes only `tf` and `team.*`;
`feats`/`names` are never passed to it. Rather than assert that from reading
the code, the AUC was computed under two different feature recipes:

| season | understat ON | understat OFF | recorded | delta |
|---|---:|---:|---:|---:|
| 2023-24 | 0.592251 | 0.592251 | 0.6036 | -0.0113 |
| 2024-25 | 0.628644 | 0.628644 | 0.6177 | +0.0109 |
| 2025-26 | 0.624640 | 0.624640 | 0.6177 | +0.0069 |

**Identical to six decimals** across recipes carrying 93 vs 100 feature
names. So the gap is DATA-level and no feature recipe can touch it.

### Q2 — my understat hypothesis was WRONG

M32 (2026-11-05) found a kickoff-time format clash that coerced 113,582 rows
to `NaT` and silently deleted Understat from four seasons -- fixed AFTER the
recorded run. I predicted that turning understat off would move the tails
toward the recorded 0.289 / 5.04. **It does not:**

| | a90max | xp_max |
|---|---|---|
| understat ON | 0.473-0.489 | 8.50-10.02 |
| understat OFF | **0.473-0.489** | 9.08-11.77 |
| recorded | 0.289 | 5.04 |

`a90max` is *identical* between arms -- the per-90 rate features are
FPL-derived and do not depend on the flag at all -- and `xp_max` moves
FURTHER away. Distance to recorded: 0.193 either way. Hypothesis refuted.

### The actual answer

| | date |
|---|---|
| G2 + `run_g4` baseline measured | **2026-10-20** |
| `fpl2` first committed (`6c1bbcb`) | 2026-10-23 |
| `run_g4.py` enters the repo (`bfddd27`) | 2026-10-29 |
| M32 restores Understat (`38da352`) | 2026-11-05 |

The G2 entry was committed *in the same commit that added `fpl2`*. And
**no Python file was ever committed before 2026-10-23** -- at `717943b` the
repo held 126 files, all data and README. The predecessor engine that
produced these figures was never under version control.

This is O69's failure mode one level up: not a lost artefact, a lost
codebase. `run_g4.py`'s stale baselines are retired and replaced with values
measured on this engine, with the provenance stated in the docstring.

### Scope -- O71

The ledger carries **135 dated measurements from 2026-10-19..22**, against 32
dated on or after 2026-10-23. The majority of recorded results predate the
engine now in the repo.

**This does NOT make them wrong, and no global verdict is issued here.** It
makes them unreproducible in this codebase. Some have already been superseded
by re-runs on `fpl2` (S72b/S73b, O66). **Which of the 135 have NOT been
re-run is the open question, and that list is O71.** G2 is one confirmed
case: re-run in O69, same verdict, opposite signs on both honest-prior
seasons.

**R91: a result is only as durable as the code that produced it, and this
repo committed its data for three months before it committed any code.**
2026-07-24 for `data/`; 2026-10-23 for the engine.

**R92: "which configuration reproduces X" presumes X came from a
configuration.** Two arms were run before the question was checked for that
presumption; the git history answered it in one command.

---

## O71 — which pre-engine results have not been re-run, and what two of them did

O70 found that no Python was committed before 2026-10-23, so results measured
before then came from an engine that no longer exists. O71 asks which are
still standing on it.

### The inventory

Parsing all 271 ledger sections rather than counting date mentions:

| | count |
|---|---:|
| sections carrying any date | 57 |
| **pre-engine dates only** | **37** |
| both pre and post (re-run) | 5 |
| post-engine only | 15 |
| no date at all | 214 |

The 37 split: **11 gates** (Part 2b), 12 methodological post-mortems
(Part 4), 13 open-question findings (Part 5), 1 withdrawn claim (Part 3).

**The gates are the load-bearing set** -- they decide what gets adopted.
Part 4's are lessons whose value does not depend on exact figures.

| gate | script | status |
|---|---|---|
| G1, G2, G4, G8, G9 | yes | re-runnable |
| G3, G3b, G6, G6b, G7, G10, NEW-PLAYER COLD START | **NONE** | **FROZEN** |

**Seven gates have no implementing code anywhere in the repo** -- `grep`
returns zero scripts for each. Their implementations were never committed,
exactly like the engine. Six of the seven are recorded FAILs, which is the
asymmetric risk: **an idea stays rejected on evidence nobody can re-check.**

### Two gates re-run. Both verdicts held. Both sets of numbers moved a lot.

**G2** (O69): FAIL held at 2/3, but the sign flipped on both honest-prior
seasons, contradicting the recorded "rejected on its merits" reasoning.

**G1 -- the master gate, re-run 2026-12-11.** This is why the legacy signal
is still in use.

| season | recorded 2026-10-20 | O71 re-run |
|---|---:|---:|
| 2023-24 | -282 | -113 |
| 2024-25 | -584 | -233 |
| 2025-26 | **-212** | **+137** |
| **mean margin** | **-359** | **-70** |
| seasons won | 0/3 | **1/3** |

**G1 still FAILS** -- it requires 3/3 and a mean above +148, and -70 is not
close to that. **The legacy signal stays and the gate was not adjusted.**

But the deficit closed by **289 points**, from roughly 2.4x the noise floor
against to about half of it, and **2025-26 flipped from -212 to a win**.
2025-26 is precisely the season that HAS `tackles`, `recoveries` and
`clearances_blocks_interceptions`; the recorded diagnosis blamed the whole
loss on those being NaN before it. The re-run is consistent with that
diagnosis and shows M32, M40 and the panel correction materially closed the
gap the original run measured.

**This does not reopen G1.** It says the rebuilt model is now far closer to
legacy than the ledger records, and that the next honest test is a fresh
declaration, not a reinterpretation of this one.

### Still not re-run

**G4, G8, G9** have scripts and have not been re-run. G4's own section is a
declaration whose RESULT sits elsewhere. That is the next tranche.

### Two defects in the ledger itself

**M19 appears twice** (L397 and L432) with the same title, same numbers
(0.916/1.006/1.046, -83 pts/season, spearman +0.0011) and lightly reworded
prose. An editorial duplicate, not two results.

**My own first tally was wrong** and is recorded because it nearly shipped:
reading a fixed 60 lines past each heading overran into the next section, so
G6b was reported PASS by picking up G4's verdict. G6b is a FAIL, recorded in
G7's section. Bounding each section at the next heading fixed it. **A parser
that silently overruns a boundary produces confident wrong answers** -- the
same shape as every artefact defect this week.

**R93: a FAIL whose code was never committed is the expensive kind of lost
result.** A frozen PASS would at least still be in use; a frozen FAIL means a
possibly-good idea is rejected and cannot be re-tried. Six of the seven
frozen gates are FAILs.

**R94: re-running a gate is cheap; the two re-run so far both held their
verdict and both moved their numbers by hundreds of points.** Verdict
stability is not evidence that the underlying measurement is stable.

---

## O72 — G4, G8 and G9 cannot be re-run, and one of them was poisoning a cache

The next tranche after O71. None of the three could be completed, for reasons
worth separating.

### First: a correction to O69 and O70

`run_g4.py`'s MECHANISM 2 label reads `legacy: a90max 0.289, xp max 5.04`.
**Those are the LEGACY MODEL's values -- a comparison reference, which is what
"legacy:" means.** They were never a baseline this script was meant to
reproduce. G4's declared gate is that predicted assists/90 max falls to
**~0.44** (sustained xA ceiling 0.315 x the 1.39 conversion factor) and that
xP max drops materially from ~11.

O69 called this "does not reproduce its own docstring" and O70 ran a whole
two-arm experiment trying to recover 0.289. **The target was always ~0.44**,
and the measured 0.473-0.489 sits just above it; xp max 8.50-10.02 is down
from ~11 as required. O70 also OVERWROTE the legacy reference in the
docstring, destroying real information. It is restored, with the two kinds of
number now separated explicitly.

What survives of O70 is untouched: Mechanism 1 is feature-independent (AUC
identical to six decimals across recipes), its gap IS data-level, and the
pre-engine figures are unreproducible because no Python was committed before
2026-10-23. Only the Mechanism 2 framing was wrong.

### G9 was silently poisoning a shared cache

`understat_frame` ended:

```python
out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
out.to_pickle(UNDERSTAT_CACHE)          # writes the EMPTY frame
```

understat.com has served one holding page since 2026-11-05 (S70), so every
season fails, `frames` is empty, and a **(0, 0) DataFrame is written to a
cache five scripts consume**. The next run takes the `exists()` branch and
returns that empty frame forever. Observed today: 321 bytes, shape (0, 0).

**This defeats O69's `C.require`, which checks EXISTENCE, not validity.** An
absent artefact raises a useful error naming its producer; an empty one sails
straight through the guard to every consumer. The file was deleted, the
producer now refuses to write nothing and says why, and `require`'s docstring
states the limit. Verified by running it: clean `RuntimeError`, no cache
written.

### The three gates

| gate | status |
|---|---|
| **G4** | criterion 1 measurable and roughly met (a90max 0.473-0.489 vs ~0.44; xp max 8.50-10.02, down from ~11). **Criterion 2 BLOCKED** -- the component gate needs captain-added points, whose chain runs `run_captain_floor.py` -> `fpl2_ext_understat.pkl` -> `run_g9.py` -> understat.com. **Still unresolved, as it has been since 2026-10-20 -- no verdict is issued here.** |
| **G8** | **BLOCKED.** Crashes on the dead source; needs big-5 priors. |
| **G9** | **BLOCKED.** Same, and it was the one poisoning the cache. |

**No verdict is issued for G4.** Its gate language is "roughly" and
"materially"; resolving it post hoc on one of three criteria would be exactly
the gate-tuning this ledger forbids. The honest statement is that criterion 1
is met and criterion 2 cannot currently be measured.

### Why this matters more than a temporary outage

**S70 already proved a FROZEN Understat costs essentially nothing**
(+5.9 pts/season, t 1.67, against MDE 10.0). Had the pre-outage cache
survived, all three gates would run today on stale priors at no measurable
cost.

**It did not survive: it lived in /tmp, and /tmp cleared it (O68).** The
local `data/raw_extra/understat_*.pkl` files cannot substitute -- they are
**Premier League only** (`league_id` 1), and these gates need the OTHER big-5
leagues, which is the whole point of an arrival prior.

So O68's lost artefacts were not an inconvenience. **They removed the
project's only buffer against an outage it had already measured as harmless.**

**R95: `exists()` is not a validity check, and an empty artefact is worse
than a missing one.** Missing fails loudly at the first consumer; empty
propagates silently to all of them. Validity belongs to the producer --
refuse to write nothing.

**R96: a measured-harmless dependency is only harmless while its cache
lives.** S70 said the outage cost nothing. That was true, and it stopped
being true the moment /tmp was cleared, with no alert in between.

---

## O73 — `fpl2_xp.pkl` is a slot, and nothing recorded what was in it

Logged after O72 as a "three-producer collision". Reading the code changed
the diagnosis: **it is not a collision, it is a deliberate slot.**

`run_g4.py`, `run_g8.py` and `run_ceiling_gate.py` all write
`fpl2_xp.pkl` with the **same schema** but from **different models** -- the
xG/xA attacking-target model, the external-priors model, and the
sustained-rate ceiling model. `run_ceiling_gate.py` says so in its own
output: *"wrote ... -- run_gate_g1.py can now run against the ceiling
model"*. The slot exists so a signal can be swapped in and G1 re-run against
it. That design is sound and is left alone.

**The defect is that nothing recorded WHICH model was in the slot.** Three
consumers -- `run_gate_g1.py`, `run_gate_g2.py`, `run_simple_gate.py` --
read whichever ran last and print a verdict without naming the signal.
`run_simple_gate.py` calls it "the complex model" regardless of which of the
three wrote it.

**"G1 FAIL" is meaningless without the name of the signal that failed**, and
G1 is the gate that decides whether the rebuilt model replaces legacy.

### The fix

`C.stamp(path, produced_by)` writes a **sidecar** `.meta.json`, so the
pickle format is untouched and every existing reader keeps working.
`C.provenance` reads it back; `C.describe` renders the one line a consumer
prints. All three producers stamp; all three consumers report.

An unstamped slot is not silently tolerated -- it prints
`producer UNKNOWN -- nothing recorded which model wrote it`.

### The live slot, stamped retroactively

The cache on disk was stamped `run_g4.py` **with its attribution verified**:
md5-identical to a backup taken immediately after `run_g4.py` produced it,
and `run_g8.py` crashed before reaching its own write. The sidecar records
that the stamp was applied after the fact rather than pretending otherwise.

Re-running G1 with the stamp in place reproduces **O71's figures exactly**
(-113 / -233 / +137, mean -70), which confirms that re-run did judge
`run_g4.py`'s signal:

```
  SIGNAL UNDER TEST -- fpl2_xp.pkl: written by run_g4.py at 2026-12-11T13:17:10+00:00
```

### Note on O69

`C.require(XP_CACHE, "run_g4.py")` names one producer of three. As a
"what should I run to create this" hint that is still correct -- `run_g4.py`
is the default signal -- but it is not the whole truth, and the `describe`
line now carries it.

11 tests. Negative-controlled: 7 of 11 fail with the stamp calls stripped and
the sidecar held aside; all seven touched files verified byte-identical on
restore. **The other 4 were NOT meaningfully controlled** -- they exercise
`stamp`/`provenance` directly, and the control stripped the call sites rather
than the helper, so they would only have failed with `AttributeError`.
Recorded rather than counted as coverage.

**R97: a shared slot needs to say what is in it, or every verdict downstream
is anonymous.** The design here was right and the bookkeeping was missing;
the cost is that no recorded G1 result names the signal it judged.

**R98: "collision" was the wrong word, and reading the producers' own output
fixed it.** `run_ceiling_gate.py` had been printing its intent all along.

---

## G1b — the rebuilt model vs legacy, asked as a two-sided question

*Declared 2026-12-11. **This is NOT a blind pre-registration and must not be
read as one** -- see "What was blind" below.*

### Why a fresh declaration

G1 (2026-10-20) asks one question: *does the rebuilt model BEAT legacy by
+148?* It is a one-sided superiority test, so it structurally cannot
distinguish **"worse than legacy"** from **"indistinguishable from legacy"**.
Both return FAIL.

S16 already noticed this -- *"G1 requires BEATING legacy by +148, a
deliberately demanding bar, not a finding that we lose"* -- but the gate was
never reformulated, so every subsequent G1 FAIL has been read as a loss.

The decision G1 actually drives is whether to REPLACE legacy. For that,
equivalence is a materially different answer from inferiority.

### The threshold, measured first

`fpl2/run_noise_floor.py` on the current engine, 2026-12-11, 8 seeds:

| jitter | sd of cross-season mean | 3 sd = F |
|---|---:|---:|
| 0.001 | 15.29 | 46 |
| **0.01** | **43.74** | **131** |
| 0.05 | 51.47 | 154 |

**F = 131** at the 1% jitter G1 used. The old bar was 148; R1's measured sd
was 39-49 and today's 43.74 sits inside it, so the instrument is stable and
only the constant moved.

Per-season sd at 1% jitter, for any per-season claim (R27: never borrow a
threshold from another statistic):

| season | sd | 3 sd |
|---|---:|---:|
| 2023-24 | 54.12 | 162 |
| 2024-25 | 115.76 | 347 |
| 2025-26 | 45.30 | 136 |

### The gate

Decision metric unchanged from G1: season total from
`fpl2.simulate.simulate_season` under real constraints (GBP 100m, 2/5/5/3,
max 3 per club, one free transfer, no hits), decisions on the signal, points
on realised.

**Verdict on the MEAN margin over the three holdout seasons:**

| verdict | condition |
|---|---|
| **SUPERIOR** | mean margin > **+131** |
| **EQUIVALENT** | **abs(mean margin) <= 131** |
| **INFERIOR** | mean margin < **-131** |

Exhaustive and unambiguous; there is no unclassifiable zone. G1's "wins in
all three seasons" clause is deliberately NOT a hurdle here -- it is what
created the two-sided blind spot. Season agreement is recorded descriptively
as **UNIFORM** (all three same sign) or **MIXED**.

**Decision rule, fixed in advance so the verdict cannot be reinterpreted:**
SUPERIOR -> adopt the rebuilt model. EQUIVALENT -> **legacy stays on
incumbency**, and the ledger records that the rebuilt model is not worse.
INFERIOR -> legacy stays.

**Fixed in advance:** signal under test is `run_g4.py`'s output, identified
by its O73 stamp and named in the run's own output. Three holdout seasons;
2026-27 reported ungated. 2023-24's single-prior-season weakness is **NOT**
grounds for post-hoc exclusion (as G1 said). Spearman, calibration ratio and
per-position bias reported, not gated. **The gate is not edited after the
run.**

**Stated limitation:** with three folds this is a noise-floor comparison, not
a TOST equivalence test -- 2 df gives a uselessly wide interval.
**"EQUIVALENT" here means "not distinguishable from legacy by this project's
own instrument", which is a weaker claim than statistical equivalence.**

### What was blind, and what was not

**The margin was ALREADY KNOWN** from O71's re-run (mean -70) before this
gate was written. Presenting this as pre-registration would be theatre.

What *is* independent: **F was measured from information-free jitter, with no
knowledge of the margin entering it**, and the verdict is unchanged under the
old bar (148) and the new (131). The classification does not depend on the
re-measurement.

The forward value of this declaration is that the three-way rule, the
thresholds and the decision rule are now fixed for every future run of the
G1 family -- where they CAN be applied blind.

### RESULT — EQUIVALENT (MIXED), 2026-12-11

Signal under test, from the run's own output:
`fpl2_xp.pkl: written by run_g4.py at 2026-12-11T13:17:10+00:00`

| season | new | legacy | margin | that season's 3 sd | beyond it? |
|---|---:|---:|---:|---:|---|
| 2023-24 | 2009 | 2122 | -113 | 162 | no |
| 2024-25 | 2020 | 2253 | -233 | 347 | no |
| 2025-26 | 2045 | 1908 | **+137** | 136 | marginally |

**Mean margin -70, against F = 131. |-70| <= 131 -> EQUIVALENT, MIXED.**

**Not one season is a clear loss.** G1's original -584 in 2024-25 is gone
entirely; the worst remaining season sits comfortably inside its own floor,
and the only margin to clear its floor at all is a **win** (2025-26, +137 vs
136, marginal).

**Decision, per the rule above: LEGACY STAYS, on incumbency.** The rebuilt
model has NOT earned replacement. What has changed is the recorded reason:
**it is no longer behind, it is indistinguishable.**

**R99: a one-sided gate converts "we do not know" into "we lost", and the
project believed that for seven weeks.** G1 returned FAIL on 2026-10-20 at
mean -359, which WAS beyond the floor and a real loss. The same gate returned
FAIL today at -70, which is not. Only the reformulation separates them.

---

---

## O74 — a label that described a different artefact

`plan_gw.py` printed, over the GW16 plan:

```
forecast: GW16 projection (683 players, from GW14 information)
```

The forecast was built through **GW15**. The projection run says so in its
own lag check -- `GW16 row = mean(GW13..GW15)` -- and the live panel it was
fitted on holds GW1-15.

The label came from `out.gameweek.max()`, where `out` is
`fpl2_live_chip_out.pkl` -- **the chip pickle, which the projection branch
never reads**. `out` is loaded at the top of `main()` for one purpose: the
fallback used when no projection exists for the target week. In the branch
that actually ran, it contributed nothing but this label.

So the number was not stale by accident. It was never a description of the
thing it was attached to. It happened to be right on 2026-12-11, when the
chip pickle and the projection had been written four minutes apart; it went
wrong on 2026-12-15 because the projection was rebuilt and the chip pickle
was not.

### Why this is the O73 defect again

O73: a shared slot that did not say which model was in it. O74: a forecast
whose freshness was read off a sibling file. Both are the same failure --
**a fact about an artefact kept somewhere other than on that artefact** --
and both are only visible when the two drift apart. The window in which
this one was wrong and the plan was fine is exactly the window in which the
label mattered.

It is also the near-miss class of O71: had the projection been missing, the
fallback branch would have fired with a loud warning and the label would
have been correct. The quiet path was the broken one.

### The fix

`C.stamp(path, produced_by, **facts)` -- additive. Existing callers pass no
facts and write a byte-identical sidecar. Facts may not overwrite
`produced_by` or `written`.

`run_live_project.py` now stamps the projection with
`information_through`, `decides` and `horizon`. `plan_gw.information_label`
reads it back.

An **unstamped** projection reports `information cut UNRECORDED`, not a
guess. `target - 1` was considered and rejected: it is right exactly when
nothing has gone wrong, which is the one case where the label is not
needed. A guess that is correct whenever it does not matter is the same
defect wearing a better disguise.

### Verification

Symptom-level, on the real cache:

```
OLD  out.gameweek.max()        ->  from GW14 information
NEW  information_label(proj)   ->  from GW15 information
TRUTH live panel max gameweek  ->  GW15
TRUTH projection covers        ->  GW[16, 17, 18, 19]
```

The planner was re-run after the fix and is **byte-identical below the
label line**, so no decision moved. The projection was regenerated twice and
reproduced to 2dp on all four gameweeks' top-five, which is also a
determinism check the project did not previously have on the live path.

9 tests in `fpl2/tests/test_label_provenance.py`, including a regression
that plants a stale GW13-14 chip pickle in the cache and asserts the label
still reads 15. Suite 277 -> **286, all green**.

**Negative control, and its limit.** With the pre-fix `config.py` and
`plan_gw.py` restored, 8 of 9 fail; the 9th is the backward-compatibility
test, which must pass both ways and does. But most of those failures are
`AttributeError` / `TypeError` -- the API did not exist yet -- not
wrong-value assertions. **That is a weak control** and is recorded as such.
The symptom-level comparison above is the actual evidence that the old
expression was wrong; the suite is only a guard against its return. Both
touched files verified md5-identical after restoration.

**R100: a fact about an artefact belongs ON that artefact.** Freshness,
provenance, which model, which information cut -- if a consumer has to
infer it from a sibling file, it will be right until the two files are
written at different times, and the moment they diverge is the moment the
fact was worth having. O73 and O74 are the same defect found twice in four
days in two different places. `C.stamp(..., **facts)` is the place to put
it.

---

## O75 — three chips, four gameweeks, and two of them have no target

Position at the GW16 2026-27 deadline, recorded before the fact so it can be
checked afterwards.

| chip | window | status |
|---|---|---|
| wildcard #1 | GW2-19 | **played GW9** |
| freehit #1 | GW2-19 | unused |
| bboost #1 | GW1-19 | unused |
| 3xc #1 | GW1-19 | unused |

Last usable deadline **GW19, 2027-01-01 18:30 UTC**. The second set unlocks
at GW20. This is the one place the project's strongest finding applies:
S50 put chips at **+119.8 pts/season, t 3.04, p 0.019, CI [+27, +213],
7/8 seasons** -- confirmed on eight seasons, an order of magnitude above
every other lever measured.

### The window has no blanks and no doubles

Checked per gameweek against the published fixture list, counting teams
ABSENT rather than teams with zero fixtures (the S65 trap):

| GW | fixtures | blanks | doubles |
|---|---:|---:|---:|
| 16 | 10 | 0 | 0 |
| 17 | 10 | 0 | 0 |
| 18 | 10 | 0 | 0 |
| 19 | 10 | 0 | 0 |

That is decisive for two of the three:

- **Free hit.** S65 measured the payoff as a function of blanks: 24-30 pts
  at 4+, 13.3 at 3, and **-2.0 +/- 12.5 at zero**. There is nothing to
  recover. S65 also found the first-half free hit expires unused in about
  half of seasons; 2026-27 is one of them. **Letting it expire is the
  measured-normal outcome, not a failure.**
- **Triple captain.** With no double gameweek it is a third copy of one
  fixture -- Haaland at 5.47 xp.

### What the measured policy says

`run_live_chip.py`, post-M36, with the `warm_up` replay -- so this is the
policy S50 measured, not the live path that fired on any positive benefit.
Bars read out of the closure rather than taken on trust:

| chip | bar (best seen GW1-8) | benefit at GW16 | fires |
|---|---:|---:|---|
| **bboost** | 12.04 | **12.71** | **yes, +0.67** |
| 3xc | 6.94 | 5.47 | no |
| freehit | 9.46 | below | no |

**Policy says bboost at GW16.** The bench is unusually rich because
Trafford projects 4.43 -- 4th in the game this week -- and cannot start
behind Verbruggen at 4.53. A bench boost is the only way to field both.

### The forcing rule decides the rest

`forced = left <= len(chips whose window ends here)`, with `left` the
gameweeks remaining in the window:

| at | chips left | gameweeks left | forced? |
|---|---:|---:|---|
| GW16 | 3 | 4 | no |
| GW17 (if nothing played) | 3 | 3 | **yes** |
| GW17 (if bboost played) | 2 | 3 | no |
| GW18 (if bboost played) | 2 | 2 | **yes** |

So **all three chips will be spent in GW16-19 whatever happens** -- the
rule will not let them expire. The only live decision is ordering, and
playing bboost now buys one more week of discretion.

### Caveats on the record

**+0.67 xp is thin.** The bar is the best bench of GW1-8, not a decisive
benchmark, and S23 is explicit that the chip POLICY captures only 24% of the
hindsight ceiling with a margin inside the 148-point floor. The direction
(play the chips) is confirmed; the week-level precision is not.

**Understat is 7 gameweeks stale** (panel GW15, Understat GW8, 50.4%
coverage) and has been since the 2026-11-05 outage (M32). S70 priced a
frozen Understat at +5.9/season, t 1.67, below an MDE of 10.0 -- not
detectably costly, but it is a known hole underneath this forecast.

**R101: a chip window with no blanks and no doubles is a schedule, not a
decision.** Once the forcing rule outnumbers the gameweeks, every remaining
chip is spent regardless; the only question left is ordering, and the
measured policy answers that. Do not re-litigate whether to play them.

---

## S76 — the GW15 live forecast, scored against what happened

The first calibration check of the rebuilt model on a REAL gameweek, scored
after the fact. Measured 2026-12-15, after GW15 reached `finished=True,
data_checked=True`.

**The forecast is genuinely ex-ante.** `fpl2_live_proj.pkl` was written
2026-12-11 08:23; the GW15 deadline was 2026-12-12 13:30 UTC. 679 of 679
projected players joined to the FPL element list, all 679 with a GW15
fixture. Nothing was refitted to score it.

### Headline

| | |
|---|---:|
| sum xp | 761.2 |
| sum actual | 924.0 |
| **ratio xp/actual** | **0.824** |
| spearman | **0.6793** |
| pearson | 0.5224 |
| MAE | 1.150 |
| RMSE | 2.264 |

**Ranking is in band.** The holdout spearman for this engine is 0.674 /
0.661 / 0.709 (the G1-era three-season figures), and the best recorded is
0.7074. A live 0.6793 sits inside that range. This is the measurement that
matters most and it is unremarkable, which is the point.

**The level looks broken and is not.** 0.824 against a holdout season ratio
of 0.991 reads as an 18% under-prediction. It is not one.

### The gap is appearance probability, not scoring

| cohort | n | sum xp | actual | ratio |
|---|---:|---:|---:|---:|
| played 60+ min | 206 | 495.7 | 795 | 0.62 |
| played 1-59 | 97 | 132.1 | 129 | **1.02** |
| **did not play** | **376** | **133.4** | **0** | -- |

376 players carried 133.4 points of appearance probability and returned
nothing. That is not an error; it is what an expectation over 679 players is
supposed to do. Nobody knew which 376.

The minutes model called the aggregate almost exactly:

| | |
|---|---:|
| predicted starters (sum p_start) | 204 |
| actual players with 60+ minutes | **206** |
| sum expected minutes | 17,489 |
| sum actual minutes | 19,728 |
| spearman(expected_minutes, minutes) | 0.7802 |

And with the minutes dilution removed -- each 60+ player's xp rescaled to 90
minutes -- the scoring model lands at **ratio 1.016**.

**CAVEAT, and it is not a small one.** That 1.016 conditions on an OUTCOME
(who turned out to play). It is a sanity check, not a calibration
measurement, and it cannot be promoted to one. What it does establish is
that the 0.824 is an artefact of comparing an expectation to a realisation,
and not evidence of a defect in the points model.

### Calibration by xp decile

| decile | n | mean xp | mean actual | exp min | act min |
|---:|---:|---:|---:|---:|---:|
| 1-4 | 272 | 0.00-0.12 | 0.00-0.07 | 0.2-1.7 | 0.0-1.7 |
| 5 | 68 | 0.41 | 0.50 | 4.7 | 12.4 |
| 6 | 67 | 1.00 | 1.52 | 17.1 | 25.9 |
| 7 | 68 | 1.45 | 2.29 | 33.3 | 44.6 |
| 8 | 68 | 2.08 | 2.09 | 53.5 | 58.8 |
| 9 | 68 | 2.64 | 3.21 | 68.6 | 67.8 |
| 10 | 68 | 3.43 | 3.91 | 77.3 | 79.1 |

The under-prediction is concentrated in deciles 5-7 -- rotation-risk players
who were given 17-33 expected minutes and played 26-45. The top two deciles,
which are the ones a squad is actually built from, are within 0.5 points.

### Where the top end landed

Top 15 by xp returned **59 actual against 63.3 xp** -- the model's best
picks delivered roughly what was promised in aggregate, with enormous
individual spread (Gross 3.90 -> 10, Rushworth 3.92 -> -1).

The week's actual top scorers were largely invisible to it:

| player | xp | xp rank | actual | minutes |
|---|---:|---:|---:|---:|
| N.Jackson | 3.51 | 24 | **20** | 90 |
| Ødegaard | 3.07 | 46 | **15** | 90 |
| Alysson | 2.01 | 185 | 13 | 15 |
| Fernandez-Pardo | 0.76 | 333 | 13 | 75 |
| Ndoye | 1.10 | 294 | 13 | 69 |

A 15-minute substitute scoring 13 is not a forecastable event, and no part
of this project claims otherwise. **Haaland was the model's number one at
5.47 and the number one in the game; he returned 6.**

### The live squad

User's 15 scored **76 against a GW average of 55**. Squad xp 51.97 vs 84
actual; XI xp 41.55 vs 70. Within-squad spearman 0.319 -- weak, but n = 15
is far below anything this project would read.

Decision-level outcomes, re-optimised rather than eyeballed: the
Muharemovic -> Thiaw transfer was worth **+7** (counterfactual squad, its own
xp-optimal XI and captain: 69). Perfect hindsight from the same 15 was 101.

### What is NOT established here

**n = 1 gameweek.** There is no null for a single-week calibration ratio,
and borrowing one from the season-level 0.991 would be R27 exactly. The
spearman comparison against the holdout band is the only claim here with a
reference behind it; everything else is description.

**O79 settled this.** The null was never missing -- S72b/S73b had measured
it on eight seasons and this entry failed to look. Benchmarked: the combined
17.0/gw sits at the 92nd percentile of the eight-season band, and the excess
is ENTIRELY the armband (93rd) with XI selection ordinary (64th). The text
below stands as written; it was right that the numbers meant nothing on
their own and wrong that no null existed.

A season-long regret decomposition was also computed and is recorded for
future reference WITHOUT interpretation: over GW1-15, XI-selection regret
121 (8.1/gw), captaincy regret 134 (8.9/gw), bench points 182 (12.1/gw),
perfect-hindsight season total 1027 against 772 actual. **The captain was
the squad's top scorer 0 times in 15 and the XI was optimal 0 times in 15.**
Those last two look alarming and mean nothing without a null -- no process,
however good, hits them often. Measuring what regret a well-calibrated
process generates is a real experiment (a shuffle null over the regret
statistic) and has not been run.

### Reproducing this, and the window in which it is possible

`fpl2/run_gw_review.py [gameweek]`. It refits nothing: it scores the
projection that is ON DISK against the FPL live endpoint, and refuses to run
on a gameweek that is not `finished and data_checked` (on 2026-12-14 GW15
read average 50 and GW rank 804,836, and settled at 55 and 1,319,288 once
the Monday fixture finished -- scoring a provisional week compares your
final total against everyone else's partial one).

Every figure above was reproduced by that script from the GW15 projection.

**THE LIMIT, AND IT IS THE O70 FAILURE MODE AGAIN.**
`run_live_project.py` writes `fpl2_live_proj.pkl` -- a single slot, which it
OVERWRITES. The ex-ante GW15 forecast survived only because a backup had
been taken before the GW16 rebuild; by the time this entry was written the
cache held GW16-19 and the script's own guard refused the run:

```
the projection on disk covers GW[16, 17, 18, 19], not GW15 ... the ex-ante
forecast for GW15 is gone ... Nothing here can be reconstructed after the
fact (O70).
```

So this review could only ever run **between a gameweek finishing and the
next projection rebuild** -- and the planner is normally run first.
**CLOSED the same day by O76**, which archives each projection keyed by the
week it decided. S76 was then re-run end to end from the archive, with the
live slot holding GW16-19, and reproduced every figure above. The GW15
archive is a BACKFILL from the hand-taken backup and says so in its own
sidecar; GW16 onwards are written by the producer.

**R102: an expectation summed over a population is not comparable to the
points that population scored.** 679 players carried 761 xp and 303 of them
played; the 376 who did not took 133 points of probability mass with them
and the ratio read 0.824. The comparison is only meaningful conditional on
appearance, and conditioning on appearance uses the outcome. Report the
ranking statistic, which has a reference, and decompose the level before
calling it a defect.

---

## O76 — the ex-ante forecast now survives the next planner run

S76 could only be run in the gap between a gameweek finishing and the next
planner rebuild, because `run_live_project.py` wrote ONE slot --
`fpl2_live_proj.pkl` -- and overwrote it weekly. The normal order of
operations is to run the planner first, so that gap is usually missed. GW15
2026-27 survived only because a backup had been taken by hand.

**It cannot be reconstructed afterwards.** The features are strictly lagged,
so THEY could be rewound, but the fitted model, the published fixture list
and the availability flags have all moved on, and `_strength_as_of` rewinds
opponent strength and nothing else. This is O70's failure mode -- a result
whose producer is gone -- arriving one artefact later.

### Keyed by the week DECIDED, not the weeks covered

The only subtle decision here. A projection built to decide GW16 holds
GW16-19, but its GW17 rows are a three-week-ahead guess; the ex-ante GW17
forecast is the file built when GW17 was `is_next`. Reviewing GW17 against
GW16's archive would score a forecast **nobody ever acted on**, and would do
it silently, which is the worse half.

`C.proj_archive(decide_gw)` -> `data/cache/proj_archive/fpl2_live_proj_gw{N}.pkl`,
stamped with the O74 facts. Note the name: `C.ARCHIVE` was already taken by
`online_forecast_archive_v1.json.gz` and shadowing it would have been a
silent breakage.

**Overwriting an existing archive for the same week is correct**, not a
hazard. `gw` is taken from `is_next`, so the producer can only ever write
this file before that week's deadline; a Friday re-run after team news must
replace Tuesday's copy, because Friday's is the forecast the decision was
made on.

### Resolution in `run_gw_review.py`

1. the archive, ex-ante by construction;
2. the live slot, **only if it decided this week** (`decides == gw`, or for
   an unstamped pre-O74 slot, `min(gameweek) == gw`, which implies it);
3. otherwise refuse, naming both paths.

```
the live slot contains GW18 rows but was built to decide GW16. Those rows are
a 2-week-ahead forecast, not the one GW18 was decided on. Refusing to score it.
```

### Verification

Producer re-run: archive written and stamped. GW15 backfilled from the
hand-taken backup (md5 `83b26782128233127edce8d6f7f4e007`, covers GW15-18 as
expected) and **stamped as backfilled rather than silently** -- the review
prints the caveat where the numbers are read, not only in the sidecar:

```
  !! BACKFILLED: copied 2026-12-15 from a hand-taken backup of the live slot
     ... the stamp was applied after the fact
```

S76 now reproduces **entirely from the archive** while the live slot holds
GW16-19 -- the exact state that blocked it an hour earlier. Ratio 0.824,
spearman 0.6793, cohort split 495.7 / 132.1 / 133.4, within-squad spearman
0.319, all identical.

10 tests in `fpl2/tests/test_proj_archive.py`. Suite 286 -> **296, green.**

### The negative control is weak, for the second time in one day

Reverting to the pre-O76 files makes all 10 tests **error at the fixture** --
`C.PROJ_ARCHIVE` does not exist -- so nothing executes. That proves the API
is new, not that the old behaviour was wrong. O74 had the same shape (8 of 9
failing on `AttributeError` / `TypeError`).

The actual evidence is by hand, and unlike O74's this one is a genuine
wrong-value symptom:

```
OLD  proj[gameweek==18] -> 3 rows, sum xp 6.0  -> scored as if ex-ante
     but this slot was built to DECIDE GW16
```

The old `run_gw_review.py` would have taken those rows and scored them.

**R103: a test for a newly-added guard cannot be negative-controlled by
deleting the guard.** The entry point goes with it, so every test errors on
a missing attribute and the run reads like a strong control while having
demonstrated nothing. R81 says revert the FIX, not the artefact; this is the
case R81 does not cover, because reverting the fix removes the thing the
test calls. The honest control is to exercise the UNGUARDED expression by
hand and show it returns a wrong value -- and to record that this check is
one-off and the suite cannot re-run it. Two entries today (O74, O76) carry
controls that look stronger in a summary line than they are, and saying so
is cheaper than discovering it later.

---

## O77 — G8 had O72's defect, and its poison concealed its own cause

*The `external.fetch` diagnostic left open here was closed the same day by
O78.*

Spotted while checking the cache during O76: `fpl2_ext_all.pkl`, **321 bytes,
shape (0, 0)**, written 2026-12-11 15:40. The same byte count and the same
two lines as O72:

```python
out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
out.to_pickle(EXT_CACHE)
```

Same source, too. `external.fetch` reads **understat.com** via `soccerdata`,
so the M32 outage that blocks G9 also blocks G8. All twenty fetches (5
leagues x 4 seasons) returned `Expecting value: line 1 column 1 (char 0)` --
a JSON decode against a holding page.

**The outage is unchanged after 40 days.** Probed 2026-12-15:
`https://understat.com/league/EPL/2025` -> HTTP 200, **26,719 bytes**, zero
`JSON.parse` occurrences. Byte-identical in size to the page recorded on
2026-11-05. It is an outage, not a scraper bug (M32's distinction).

### Why this is worse than O72

O72's poisoned cache hurt five OTHER consumers. This one is memoised by the
script that wrote it:

```python
if EXT_CACHE.exists():
    return pd.read_pickle(EXT_CACHE)
```

The first run shows twenty error lines naming the leagues and then dies. The
**second run takes the cache branch, skips the fetch entirely**, and those
twenty lines never appear again. All that is left is

```
KeyError: "None of [Index(['player_code', 'season'], dtype='str')] are in the [columns]"
```

which points at pandas and says nothing about an external source, an outage,
or a cache. Reproduced on demand 2026-12-15 before the fix: the traceback
above was the entire output.

**A cache that memoises a failure deletes the evidence of the failure.** The
crash was the lucky part -- it is loud. What was lost is the diagnosis.

### The fix

1. **Refuse to write nothing** (O72's rule). The producer raises, naming
   understat.com, M32, and `pull_understat.py` as the way to check.
2. **Treat an unusable cache as absent** (R95: `exists()` is not a validity
   check). `_usable` tests the shape `main` actually needs -- non-empty AND
   carrying `player_code` and `season` -- rather than the file's presence.
   Discarding re-attempts the fetch, so the cause becomes visible again
   instead of staying buried.
3. The cache is **stamped** when written (O73/O74), with `seasons` and
   `rows`.

Deliberately NOT destructive: the producer discards in memory and leaves the
file, printing why. The 321-byte artefact was removed by hand after being
backed up.

Verified end to end with the poisoned file still in place:

```
  ! DISCARDING an unusable fpl2_ext_all.pkl (shape (0, 0)) and rebuilding.
    `exists()` is not a validity check -- R95, O77.
  ! ESP-La Liga 2223: Expecting value: line 1 column 1 (char 0)
  ... (20 lines)
RuntimeError: every external-prior fetch returned nothing ... has served a
holding page since 2026-11-05 (M32) -- check with `python
fpl2/pull_understat.py`. REFUSING to write an empty fpl2_ext_all.pkl ...
```

`fpl2_xp.pkl` was verified md5-unchanged throughout (G8 writes that shared
slot, but dies long before reaching it), so G1b's verdict is untouched.

### The negative control is STRONG this time, and that is the point

10 tests in `fpl2/tests/test_g8_external.py`. Against the unfixed producer,
**9 fail and 1 passes** -- and unlike O74 and O76 these are genuine
wrong-behaviour symptoms, not missing attributes:

```
E   Failed: DID NOT RAISE RuntimeError          (it wrote the empty frame instead)
E   Failed: DID NOT RAISE RuntimeError
E   AssertionError: the poisoned cache must NOT short-circuit
E   assert [] == ['2026-27']                    (the fetch never ran)
```

The one that passes is `a_usable_cache_is_returned_without_fetching`, which
must hold both ways.

**This is R103's distinction confirmed from the other side.** O74 and O76
added guards at NEW entry points, so reverting them removed the thing the
tests call and every test errored on a missing attribute. Here the fix
replaced an EXISTING function with the same name and signature, so the suite
could be run against the old behaviour and watch it do the wrong thing. When
a control can be strong, it looks like this; when it cannot, say so rather
than let the failure count imply it.

**R104: a cache that memoises a failure destroys the diagnosis.** The first
run names the cause; every run after it reads the cached failure and reports
only the downstream symptom. Three scripts in this project have now written
an empty artefact on a source outage (`run_g9.py` O72, `run_g8.py` O77, and
`run_g4.py` was only spared because it does not memoise). Guard the WRITE,
and treat an unusable cache as absent on the READ -- presence checks are not
enough, and a memoised failure is strictly worse than no cache at all.

---

## O78 — the outage probe existed, in the one place that could not share it

Left open by O77. `soccerdata` raises the same
`JSONDecodeError: Expecting value: line 1 column 1 (char 0)` whether
understat.com is down or its HTML has changed, and the remedies are
opposite: **wait**, versus **fix the scraper**. The message alone cannot
tell you which.

`pull_understat.py` already solved this in October -- `site_is_up()` fetches
one page and checks for the embedded `JSON.parse(...)` payload. But it lived
in a SCRIPT, so no module could import it, and `external.fetch` went on
printing the raw decode error once per league per season: **twenty identical
lines for one outage**, none of them naming understat.com.

### The move

`site_is_up` is now `fpl2.understat.site_is_up`, beside `staleness` -- the
other function that exists only because this source is a third-party scrape
with no contract. `pull_understat.py` keeps the name it has always called
and delegates; its output is unchanged, verified by running it.

`external.fetch` asks on the FIRST failure, memoised per process, and:

* if the site is **down**, announces once and skips the remaining leagues.
  They cannot succeed, and nineteen further attempts only lengthen the log;
* if the site is **up**, prints the per-league error as before and marks it
  a SCRAPER bug -- because then the message IS the evidence.

G8's output, same outage, before and after:

```
  ! ESP-La Liga 2223: Expecting value: line 1 column 1 (char 0)
  ... x20, cause unnamed
```
```
  ! understat.com is DOWN -- holding page (26719B): 'Understat.com We will come back soon'
    NOT a scraper bug: wait and retry (M32). The raw error soccerdata raises is: ...
    skipping 2223 (5 leagues)
    skipping 2324 (5 leagues)
    skipping 2425 (5 leagues)
    skipping 2526 (5 leagues)
```

Twenty scrape attempts became **one HTTP probe**.

**Known limit, deliberate:** the probe is memoised per process, so an outage
that ends mid-run is not noticed until the next run. That is the assumption
`pull_understat.py` already makes and it is harmless for a batch scrape.

Two names in `pull_understat.py` (`re`, `UA`) were left dead by the move and
were removed. Nothing else referenced them.

### Negative control -- honestly mixed, and the split is the useful part

10 tests in `fpl2/tests/test_outage_probe.py`. Against the pre-O78 modules:
**8 fail, 2 pass.**

Four of the failures are `AttributeError: module 'fpl2.understat' has no
attribute 'site_is_up'` -- R103's weak kind, unavoidable for a genuinely new
function.

**Four are real behavioural symptoms**, and they only run because the
fixture and the probe injection are written to tolerate a module that lacks
the new attribute. Without that care the whole file would have errored first
and read as "the API is new":

```
E   assert 0 == 1                                    (the old fetch never probed)
E   AssertionError: tried 5 leagues after the site read DOWN
E   assert out.count("NOT a scraper bug") == 1  ->  0
    where out = '  ! ESP-La Liga 2223: Expecting value: line 1 column 1 ...'
E   AssertionError: assert 'SCRAPER bug' in '  ! ESP-La Liga 2223: Expecting value ...'
```

The two that pass must pass both ways: a clean fetch never probes under
either version, and `pull_understat.site_is_up` still answers.

**R105: a health check for a shared source belongs in the package, not in
the script that first needed it.** `site_is_up` sat in `pull_understat.py`
for six weeks while `external.fetch` printed twenty unexplained decode
errors against the same outage, and O77's producer then cached the silence.
The check was written, correct, and unreachable. When a diagnostic answers
"is this dependency healthy", every consumer of that dependency is a caller
-- put it where they can reach it.

Suite 306 -> **316, all green.**

---

## O79 — the regret null already existed; what was missing was using it

S76 recorded, deliberately without interpretation, that over GW1-15 of
2026-27 the captain was never the squad's top scorer and the XI was never
optimal: 121 points of XI regret, 134 of captaincy regret, 255 in all. It
said a shuffle null "is a real experiment and has not been run."

**That was wrong, and the ledger said so.** S72b measured it on eight
seasons -- a random legal XI costs **-207.0 pts/season** against the shipped
xp ordering (t 11.75, 0/8), and S73b split that into XI 121.2 and armband
79.9. The question of whether the ordering carries signal is settled.

Worse, S72 had already caught **this exact reasoning error once**:

> "The complaint was 'hindsight beat us by 50 points over six weeks'. Across
> eight seasons the hindsight gap is 14.20 pts/gameweek ... GW9-14 came in
> at 50. The XI selection was BETTER than the eight-season average."

So the correct action was not an experiment. It was a BENCHMARK:
`fpl2/run_regret_bench.py`.

### 1. Combined -- free, from the cache

`fpl2_s72_xi_signal.pkl` already holds `hindsight` and `xp` per (squad,
gameweek) for eight seasons. Their difference IS the regret statistic.

| | pts/gameweek |
|---|---:|
| pooled, 3,636 squad-gameweeks | **13.96** |
| per-season range | 12.56 - 15.31 |

Reference band for a fifteen-gameweek stretch, every consecutive window:

| window set | n | mean | sd | 5 / 50 / 95 |
|---|---:|---:|---:|---|
| any start | 2,292 | 13.78 | 2.72 | 9.33 / 13.80 / 18.27 |
| GW1-15 only | 96 | 13.25 | 2.86 | 8.25 / 13.37 / 17.83 |

**Observed 17.00 -> 92nd percentile, z +1.31.** High end of normal. A
fifteen-gameweek stretch worse than this happens about one season in eight.

**So the answer to "0 for 15" is that this is what a working process looks
like.** The hindsight target is close to unhittable and the distance from
it is unremarkable.

### 2. Decomposed -- and the combined number was hiding the answer

The cached frames carry no hindsight arm for XI and armband separately, so
the eight-season walk-forward was re-scored. Both components are defined
EXACTLY as they were for the live squad in S76, and deliberately need no xp
on the observed side, because the GW1-14 forecasts are gone (O76 only began
archiving at GW15).

| | observed | null mean | null sd | percentile | z |
|---|---:|---:|---:|---:|---:|
| XI regret | 8.07 | 7.18 | 2.27 | **64.0** | +0.39 |
| captaincy regret | 8.93 | 6.59 | 1.65 | **93.1** | +1.42 |
| combined | 17.00 | 13.25 | 2.86 | 91.7 | +1.31 |

**XI selection is entirely ordinary. The whole excess is the armband.**

That is the opposite of where attention naturally goes: bench points are
visible every single week (182 of them this season) and the armband is one
pick. And note the precision runs the other way too -- the captaincy null is
TIGHTER (sd 1.65 against 2.27), so the same absolute excess reads as more
unusual. Same asymmetry S73b found between size and precision.

**What this does NOT license.** `argmax(xp)` is the measured-best captain
rule: F18 beat seven alternatives, S53 confirmed it, O54 showed form-blending
loses at every lambda. One draw at z +1.42 is not grounds to touch it.
Haaland was the model's number one in the whole game in GW15 and returned 6;
that is the rule working and the week not cooperating.

### The harness checks itself

This re-score reaches the same quantity as the cached S72b frame by a
different route -- there `optimise.xi_value` scored XI and armband together,
here they are scored apart and added:

```
  additivity vs the S72b cache: 13.9579 vs 13.9579  |diff| 0.0000
```

**Exact to machine precision**, and the script now RAISES if it ever is not,
because a decomposition that does not sum to the benchmarked quantity makes
every percentile below it meaningless. The guard was shown to fire: feeding
it a decomposition that double-counts the captain -- precisely the Metric 1
defect S73 found -- gives |diff| 6.6576 and it refuses.

The null's own split is XI 52.3% / captaincy 47.7%.

### Two caveats that bound all of it

**The null is built from `measure.neutral_squads`** -- twelve simulator
squads per season, not the user's. Squad composition drives the hindsight
gap; a squad of high-variance differentials leaves more on the table than a
template one whoever picks the XI. This says where the observation sits
among PLAUSIBLE squads, not among replicas of this one.

**A percentile is not a p-value.** n = 1 observation against a reference
band. 93rd percentile means "notable", not "resolved".

### One wrong turn worth recording

The first run died after 35 seconds on `ValueError: Input X contains NaN`.
The Poisson wrapper had been retyped from memory and dropped
`SimpleImputer(strategy="median")` from the preprocessing pipeline. It is
now copied verbatim from `run_xi_signal.py` with a comment saying why: the
null being benchmarked against is the one THAT script produced, and a
different preprocessing pipeline is a different model. The crash was lucky;
a wrapper that differed in some quieter way would have produced a plausible
and incomparable null.

**R106: a statistic that sums two decisions tells you something is off, not
which one.** Combined regret read 92nd percentile and the obvious suspect
was XI selection, because the bench is visible every week. Decomposed, XI
sits at the 64th and the armband at the 93rd. Benchmark the components, not
only the total -- and check the components sum to the total before trusting
either.

---

## O80 — the MDE ignored the degrees of freedom everything beside it uses

S73b hit this on a live result and left it open: the XI-vs-armband ordering
came in at t = 2.49, **SIGNIFICANT** against the G = 8 t-bar of 2.365 and
**NOT RESOLVABLE** against an MDE of `2.8 * se`. The entry called it "the
documented inconsistency in our own criteria", took the stricter reading,
and never asked where 2.8 came from.

**2.8 is z(0.975) + z(0.80) = 2.802** -- the 80%-power factor in the NORMAL
limit, i.e. G -> infinity. `verify.clustered` uses `stats.t.ppf(0.975, G-1)`
for the confidence interval and the t distribution for the p-value, and then
one constant that ignores G entirely.

### Two defects, and the second changes sign

**1. CONCEPTUAL.** An MDE describes the DESIGN -- the smallest effect it
would find 80% of the time -- and `measure.paired`'s own docstring says it
is for setting a gate IN ADVANCE: *"a gate set below the MDE cannot be
passed except by luck, and a gate set far above it wastes real effects."*
`resolvable = |mean| > 2.8*se` turns it into a post-hoc pass/fail on an
observed effect. An effect can be significant AND below its MDE without
contradiction: it means the draw was favourable, or the truth sits near the
detection limit. The two are not the same test and were being read as if
they were.

**2. NUMERIC, flipping sign at G = 5.**

| G | df | t-bar | shipped | correct | shipped is |
|---:|---:|---:|---:|---:|---|
| 3 | 2 | 4.303 | 2.8 | **5.363** | **48% low -- and BELOW the t-bar** |
| 4 | 3 | 3.182 | 2.8 | **4.161** | **33% low -- and BELOW the t-bar** |
| 5 | 4 | 2.776 | 2.8 | 3.717 | 25% low |
| 8 | 7 | 2.365 | 2.8 | 3.261 | 14% low |
| 10 | 9 | 2.262 | 2.8 | 3.146 | 11% low |

The invariant that breaks: **a power bar must exceed the significance bar at
every G**, because detecting an effect 80% of the time is strictly harder
than detecting it once. At G = 3 and G = 4 the shipped bar sits BELOW it, so
a result can read "resolvable" while failing its own t-test. R32's early
work ran at G = 3.

Above G = 5 the error is the safe direction but still large: **every MDE
this project has reported at eight seasons is 14% too small.**

### The audit, with nothing transcribed

`fpl2/run_mde_audit.py` re-derives every contrast in S72b and S73b from
their cached frames under both bars. **18 contrasts, 1 changes verdict:**

```
S73b  xp - price_cap_only:  |11.5| clears 2.8*se = 10.8 but not 12.6.
                            t = 2.98 against a t-bar of 2.365, so it stays
                            SIGNIFICANT.
```

Everything else is unmoved. Every headline conclusion of S72b and S73b
survives on both bars, and the ordering that started this stays unresolvable
-- now missing by **12.7 rather than 5.1**, so S73b's call was right and its
margin was understated.

**The damage is small because this project's results sit far from the bar in
both directions.** That is worth recording as negative knowledge: the
constant was wrong for six weeks and almost nothing turned on it.

### S50 is NOT affected, and shows why the conceptual point matters

The chips result -- the strongest finding here -- is mean +119.8, t 3.04,
G = 8, CI [+26.6, +213.0]. Reconstructing the SE two ways agrees to 0.01
(39.41 from t, 39.41 from the interval). Then:

    MDE 2.8*se   = 110.3   <- observed 119.8 is ABOVE it
    MDE 3.261*se = 128.5   <- observed 119.8 is BELOW it
    t 3.04 > t-bar 2.365   <- SIGNIFICANT

S50's verdict rests on the t-bar and quotes no MDE, so nothing changes. And
an effect below its own MDE is exactly what the wide CI [+27, +213] already
said: the design was marginal for an effect this size. **That is not a
refutation and must not be read as one.**

### The fix, and what it deliberately does not touch

`verify.mde_factor(G)` returns `t(0.975, G-1) + t(0.80, G-1)`.
`verify.clustered` now also returns `mde_t`, `resolvable_t`, `crit` and
`significant`. **`mde` and `resolvable` keep the shipped 2.8**, so every
recorded result still reproduces -- the correction sits alongside rather
than rewriting history.

*(O81 swept the `clustered()` family the same day and found a second family
under the name `cluster()`; the census below understates it. See O81.)*

**NOT DONE, and it is the bigger problem.** `2.8 * se` is hard-coded in 15+
places and `clustered()` is **COPY-PASTED into eight files** -- `verify.py`
plus `run_managers.py`, `run_us_stale.py`, `run_formation.py`,
`run_form_blend.py`, `run_stale_mask.py`, `run_xi_signal.py`,
`run_xi_decomp.py`. The house statistic has no single definition, so there
was no single place to correct. Only `verify.clustered` reports `mde_t`.
Sweeping the seven scripts would change numbers their ledger entries were
written against: that is a decision about the ledger, not a bug fix, and it
is the user's to make.

### Negative control -- weak, and for once irreducibly so

10 tests. Against the pre-O80 module, 9 fail and 1 passes -- but every
failure is `AttributeError: no attribute 'mde_factor'` or `KeyError:
'mde_t'`. **This is R103's weak kind and here it cannot be improved**, for a
reason worth distinguishing from O74 and O76: there is no old BEHAVIOUR to
provoke. The defect is that a correct quantity was absent, not that an
existing one misbehaved, so no harness can make the old code compute
`mde_t` wrongly.

The evidence is therefore mathematical and empirical rather than a failing
test: 2.8 is demonstrably the z-limit, the power-bar-exceeds-significance-bar
invariant demonstrably fails at G = 3 and 4, and the audit finds one real
verdict change in cached data. The one test that passes both ways is the
backward-compatibility guarantee, which is what it is for.

**R107: a power threshold and a significance threshold are different tests,
and only one of them judges a result.** Report the MDE to decide whether an
experiment is worth running and where to set its gate; decide the outcome on
the t-bar. An effect that is significant and below its MDE is a real finding
from a marginal design -- say both, and do not let the stricter-sounding
number silently become the verdict. And when a bar is a constant, check what
it is a limit of: 2.8 is correct only with infinitely many clusters, and
this project has never had more than ten.

---

## O81 — the sweep: one definition, and a census that came out worse than stated

O80 corrected the MDE in `verify.clustered` and left the seven run scripts
alone, because rewriting them changes numbers their ledger entries were
written against. The user took that decision: do the sweep.

### What was swept

All seven local copies of `clustered()` now delegate to `verify.clustered`.
Each **signature is preserved exactly** -- that mattered more than it looks:

* `run_managers.clustered(d, g)` has no `scale` parameter at all, and
  clusters on **club**, not season;
* `run_formation.clustered(d, g, scale=38.0)` defaults to 38 and its three
  call sites pass no scale. A sweep that imposed `verify`'s default of 1.0
  would have divided every figure in S75 by 38 **silently**. There is a test
  pinning that default for exactly this reason.

### The decision O80 deferred, now taken

**`mde` and `resolvable` are the corrected, G-aware quantities.** O80 kept
them on 2.8 so recorded numbers would reproduce; that was the conservative
choice and it loses, because it leaves the wrong value as the default every
new caller inherits. The legacy pair survives as `mde_z` / `resolvable_z`,
and the conversion is exact and depends only on G:

    mde = mde_z * mde_factor(G) / 2.8

| G | ratio |
|---:|---:|
| 3 | 1.9155 |
| 5 | 1.3276 |
| 8 | **1.1645** |
| 10 | 1.1234 |
| 20 | 1.0550 |

So **no ledger entry becomes unreadable**: multiply its recorded MDE by the
ratio for its G. Every entry at eight seasons scales by 1.1645.

### Verified identical where it must be

Each of the seven ORIGINAL implementations was exec'd from the backup and
run against `verify.clustered` on three real S72b contrasts and four
synthetic cluster counts (G = 3, 5, 10, 20):

```
mean, se, t:  max |difference| = 0.00e+00   across all 7 scripts, all 7 cases
mde:          ratio exactly mde_factor(G) / 2.8
```

The sweep changes the one quantity it was meant to change and nothing else.

### The census is worse than O80 said

O80 reported "15+ hard-coded sites, `clustered()` copy-pasted into 8 files".
Mapping it properly found a **second family under a different name**:

| family | files |
|---|---|
| `clustered()` | verify + run_managers, run_us_stale, run_formation, run_form_blend, run_stale_mask, run_xi_signal, run_xi_decomp |
| `cluster()` | run_ablation, run_bakeoff_score, run_chips10, run_freehit_policy, run_o50, run_template, run_us_features -- **five distinct variants** |
| inline `2.8 * se` | run_opt_bakeoff, run_opt_bakeoff2, run_opt_bakeoff2_combine, run_opt_horizon, run_captain_blend, run_freehit |

**Fifteen copies of one statistic across fourteen files.** *(O82 swept the
second family and corrected this count: five of those fourteen only IMPORT
`cluster` from `run_bakeoff_score`, so it is seven definitions in five
variants.)* Only the first family is swept here. The second is NOT a casual follow-on: `run_chips10.py` is
S50's producer -- the project's strongest finding -- and `run_freehit_policy.py`
is S66's. Sweeping those is a separate decision.

### One site deliberately NOT swept, and why it is the interesting one

`measure.paired` also multiplies by 2.8, and it is **correct**. Its SE is
UNclustered over thousands of paired observations, so df is in the
thousands and 2.8 is the right factor there -- it is the large-df limit, and
that is the regime it is used in.

**The constant is not wrong; the constant is a limit, and it is wrong only
where the cluster count is small.** A textual sweep of `2.8 * se` would have
"fixed" `measure.paired` into being wrong.

### Negative control -- strong, and the contrast with O80 is the point

16 new tests. Restoring the seven original scripts while keeping the tests
gives **14 failures with real wrong values**, not missing attributes:

```
E   AssertionError: run_managers: mde diverged
E   assert 0.667364032901418 == 0.7771582620956841     (ratio 1.1646 = the G=8 factor)
E   AssertionError: run_formation: mde diverged
E   assert 25.359833250253885 == 29.532013959635993
```

O80's control could not be improved because there was no old behaviour to
provoke. O81's can, because the old behaviour exists and is wrong: these
seven scripts computed an MDE 14% too small and the tests catch it with the
actual numbers. Same defect, two entries, two completely different control
strengths -- which is R103 doing its job.

### A process failure worth recording

Running the negative control, the seven swept scripts were overwritten with
their originals **without the swept versions being backed up first**. That is
precisely the failure the backup rule exists to prevent; nothing was lost
only because the sweep is a deterministic transformation that could be
re-applied from the same code. It cost a re-run, and it would have cost the
whole sweep had the transformation been hand-edited.

R81 says back up before swapping files for a negative control. It is now
clear that applies to **both directions** -- the thing being restored AND
the thing being displaced.

**R108: sweep by the CONDITION, not by the symbol.** `grep "2.8 * se"` finds
fifteen sites, of which fourteen are wrong and one -- `measure.paired` -- is
right, because the same constant is a correct large-df limit there and a
wrong small-G approximation everywhere else. A find-and-replace would have
broken the only call site that was already correct. Ask what makes each
occurrence wrong before touching any of them.

---

## O82 — the second family, and S50 was never at risk

O81 swept `clustered()` and reported a second family under the name
`cluster()` as outstanding, flagging it as "not a casual edit" because
`run_chips10.py` produces S50. Swept now, and the risk was smaller than the
flag suggested — for a reason worth stating.

### The census, corrected again

O81 counted "fifteen copies across fourteen files". Five of those files are
not copies: `run_opt_bakeoff`, `run_opt_bakeoff2`,
`run_opt_bakeoff2_combine`, `run_opt_horizon` and `run_captain_blend` all
`from run_bakeoff_score import cluster`. The true count is **seven
`cluster()` definitions in five variants**, plus eight inline `2.8 * se`
call sites.

| variant | files | returns |
|---|---|---|
| A | run_ablation, run_o50, run_template | `(mean, t, p, lo, hi)` — **no se** |
| B | run_us_features | `(mean, se, t, p, lo, hi, G)` |
| C | run_bakeoff_score | `(mean, se, t, p, lo, hi)` |
| D | run_chips10 | `(mean, t, p, lo, hi, G)` — **no se** |
| E | run_freehit_policy | dict, with `mde` |

Four of the five return **positionally-unpacked tuples of different
lengths**, so a shape change would silently bind `p` to `se` at a call site.
Each shape is preserved exactly and pinned by a test.

### S50 was never at risk, and the reason is in variant D

**`run_chips10.cluster` returns no `se` and computes no MDE.** Neither do
variants A. The MDE defect in this family lives only in `run_bakeoff_score`
(at its call site), `run_freehit_policy` (in its dict) and the eight inline
sites.

So the project's strongest finding -- chips at +119.8, t 3.04, CI
[+26.6, +213.0] -- is **numerically untouched by O80, O81 and O82 alike**,
because its producer never computed the quantity that was wrong. O80 said
S50's verdict rests on the t-bar; this confirms it at the level of the code
rather than the write-up. There is a test asserting `run_chips10` exposes no
MDE, so a future edit cannot quietly introduce one.

### What does move

`run_freehit_policy` is S66's producer. Its reported MDEs of 7.9-9.1 become
**1.1645x larger** at G = 8, i.e. 9.2-10.6. S66's verdict -- *nothing is
resolvable, every effect under 3.5* -- only strengthens. The same applies to
the bakeoff family's tables and to S65's blank-cost bands in `run_freehit`,
where G is 10 and the ratio is 1.1234. **No recorded verdict in this family
reverses.**

### Verified identical where it must be

Each of the seven ORIGINAL definitions was exec'd from backup and compared
against its delegation on two real S72b contrasts and three synthetic
cluster counts (G = 3, 8, 10):

```
mean, se, t, p, ci_lo, ci_hi:  max |difference| = 0.00e+00   all 7, all cases
mde (run_freehit_policy only): ratio exactly mde_factor(G) / 2.8
```

After the sweep, `grep "2.8 * se"` across `fpl2/` returns nothing outside
`verify.py` (where it is the retained legacy `mde_z`), `measure.paired`
(where it is CORRECT — large df, see R108) and the audit and test files that
discuss it.

### Negative control

21 new tests, 47 in the file. Restoring all thirteen originals: **9 fail, 38
pass.** One is a real wrong value -- `run_freehit_policy: mde 0.667 vs
0.777`, the G = 8 ratio again -- and eight are source-text assertions that
the constant is gone. The thirty-eight that pass include every tuple-shape
test, which is correct: **those must pass both ways**, since preserving the
shapes is the guarantee being made.

That split is honest rather than impressive. The shape tests cannot fail
against the old code because the old code is what defined the shapes; their
value is forward, against the next edit.

### Where the statistic now lives

One definition: `verify.clustered`. Fourteen call sites reach it, through
`clustered()` (O81), `cluster()` (O82) or directly. `measure.paired` keeps
its own 2.8 deliberately, per R108.


## O83 — the transfer policy breaks ties by iteration order; on this bench it costs nothing

### How it surfaced

The user asked why Muharemović was sold in GW15 and bought back in GW16, and
whether that was a flip-flop. Replaying the GW15 decision from the archived
forecast (O76's archive, which made the replay possible at all) against the
GW14 squad answered the question and then raised a better one.

**The flip-flop reading was wrong.** It is not a round trip: across the two
weeks the squad's net change is N.Williams out, Thiaw in, with Muharemović
held throughout. Nor was the GW15 sale myopic — the horizon agreed with it:

| swap, decided at GW15 | that week | GW15-18 |
|---|---|---|
| Muharemović → Thiaw (taken) | +1.18 | **+2.11** |
| N.Williams → Thiaw | +1.18 | +1.73 |

And it was right ex post: both scored 8 in GW15, but without the transfer
Muharemović (projected 1.64) would have been benched and N.Williams started
and scored 1. That is the +7 S76 recorded. The buy-back is a genuine update:
Muharemović's GW16 estimate moved 3.07 → 4.08 on GW15's data.

### What the replay found instead

The top of the GW15 table is a **three-way tie, exact to machine precision**:

```
rank_wk  rank_hz   out          in     spend   gain      hz_gain
   1       11      Muharemović  Thiaw  £-0.4m  +1.1836   +2.11
   2       33      Truffert     Thiaw  £-0.5m  +1.1836   +1.39
   3       19      N.Williams   Thiaw  £+0.1m  +1.1836   +1.73
```

The gains are identical because `plan_gw.py` scores a swap as a re-optimised
**XI+captain** total: Thiaw enters the XI and the displaced defender drops to
the bench either way, so *which* defender is sold does not move the number.
`plan_gw.py` then takes `T.iloc[0]` after `sort_values("gain")`. Pandas' sort
is stable, so **the winner is decided by squad iteration order**. The horizon
column across that tie spans +1.39 to +2.11 — a 0.72 xp range the tie-break
is blind to.

It landed on the best of the three. That was luck, not policy.

GW16 ties at the top too: `N.Williams → Muharemović` and
`Thiaw → Muharemović`, both +1.12. Two live weeks observed, tied in both.

### The bench, and the ceiling argument

`run_tiebreak.py`, 8 holdout seasons. Rather than design a tie-break and test
it, this measures an **oracle**: among tied swaps take whichever ends up
scoring most, with full hindsight. No real rule can beat the oracle, so if the
oracle fails, every real rule fails at once and none needs building.

| season | shipped | oracle | gain | ties | transfers |
|---|---|---|---|---|---|
| 2018-19 | 2002 | 2002 | +0 | 0 | 37 |
| 2019-20 | 1801 | 1801 | +0 | 0 | 36 |
| 2020-21 | 1957 | 1990 | **+33** | 1 | 36 |
| 2021-22 | 1951 | 1951 | +0 | 2 | 37 |
| 2022-23 | 2065 | 2065 | +0 | 0 | 35 |
| 2023-24 | 2137 | 2137 | +0 | 1 | 37 |
| 2024-25 | 2194 | 2242 | **+48** | 1 | 37 |
| 2025-26 | 2055 | 2055 | +0 | 1 | 37 |

Ties: **6 of 292 committed transfers (2.1%)**, three of exactly two options
and three of three or more. Every one is the same shape — one incoming
player, two or three equally-rated players to sell.

```
oracle ceiling  +10.1 pts/season   (sd 19.2, 2/8 seasons improved)
clustered se     6.8 | t 1.49 | p 0.179
MDE (t-bar, 7 df) 22.1             [old 2.8 bar: 19.0]
R1 noise floor   150.0
```

**REFUTED.** The ceiling is ~15x below the floor. It is also non-negative by
construction — a max over branches — so the true figure for any real rule is
lower still. That asymmetry is what makes an oracle safe to refute with and
useless to confirm with.

### What this does NOT establish

The bench is `simulate.simulate_season`, whose greedy scores a swap as
`top[signal] - out[signal]`: a **per-player difference**. Ties there need two
owned players with bit-identical signal, which happens only through blanked
players pinned at exactly 0.0 — hence 2.1%.

`plan_gw.py` scores a swap as a **re-optimised XI+captain total**, where ties
are *structural* rather than coincidental: every swap of a bench player gains
the same by construction. Both live weeks on record tied at the top.

These are different statistics and they tie at different rates, so a null on
one is not a null on the other. **This result does not clear `plan_gw.py`.**
Testing that needs the XI+captain objective ported into the simulator as a
policy arm — a real experiment, not a sort key.

### Controls

`run_season(panel, {})` must reproduce `simulate_season`'s season total AND
its transfer log, every season. It does, in all eight. That control earned its
keep immediately: the first draft debited the bank with the season-first cost
instead of the gameweek cost, handing the policy money it never had and
inflating 2018-19 by **+109** before any figure was reported.

23 new tests, suite 363 → 386. Five negative controls, each reverting the FIX
rather than an artefact (R81):

| reverted | fails | symptom |
|---|---|---|
| incoming debited at season-first cost | 2 | replay diverges from `simulate_season` under price drift |
| tie tolerance 1e-12 → 1e-6 | 1 | gains 1e-9 apart counted as tied |
| shipped pick read from sorted order | 1 | tie winner no longer iteration order |
| `min_gain` made inclusive | 1 | a swap worth exactly 0.30 is taken |
| `_usable` weakened to a type check | 1 | a wrong-season cache accepted |

Worth stating: under the cost reversion the four *drift-free* control seeds
still **pass**, because constant prices make the bug invisible. Only the
`price_drift=True` variant catches it. A control that cannot see the failure
is not a control, and the seed count was hiding that.

Two tie tests were vacuous on first write — no synthetic season tied in 40
seeds, since random xp never ties exactly. Replaced with `tie_panel()`, which
reproduces the real mechanism (two owned defenders of identical price, both
blanked) and asserts the tie occurred, so the fixture fails loudly rather than
skipping.

**R109: a null measured on one gain function says nothing about a different
gain function, however similar the policy wrapped around it.** The simulator
and the live planner both "take the best single transfer"; they disagree on
what *best* means, and the disagreement is exactly where the ties live. R27
forbids borrowing a threshold between statistics; this is the same error one
level up — borrowing a whole verdict.


## O84 — the planner's own gain function, finally on the bench

O83 refuted tie-breaking and said plainly that the result did not reach
`plan_gw.py`, because the two score a swap differently (R109). This closes
that gap, and the gap turned out to hide something larger than a tie-break:
**the policy the user follows every Friday had never been measured against
the one every other claim in this project rests on.**

| arm | scores a swap as |
|---|---|
| `greedy` | `top[signal] - out[signal]` — a per-player difference (`simulate_season`) |
| `xi` | `XI+captain(squad - out + in) - XI+captain(squad)` — re-optimised (`plan_gw.py`) |

Both arms run through the SAME loop (`run_tiebreak.run_season`, O83): same
opening squad, bank arithmetic, club cap, 0.30 threshold, scoring, seasons.
Only `swaps_fn` differs, so a difference between arms is a difference between
gain functions and nothing else. The greedy arm still reproduces
`simulate_season`'s total and transfer log exactly in all eight seasons —
that is asserted at the top of every run, not checked once.

### Q1. Is the planner's gain function better? No, and it is not resolvable

| season | greedy | xi | delta |
|---|---|---|---|
| 2018-19 | 2002 | 1957 | −45 |
| 2019-20 | 1801 | 1795 | −6 |
| 2020-21 | 1957 | 1892 | −65 |
| 2021-22 | 1951 | 1907 | −44 |
| 2022-23 | 2065 | 2043 | −22 |
| 2023-24 | 2137 | 2211 | **+74** |
| 2024-25 | 2194 | 2124 | −70 |
| 2025-26 | 2055 | 2002 | −53 |

```
mean -28.9 pts/season  (sd 46.6, 1/8 seasons up)
clustered se 16.5 | t -1.75 | p 0.123 | 95% CI [-67.9, +10.1]
MDE (t-bar, 7 df) 53.8
```

Negative in seven of eight seasons, but |−28.9| sits well inside an MDE of
53.8. **The honest verdict is "no evidence it helps", not "it loses".** What
can be said is that the re-optimised objective — the more sophisticated one,
the one in live use — has never been shown to be worth anything, and the
point estimate does not lean its way.

### Q2. R109 was right about the ties, and they are still worthless

```
greedy:   6 ties in 292 transfers  ( 2.1%)
xi    : 121 ties in 293 transfers (41.3%)
```

Twenty times the tie rate, exactly as R109 predicted: under XI+captain a swap
that only changes the bench moves the total by **exactly zero**, so ties are
structural rather than coincidental. O83's null genuinely did not cover this.

The hindsight rollout oracle looked, at first, like a real finding:

```
mean +77.9 pts/season  (sd 41.9, 8/8 seasons up)
clustered se 14.8 | t 5.26 | p 0.001 | CI [+42.8, +112.9]
MDE 48.3  -- clears it
```

**That number is an artefact and was nearly reported as a result.** An oracle
is a MAX over branches. With ~15 ties of 2-3 options per season it selects
the best of thousands of paths, and a max is positive under *any* null,
including branches carrying nothing. `t = 5.26, p = 0.001` measures the
selection, not the signal, and would read the same way on pure noise.

So the null was run (R26): resolve every tie by **coin flip**, 20 times a
season.

| | pts/season |
|---|---|
| sd of a season under random tie-breaks | **52.3** |
| best of 20 random draws − their mean | **+94.3** |
| the hindsight oracle's gain | +77.9 |

**The oracle, which can see the future, gains LESS than simply taking the
luckiest of twenty random tie-breaks.** The ceiling carries no information.
REFUTED — and refuted more firmly than O83's version, because here the null
is measured rather than borrowed.

A season moves ±52 points on tie-breaking alone. That is a third of the R1
noise floor, produced by a choice the policy does not even know it is making.

### Scope and limits

* The rollout resolved **119 of 121** ties (per-season cap 60), so the
  ceiling is a LOWER bound. It does not matter: a lower bound that already
  sits under its own null cannot be rescued by raising it slightly.
* The rollout never revisits an earlier tie in light of a later one, so it
  under-states the true oracle. Same argument applies.
* Q1's MDE of 53.8 means a real effect of ±50 would go undetected. Eight
  seasons is what exists; this is not fixable by analysis.
* `plan_gw.py` is **unchanged**. Nothing here licenses switching the live
  planner to the greedy gain function: −28.9 is not resolvable, and the live
  planner also surfaces a horizon column and availability scaling that the
  simulator has no equivalent of.

### Controls

23 + 17 tests across O83 and O84; suite 386 → **403**, green in 7m59s.

The shortcut that makes the bench affordable — re-optimising against ONE
candidate per outgoing player, on the argument that a higher-signal player
weakly dominates a lower one under XI+captain — is **verified against
exhaustive enumeration** rather than asserted: identical gains to 0.00e+00,
190x faster. A companion test proves the exhaustive search had more than one
candidate to consider, so the agreement is not trivial.

Five negative controls, each reverting the FIX (R81):

| reverted | fails | symptom |
|---|---|---|
| candidates walked ascending | 3 | shortcut no longer matches exhaustive search |
| club cap ignored | **0 → 1** | see below |
| armband not counted twice | 1 | XI+captain is just the XI sum |
| rollout cap ignored | 1 | resolves past its budget |
| tuple shape cut to four fields | 7 | costs bind to the wrong slots |

**The club-cap control initially failed to fail.** Removing the cap check
left all 14 tests green: with 20 random teams across 15 players the cap never
binds, so the assertion was satisfied by the broken code too. Three tests on
a fixture that sits ON the cap — three defenders at one club, the best
available defender at that same club — now catch it, including the
complement that selling a player from that club *does* free the slot.

That is the second vacuous test this pair of entries has produced (O83's tie
tests were the first). Both were found the same way, and neither would have
been found by reading.

**R110: a statistic that takes a maximum over choices is positive under its
own null, so it cannot be tested against zero.** Oracles, best-of-k, and
hindsight ceilings all need a null that performs the SAME selection on
information-free choices. O83 compared its oracle to the R1 noise floor and
got the right answer by luck — the effect was small. O84's was large enough
to pass a t-test at p 0.001 and still be nothing. R27 forbids borrowing a
threshold between statistics; R110 is the case where the statistic needs a
threshold that does not exist yet and must be measured.


---

## Note, 2026-12-18 — git history rewritten; four hashes above are stale

Not an experiment. Commit `717943b` (2026-08-26) had committed 107 scraper
caches -- 81 FBref HTML pages and 26 Understat pickles -- which `479dab6`
stopped tracking but which stayed downloadable from the public history.
FBref's pages are Sports Reference's to publish, not this repo's. They were
removed from every commit with `git filter-repo --invert-paths` and the
branch force-pushed. Nothing else changed: all 57 commits were compared pair
by pair, file listings and blob hashes identical once those two folders are
excluded (with a negative control on `717943b` itself), and the final tree
hash is unchanged.

Every commit hash changed. The four cited in O70:

| cited above | now |
|---|---|
| `6c1bbcb` | `b074484` |
| `bfddd27` | `8749175` |
| `38da352` | `2533980` |
| `717943b` | `0849130` |

O70's "at `717943b` the repo held 126 files" now reads 19 at `0849130`: the
107 removed were all scraper caches, so its point -- no Python was committed
before 2026-10-23 -- is unaffected. A bundle of the pre-rewrite history is
kept outside version control.

## O85 — the planner is chip-blind, cash-blind, and exactly one week long

Found in live use at the GW16 deadline, by the user, after I had passed the
wrong ranking through twice. Three separate blind spots, one root.

### 1. Chip-blind

`run_live_chip.py` said `policy says: bboost`. `plan_gw.py` then ranked every
transfer on `optimise.best_xi` -- eleven players plus captain. **Under Bench
Boost all fifteen score**, so the objective the planner optimised was not the
objective the week would be scored on.

The size of it, GW16 with the squad as owned:

```
no transfer, XI + captain : 48.09
no transfer, all 15 + captain : 60.81      (the bench is worth 12.71)
```

The ranking moves, not just the magnitudes. GW16-19 totals:

| out → in | XI-only | with BB | bank after |
|---|---:|---:|---|
| Tavernier → Gibbs-White | +2.84 | **+3.60** | £0.1m |
| N.Williams → Muharemović | **+2.96** | +3.04 | £0.6m |
| Tavernier → Neto | +2.16 | +2.92 | £1.6m |
| Tavernier → Groß | +1.85 | +2.62 | £1.8m |
| Thiaw → Muharemović | +2.17 | +2.40 | £0.7m |
| Rogers → Neto | +0.09 | +0.09 | £2.7m |

Bench upgrades are systematically under-valued without the chip, because the
XI metric pays for an incoming player only insofar as he displaces a starter.
`Tavernier → Groß` is +0.76 in GW16 on the XI metric and **+1.52** under BB;
`Thiaw → Muharemović` goes +1.12 → +1.36. The arm's-length effect is that the
best move under BB (`Tavernier → Gibbs-White`) sits EIGHTH in the planner's
printed table.

**This is a declared limitation, not an undocumented bug.** `plan_gw.py` line
3 reads *"This gameweek's decision with no chip"*. The defect is that the
assumption is invisible where the decision is made: the output prints a
confident ranked table and never says which objective produced it, in a
workflow whose other half routinely violates the assumption.

**And there is no artefact to reconcile them.** `run_live_chip.py` computes
`decision` at L251 and `print`s it at L257. It is never written, never
stamped. `fpl2_live_chip_out.pkl` carries the forecast frame, not the chip
call. So the only thing transporting the chip decision between the two
scripts is a human reading two terminal outputs -- which is precisely the
class of defect O73 and O74 fixed for the projection slot, left standing here.

### 2. Cash-blind

The planner's recommended move, `N.Williams → Muharemović`, spends £0.6m of a
£1.2m bank. The user's intended GW17 move, `Barry → Calvert-Lewin`, needs
£0.7m. **Short by £0.1m** -- and DCL had already risen £0.1m on +139k net
transfers in, so £0.8m was the likelier figure.

`plan_gw.py` ranks on xp gain and prints `spend`, but nothing in it knows that
spending the bank forecloses a move it has not been asked about. Section D
extends the HORIZON to four gameweeks while holding the squad fixed; it never
models a second transfer, so the budget constraint linking this week to next
is absent from both sections.

### 3. Club-cap-blind beyond one move

Trafford is Leeds. `Muharemović` + `Calvert-Lewin` would be **three Leeds**,
at `C.MAX_PER_CLUB`. The planner enforces the cap for the transfer in hand and
reports `squad clubs: none beyond 2` -- true of the current squad, and
uninformative about the squad the user is two moves from owning.

### The root, and what it is NOT

All three are the same thing: **the planner optimises one week, statelessly.**
No chip state, no bank carried forward, no second transfer. Each blind spot is
defensible alone and they compound in live use, because the user does not make
one-week stateless decisions.

It is worth being clear about what this is not. It is not a modelling error:
the projections are fine, the optimiser is correct, and the XI metric is the
right metric for a week with no chip. O84 measured the gain function itself
and found no evidence it beats the simpler one (−28.9 ± 16.5, MDE 53.8). This
is an INTERFACE defect -- a tool whose scope is narrower than the decision it
is used to make, and which does not say so where it is read.

### Not fixed

Recorded only. Three fixes are implied and none is applied.
*(All three applied since: 1 in O91, 2 in O89, 3 in O90. O85 is CLOSED.)*

1. `run_live_chip.py` should `C.stamp` its decision so `plan_gw.py` can read
   it (the O74 pattern, which exists and works). *(Done in O91, via
   `C.chip_archive(decide_gw)` rather than a single slot, so a stale decision
   can be detected.)*
2. `plan_gw.py` should print the objective it used, and switch to the all-15
   objective when the stamped decision is `bboost`.
3. The transfer table should carry `bank after` and, given a named target for
   next week, whether that target survives.

Doing them is a change to the live planner three hours before a deadline,
which is the wrong time. **R111** below is why the recording alone has value.

**R111: a tool that declares its assumption in a docstring has not disclosed
it.** `plan_gw.py` said "with no chip" on line 3 and printed, every week, a
table that looked like the answer. The assumption has to appear in the
OUTPUT, next to the number it conditions, or it will be read as unconditional
-- by a user, and by me: I ranked transfers on the XI metric twice in one
session while the chip script's `bboost` was on screen, and the user caught it
both times. R95 says validity belongs to the producer; R111 is its sibling for
scope -- **a caveat belongs where the result is read, not where the code is
written.**


## O86 — G3 unfrozen: the diagnosis was right, the remedy is not established, and the gate is weaker than it looks

O71 listed seven gates with no implementing code, six of them FAILs -- R93's
asymmetric loss, an idea rejected on evidence nobody can re-check. G3 is the
first one reimplemented.

**This is a fresh test, not a reproduction (R94).** Three things differ from
2026-10-20 and all are material: no Python was committed before 2026-10-23
(O70), so that engine is gone; the engine now trains on xG/90 and xA/90 (G4),
not goals/90 and assists/90, so "the per-90 training targets" denotes
something else; and predictions are now clipped at a per-position sustained
ceiling (`rates.rate_caps`, G6) -- **exactly the defect recorded as G3's
second cause of death, fixed independently since.** A FAIL here does not
confirm the recorded FAIL and a PASS would not overturn it.

`rates.WINSOR_TARGETS` implements the declared change and nothing else, OFF by
default, at the declared q0.99 and 60-minute threshold. `run_g3.py` judges the
gate in the declared ORDER and refuses to run G1 if criterion 1 fails.

### Verdict: FAIL

| | 2023-24 | 2024-25 | 2025-26 | mean |
|---|---:|---:|---:|---:|
| legacy | 2122 | 2253 | 1908 | |
| baseline margin | −10 | −113 | −79 | **−67** |
| winsorised margin | +82 | +79 | −61 | **+33** |

Criterion 1 (captain-added, 3/3): **PASS** (+8, +13, +3).
Criterion 2 (G1: 3/3 and mean > +148): **FAIL** — 2/3, +33.

The gate is not adjusted. But the margin moved **−67 → +33**, a ~100-point
swing that flips two seasons, and O71 measured the current model at −70. That
is the closest the rebuilt signal has come to legacy on the master gate.

### The mechanism G3 argued for does nothing

| | baseline | winsorised |
|---|---|---|
| predicted xG/90 max | 0.881 / 0.922 / 0.901 | **identical** |
| predicted xA/90 max | 0.407 / 0.412 / 0.415 | **identical** |
| xP max | 8.52 / 8.00 / 7.62 | 8.68 / 8.15 / 7.62 (**up** in two) |

G6's sustained ceiling already clips predictions far below where G3's target
cap sits (declared cap xG/90 1.244 against a FWD ceiling of 0.881), so the
tail cannot come down further. **Something moved 100 points and it is
demonstrably not the tail reduction G3 argued for.**

### The control, and what it settles

`rates.WINSOR_MODE = "random"` removes the SAME TOTAL MASS from a random
subset by proportional shrink. Five seeds.

**Criterion 1 is dead.** Tail mean delta **+8.0**; null mean **+7.0**, sd 18.0,
range −19..+46. One null seed moved a season by +46, six times G3's best, from
a perturbation that does not target the tail. The "3/3" carries no weight
either: all-three-positive has probability 0.5³ = **0.125** under a symmetric
null, and 0 of 5 nulls achieving it is exactly what 0.125 predicts (expected
0.62). **The gate demands a sign pattern with no magnitude bar, and that
pattern is a coin flip.**

**Criterion 2 survived, weakly.** Tail swing **+100.7** against null swings of
+38, +17, −61, −10, −67 (mean −16.6, sd 46.5). z 2.52; t 2.30 on 4 df,
**p 0.083**; by permutation, largest of six exchangeable arms, **p = 1/6 =
0.167**. Suggestive, not established.

### Why no cleaner null exists

A second null was designed to match COUNT and shape instead of mass -- collapse
a contiguous band of the same size at a random quantile. **It is degenerate**
and was abandoned before running: it removes 11.49 units against the tail's
954.12, and for `bonus_per90` it is a literal no-op, because a band low in the
distribution has almost no internal spread.

That is not a design failure, it is arithmetic:

| target | tail rows | share of ALL target mass | non-tail rows able to absorb the same |
|---|---:|---:|---:|
| xg_per90 | 495 | **23.8%** | **0** |
| xa_per90 | 478 | **26.7%** | **0** |
| bonus_per90 | 236 | **17.1%** | **0** |
| yellow_per90 | 640 | **51.5%** | **0** |
| saves_per90 | 101 | 4.2% | 1,043 |

Under 1% of rows carry 17-52% of total target mass, and for four of five
targets **zero** non-tail rows are large enough to absorb an equivalent
reduction (xG needs 1.928/row; the non-tail p99 is 1.087). You cannot match
count and mass off the tail. **Tail-ness is not separable from perturbation
size in this data.**

**And the mass-matched null is not tail-free either.** Drawing uniformly, it
shrinks tail rows at the same rate as everything else -- 530 of 1,494 xG tail
rows (35.5%) -- while moving 36% of all eligible rows by 60%. It leaves 1,057
of 1,494 above the cap, where the real arm leaves none, so the arms remain
distinguishable; but part of the +117 gap may be the null DAMAGING the model
rather than the tail helping. Neither null is a fair counterfactual.

**The swing is therefore unexplained, not attributed.**

### Two findings larger than G3

**1. G3's diagnosis was right, and is now measured.** The declaration said *"a
player with 20 minutes and one assist trains the model on a target of 4.5
assists/90 -- small-sample artifacts, not rates"*. The mass table above is
that claim quantified. The diagnosis stands even though the remedy and its
stated mechanism do not.

**2. G1 is a far noisier instrument than the ledger treats it as.** Under
information-free target perturbation, single-season margins span **−318 to
+240**, sd **168** -- larger than the R1 floor of 148 that the gate's +148 bar
was built on. This bears on O71's G1 re-run and on every recorded G1 verdict,
not only this one.

### Controls

15 tests, suite 403 → **418**. Default-off verified byte-identical to the
pre-change module: **max difference 0.0 across 53,699 rows × 44 columns**.

Eight negative controls, each reverting the FIX (R81): default ON (1 fail),
minutes threshold dropped (3), quantile tuned to 0.95 (2), null reverted to
the flooring design (1), null RNG unseeded (1), `_winsor` override ignored
(7), `captain_added` stops filtering blanks (1), `target_caps` made
per-position (12).

**The minutes-threshold control initially failed to fail** -- all 15 passed --
because the edit targeted a two-line form that is one line in the file, so it
changed nothing. A no-op control is indistinguishable from a control that
passes. The harness now diffs the file against its backup and refuses to
report a result if nothing changed. **This is the third vacuous control in
three entries** (O83's tie tests, O84's club cap, this).

**R112: a negative control must prove it changed the code before it is allowed
to report.** All three of this week's vacuous controls were silent -- the
tests passed and the output looked like evidence of robustness. R81 says
revert the fix, not the artefact; R112 adds that reverting must be VERIFIED,
because a failed edit and a well-guarded fix produce identical output.

### Status

G3 stays a FAIL and `WINSOR_TARGETS` stays off. What is now true that was not:
the FAIL is re-checkable, its diagnosis is measured, its stated mechanism is
refuted on the current engine, and its one surviving number is p 0.17 with no
mechanism behind it. Six frozen gates remain.

---

## O87 — the reviewer was chip-blind too, and said so out loud for a week

O85 recorded `plan_gw.py` as chip-blind and listed three fixes it did not
apply. This is the same blindness in a **fourth** place, and the one that was
printing a wrong number into the review of every chip week.

Reviewing GW16 2026-27 on 2026-12-22, `run_gw_review.py` printed

    perfect hindsight from these 15: 91 (3-4-3)

for a bench-boosted week that **scored 97**. A hindsight CEILING the week
itself beat is incoherent on its face. The cause: the ceiling ranged over the
best XI plus captain while bench boost had all fifteen scoring. The true
chip-aware ceiling was **102**.

### How it surfaced

Not from a failing test — there was no test — and not from an audit. It
surfaced because the output was *read*. Nothing in the suite could have caught
it: the ceiling had no test at all, and the three preceding reviews
(GW13-GW15) were chipless weeks where the chip-blind answer is the right one.
The defect was invisible for exactly as long as no chip was played.

**R113: a statistic that is only wrong under a condition the data has not yet
met is untested, not correct.** The chip path had never executed. "It has
always printed a sensible number" is a statement about the inputs, not the
code.

### A second defect in the same block

The role column was derived from `multiplier`. Under bench boost FPL sets
every multiplier to 1 — including the four bench slots — so the reviewer
labelled all fifteen `XI` and the boosted slots were indistinguishable from
starters. The pick's `position` carries what `multiplier` cannot. Those four
slots now read `BOOST`.

This one printed no absurd number. It would have been read straight past.

### The fix

Additive, one file, 76 insertions / 19 deletions.

| | |
|---|---|
| `scores_all_15(chip)` | bench boost, and only bench boost, pays the bench |
| `captain_copies(chip)` | 2 under triple captain, else 1 |
| `hindsight_ceiling(sq, chip)` | the XI search lifted to module level and made chip-aware; returns `(points, formation)`, formation `None` under BB because there was no shape to get right |
| `CHIP_LABEL` | the chip is printed in the squad header |
| role column | from the pick's position, not its multiplier |
| scoring set | `all 15` under BB, `XI` otherwise |

Making the ceiling chip-aware makes it **correct, not meaningful**. It still
has no null attached (O83/R110) and is still not a verdict on the decisions.

### Controls

14 tests (`tests/test_chip_review.py`), suite 418 → **432**. The fixture is
the real GW16 fifteen — positions and actual points — so the assertions are
about the week that exposed the defect rather than a shape invented to make
them pass (R85).

Nine negative controls, each reverting the FIX (R81), each **proved to have
changed the file before its result was read** (R112):

| Control | |
|---|---|
| `scores_all_15` → always False *(the original blindness)* | 5 fail |
| `scores_all_15` → always True | 5 fail |
| `captain_copies` → always 1 | 2 fail |
| `captain_copies` → always 2 | 6 fail |
| BB early-return deleted | 4 fail |
| BB ceiling drops the captain | 4 fail |
| BB reports a formation it did not choose | 2 fail |
| label loses the "15" | 1 fail |
| `manager` chip dropped from `CHIP_LABEL` | 1 fail |

The first reproduces the original symptom exactly:

    AssertionError: ceiling 91.0 below realised 97 -- a ceiling that the
    week itself beat is not a ceiling

Restoration verified by `md5sum -c` after every control. R112's diff guard
earned its keep on the first attempt: it is now routine rather than a reaction.

Regression-checked on GW15, a chipless week: ceiling 101, roles back to
`BENCH`, every other figure unchanged.

### A process failure worth recording

The first attempt at this edit sliced the file from the wrong `best = None` —
the one inside the function being inserted — and deleted 192 lines of
`run_gw_review.py`, including the finality gate and the whole population
section. It was caught by reading `git diff --stat` (`34 insertions, 192
deletions` for a fix described as additive) and restored from a backup taken
before the edit, verified byte-identical by md5 and `git status`.

**R114: an index-based slice is not an edit, it is a guess about where the
code is.** The retry used exact-string replacement with `assert count == 1` on
every anchor, which is what should have been used first. The backup is the
only reason this costs a paragraph instead of a day.

### Status

The reviewer is chip-aware. *(The planner followed in O89.)* **Three of
O85's four sites remain:** `plan_gw.py`
still optimises `best_xi` under every chip, `run_live_chip.py` still prints its
decision and never persists it, and the planner is still cash-blind and
one week long. Nothing here touches the model.

---

## S77 — GW16 and GW17 scored; three live weeks now, and the ranking has not broken

Continues S76, which scored GW15. Measured 2026-12-28, after GW17 reached
`finished=True, data_checked=True` at roughly 12:40 UTC. GW16 was re-scored
the same day from its archive, so both weeks in this entry were produced by
the same (post-O87, chip-aware) reviewer.

**Both forecasts are genuinely ex-ante**, and this time by construction
rather than by luck -- `C.proj_archive(decide_gw)` (O76) keeps one file per
week being decided, so the GW15 near-miss of S76 cannot recur:

| week | archive written | deadline | information through |
|---|---|---|---|
| GW16 | 2026-12-18T16:14:57Z | 2026-12-19 18:00 UTC | GW15 |
| GW17 | 2026-12-24T07:20:01Z | 2026-12-26 11:00 UTC | GW16 |

Nothing was refitted to score either.

### Headline, three live weeks

| | GW15 (S76) | GW16 | GW17 |
|---|---:|---:|---:|
| players with a fixture | 679 | 683 | 686 |
| sum xp | 761.2 | 785.4 | 752.9 |
| sum actual | 924.0 | 921.0 | 921.0 |
| ratio xp/actual | 0.824 | 0.853 | 0.817 |
| **spearman** | **0.6793** | **0.7269** | **0.7213** |
| MAE | 1.150 | 1.073 | 1.032 |
| RMSE | 2.264 | 2.134 | 2.044 |
| minutes spearman | 0.7802 | 0.7875 | 0.7692 |
| predicted starters / actual 60+ | 204 / 206 | 203 / 204 | 201 / 208 |

**The ranking statistic has held for three weeks.** The holdout band for
this engine is 0.661-0.709. GW15 sat inside it; GW16 and GW17 sat above it.

**What that does NOT establish, and the reviewer says so in its own
output.** "OUTSIDE" is printed without a direction claim for a reason. The
band is the spread of a SEASON-level holdout spearman; a single gameweek is
a different statistic with a different sampling distribution, and reading a
one-week 0.7269 as "better than holdout" borrows a threshold across
statistics -- R27, exactly. The honest reading is the weaker one: **three
live weeks produced nothing that looks like a broken ranking.** That is
worth having and it is not a win.

### The level gap is appearance mass again (R102)

The same decomposition as S76, twice more:

| | GW16 | | | GW17 | | |
|---|---:|---:|---:|---:|---:|---:|
| cohort | n | sum xp | ratio | n | sum xp | ratio |
| played 60+ | 204 | 515.1 | 0.656 | 208 | 496.3 | 0.604 |
| played 1-59 | 106 | 149.3 | 1.098 | 98 | 122.1 | 1.233 |
| **did not play** | **373** | **121.0** | -- | **380** | **134.5** | -- |

373 and 380 players carried 121.0 and 134.5 points of appearance
probability and returned nothing. Nobody knew which.

**A coincidence worth defusing before someone reads it as a bug.** The
"60+ cohort rescaled to 90 min" line prints **848.1 in both weeks**, from
different cohorts (204 vs 208 players) and different inputs (515.1 vs 496.3
sum xp). It is not a frozen constant: re-run at six decimals the two values
are **848.149578** and **848.144119**. Two separate processes, two separate
pickles, one computed expression with no literal in it. It is a collision at
one decimal place and nothing more. (Checked with a scratchpad copy of the
reviewer differing only in that format string; the repo file's md5 was
verified unchanged afterwards and `git status` was clean.)

The caveat on that line still stands and is still the important part: it
conditions on an outcome and cannot be promoted to a calibration
measurement.

### Calibration by decile

Monotone 1 to 10 in both weeks with no inversions. The under-prediction sits
where S76 found it -- deciles 6 and 7, rotation-risk players given 17-33
expected minutes who played 26-45. GW16 decile 10: 3.59 xp against 4.36
actual. GW17 decile 10: 3.45 against 4.04.

### Where the top end landed

| | GW16 | GW17 |
|---|---:|---:|
| top 15 by xp: sum xp | 63.6 | 62.1 |
| top 15 by xp: sum actual | **93** | **54** |

Two weeks, opposite outcomes, same process. GW16 was the model's good week
at the top end (Haaland 13, B.Fernandes 15, Calvert-Lewin 11, Groß 8);
GW17 was its bad one (Thiago 2, Calvert-Lewin 2, Groß 3, Gibbs-White 2, all
on 90 minutes). **n = 1 each way. Neither is evidence of anything.**

The week's actual top scorers remain largely invisible, as in S76:

| week | player | actual | xp | xp rank |
|---|---|---:|---:|---:|
| GW16 | Alysson | 15 | 1.76 | 208 |
| GW16 | Gakpo | 15 | 1.61 | 223 |
| GW16 | James | 11 | 0.91 | 321 |
| GW17 | João Pedro | 17 | 1.26 | **264** |
| GW17 | Hinshelwood | 16 | 1.82 | 191 |
| GW17 | Gusto | 10 | 1.35 | 250 |

### The live squad

| | GW16 | GW17 |
|---|---:|---:|
| scored | **97** | **68** |
| GW average | 68 | 60 |
| transfers / hits | 1 / 0 | **0** / 0 |
| chip | **bench boost** | none |
| points on bench | 0 (boosted) | 5 |
| overall rank | 5,799,040 -> **4,702,031** | -> **4,509,652** |
| GW rank | 728,460 | 3,243,520 |
| season total | 869 | 937 |
| within-squad spearman | 0.503 | 0.518 |
| perfect hindsight from the 15 | 102 | **69** |

Within-squad spearman at n = 15 is below anything this project reads, in
both weeks. Hindsight still has no null attached (O83) and is not a verdict.

**GW16: the bench boost returned 11.** The four boosted slots gave Trafford
6, Neto 2, Truffert 2, N.Williams 1 (on 6 minutes). The week was carried by
Barnes (3.64 -> 18), De Cuyper (3.57 -> 14) and the Haaland armband (13).
Whether 11 is a good or bad return for a bench boost is not answerable here:
there is no null for it, and O75's chip-timing work never produced one.

**GW17: the XI came within 1 point of the ceiling.** 68 scored against a
hindsight ceiling of 69 from the same fifteen. The planner's own section-A
XI would have started Neto (2, actually benched) over N.Jackson (9) -- the
user's XI beat the shipped recommendation by **7**, with captain and vice
identical. **This is n = 1 with no null and is NOT evidence the optimiser is
wrong.** It is recorded because it is the first live week where the XI
decision can be checked against both a ceiling and the tool's own answer,
and the tool lost.

**The GW17 transfer that was not made was worth +9** -- Barry 2,
Calvert-Lewin 11. The ledger should be precise about why that is not a
vindication of the recommendation: Calvert-Lewin's xp for GW17 was **2.0 at
rank 4**. The transfer would have been right for a reason the model did not
have. A +9 drawn from an 11-point haul the forecast did not see is luck
landing on the correct side of a coin the process never flipped.

**Wirtz is the standing hole.** 4.22 -> 6 (90 min) in GW16, then 4.05 -> 1
on **19 minutes** in GW17. Third consecutive week of being priced as a
nailed starter. Not investigated here.

### R115 — the provisional gameweek average is not a draft of the final one

Three weeks, three times the field moved up and the user's score did not:

| week | provisional average | final average | user's score |
|---|---:|---:|---:|
| GW15 (S76) | 50 | 55 | 76, unchanged |
| GW16 | 65 | 68 | 97, unchanged |
| GW17 | 57 | 60 | 68, unchanged |

**R115: scoring a provisional week compares your settled total against
everyone else's partial one, and the error has a direction -- it flatters
you, every time, by 3 to 5 points of average.** S76 said this once; three
weeks now say it with a consistent sign. The `finished and data_checked`
gate in `run_gw_review.py` is the only thing standing between this project
and a systematically optimistic weekly record. It blocked GW16 for two days
and was right to.

### Two findings turned up while running these weeks, NOT investigated

Recorded here because they would otherwise be lost (R93), not because they
have been worked on.

**1. The planner's four-week horizon is gated by a one-week ranking.**
*(FIXED in O88, 2026-12-28, together with a KeyError that killed section D
outright. The description below stands as written.)*
`plan_gw.py` cuts the transfer table with `T.head(10)` sorted by ONE-WEEK
gain, and section D then scores the horizon only over those ten rows. A
scratchpad copy widened to 400 surfaced Mendy (+3.67 horizon), Ajayi
(+3.49) and Barry -> Calvert-Lewin (+3.31), none of which the shipped run
could see. This is a **fourth face of O85's "one week, statelessly"** and
the one that most directly contradicts O84's premise, since O84 bench-tested
a horizon objective that the shipped tool cannot actually reach past the
one-week top ten.

**2. O76's "ex-ante by construction" holds only until the deadline passes,
and nothing enforces it.** `run_live_project.py` takes the week it is
deciding from the API's `is_next`, which keeps reading the same gameweek
AFTER that week's deadline. A post-deadline re-run therefore overwrites the
ex-ante archive with a forecast built on information the decision could not
have had, and `run_gw_review.py` has **no check on the archive's `written`
timestamp against the deadline** -- it would score the replacement without
complaint. On 2026-12-26 at 11:16 UTC, sixteen minutes after the GW17
deadline, a re-run was requested and refused for this reason; the archive
was verified still dated 24 Dec. **The fix is cheap and not applied:** stamp
the deadline into the archive, and have the reviewer refuse a forecast
written after it.

### A process failure, recorded

**The GW17 deadline was missed.** The planner was run on 24 Dec and produced
a recommendation; nothing was set to watch the clock, and the week was
entered with the recommendation unexecuted and the free transfer rolled.
The GW16 Friday planner task had failed the same way for a different reason
-- it existed on disk and was never registered with the scheduler, which was
not checked. Both are the same omission: **a scheduled thing is not set up
until it has been seen in the scheduler's own list.** The GW18 alarm was
verified present before being reported.

### What is NOT established

**n = 3 gameweeks.** There is still no null for a single-week calibration
ratio, and the spearman-vs-band comparison is the only figure in this entry
with any reference behind it -- and it is a cross-statistic comparison that
R27 warns against. Everything else is description.

**The squad results are not attributable to the model.** 97 and 68 against
averages of 68 and 60 are two draws from a distribution whose width this
project has measured (S72b/S73b, eight seasons) and this entry has not
benchmarked against. O79 did that work for GW1-15 and found the excess was
entirely the armband; it has not been redone with GW16-17 included.

### Reproducing this

```
cd fpl2 && OMP_NUM_THREADS=4 FPL_ENTRY=<id> ../.venv/bin/python run_gw_review.py 16
cd fpl2 && OMP_NUM_THREADS=4 FPL_ENTRY=<id> ../.venv/bin/python run_gw_review.py 17
```

Both refit nothing and both read `C.proj_archive(gw)`. Every figure above
came from those two runs and from `entry/<id>/history/`.

---

## O88 — the horizon could only re-rank the one-week top ten, and it crashed on a stale forecast

S77 recorded this as an open finding and did not work on it. This is the
work. A second defect in the same section turned up while benching the first,
and it was live: section D did not run at all on 2026-12-28.

### 1. The horizon was asked only about the answers to a different question

`plan_gw.py` built its candidate table `T` from every legal (out, in) pair,
cut it with

```python
T = T.sort_values("gain", ascending=False).head(10)
```

and then section D iterated `T` to re-rank those candidates over four
gameweeks. **One `head(10)` served two masters**: a display cut for section
B's table, and -- silently -- the candidate set for the horizon. So the
four-week question was only ever asked of the ten transfers the ONE-WEEK
objective already liked. A transfer that is mediocre this week and excellent
over the horizon could not appear in the horizon table, because it was never
scored.

This is the fourth face of O85's "one week, statelessly", and the one that
undercuts O84: **O84 benched a horizon objective that the shipped tool could
not reach.**

**R116: a cut that something downstream iterates is not a display cut.** The
line reads as formatting and behaves as a filter. Nothing in the output said
ten of 1,989 candidates had been considered; the table simply ended.

### What it cost, on the live GW18 bench

1,989 legal transfers. Ranked in full:

| | out -> in | this week | horizon GW18-20 | one-week rank |
|---|---|---:|---:|---:|
| horizon answer | Mfuni -> Ajayi | +0.99 | **+3.14** | **#13** |
| one-week answer | N.Williams -> Hall | **+1.33** | +1.40 | #1 |

The horizon winner ranked **thirteenth** this week -- outside the old gate by
three places. It is not a marginal case either: Thiaw -> Muñoz ranks **#512**
on one-week gain with a NEGATIVE weekly value (-0.28) and is worth +1.96 over
the horizon. The old code could not see any of it.

The planner now prints both cuts and what each hides:

```
  showing the top 10 of 1,989 legal transfers by THIS WEEK's gain;
  section D re-ranks all 1,989 over the horizon
  ...
  ... 1,969 further candidates ranked and not shown (all 1,989 were scored)
  best over GW18-20: Mfuni -> Ajayi  (+3.14 horizon, +0.99 this week)
  ^ it ranked #13 of 1,989 on THIS WEEK's gain -- outside the top 10, so the
    pre-O88 planner could not have surfaced it
```

The last line is deliberate. The defect was invisible because the output
never mentioned the cut; the fixed tool reports when its answer is one the
old one could not have found.

### 2. A KeyError that killed section D outright, found while benching

Running the planner for GW18 against the projection on disk:

```
File "plan_gw.py", line 370, in horizon_value
    f = frame.assign(xp=frame[g])
KeyError: np.int64(21)
```

`gws` came from the FIXTURE list -- `target` to `target+3`, so GW18-21 --
on the unstated assumption that the projection covers the same window.
`run_live_project.py` writes four weeks starting at the week it DECIDES, so a
projection built for GW17 covers GW17-20. Asked for GW21, `frame[21]` raised
and section D died.

**R113 again, exactly.** The crash is impossible whenever the projection is
fresh, which it had been every previous week. "It has never crashed" was a
statement about the inputs. It took a stale forecast -- a deadline missed,
nothing rebuilt -- to meet the condition.

`horizon_gameweeks(fixture_gws, projected_gws)` now intersects, and the
header says what was lost:

```
  SHORT HORIZON: fixtures run to GW21 but the forecast stops at GW20;
  GW21 not scored. Re-run run_live_project.py for the full window.
```

An empty intersection returns early with the same explanation rather than
raising.

### The fix

Additive, one file. Three functions lifted to module level so they can be
tested without the network, which is why `main()` being monolithic had kept
any of this untested:

* `horizon_gameweeks(fixture_gws, projected_gws)` -- the intersection.
* `horizon_value(frame, gws)` -- was a closure over `gws`; now takes it.
* `rank_horizon(T, sq_h, avail, wide, gws)` -- scores the FULL table and
  returns it with a `gw_rank` column, so a row the old gate would have hidden
  says so in its own output.

`SHOW_B = 10` and `SHOW_HZ = 20` are presentation only and `rank_horizon`
never sees them.

**Cost.** 0.3 seconds for the one-week pass, 55 seconds to rank all 1,989
over three weeks. On a tool run once a week behind a 250-second projection
rebuild, that is not a constraint, and no approximation was needed. Had it
been, the right answer was a disclosed bound, not a silent one.

### What this does NOT establish

**The horizon column is now CORRECT. It is not AUTHORITATIVE.** O84 bench-
tested the planner's horizon objective and found no evidence it beats the
simpler one-week gain; that result is unchanged. Widening the candidate set
fixes a tool that was answering its own question wrongly -- it says nothing
about whether the question is worth asking. The two columns still disagree
(GW18: Ajayi over Hall) and this project has no result telling the user which
to follow.

**No live decision is validated here.** +3.14 against +1.40 is a forecast
difference, not a measured gain, on an engine whose own one-week MDE work
(S53, O80) puts effects of this size well inside the noise.

### Controls

19 tests (`fpl2/tests/test_horizon_candidates.py`), suite 432 -> **451**.
The fixture is synthetic and says so: the property under test is "a candidate
ranked below the display cut can still win the horizon", which needs a
candidate set whose two orderings are known by construction. A guard test
asserts the late bloomer really does rank outside BOTH cuts, so the
regression test cannot go vacuous (R85).

Ten negative controls, each reverting the FIX (R81), each diffed against its
backup before its result was read (R112), each restoration verified by md5:

| control | result |
|---|---|
| candidate set cut back to `head(10)` (the original defect) | 9 failed |
| `horizon_gameweeks` returns the fixture list (the KeyError bug) | 3 failed |
| `horizon_gameweeks` unions instead of intersecting | 3 failed |
| `gw_rank` counted from zero | 2 failed |
| `horizon_value` drops the captain | 2 failed |
| `horizon_value` scores only the first week | 6 failed |
| `rank_horizon` sorts ascending | 3 failed |
| no legal XI returns 0.0 instead of `-inf` | 1 failed |
| `rank_horizon` filters by the DISPLAY cut | 9 failed |
| unresolvable candidates are not skipped | 1 failed |

The first reproduces the original symptom in the test's own words:
`the horizon winner was not even scored -- the candidate set is cut`.

**TWO CONTROLS WERE WEAK ON THE FIRST PASS AND THE TESTS WERE FIXED, NOT THE
CONTROLS.** "Unresolvable candidates are not skipped" PASSED -- 17/17 -- because
the test's unresolvable candidate was unresolvable on BOTH sides, so the
surviving outgoing check masked the removal of the incoming one. And "filters
by the display cut" failed only a source-inspection test, because `SHOW_HZ`
was 20 against a 15-candidate fixture, making the filter a behavioural no-op.
The fixture grew to 25 candidates with the winner at #22 -- outside both cuts
-- and the unresolvable case was parametrized over all three ways a candidate
can fail to resolve. Both controls then failed on behaviour.

This is the fourth entry in a row to catch a vacuous control (O83, O84, O86,
this). R112 is holding, and it keeps finding the same thing: **a control that
passes is a claim about the TEST, not about the code.**

### Status

Section D now ranks every legal transfer and refuses to run past the end of
its own forecast. **Two of O85's four sites remain:** `plan_gw.py` still
optimises `best_xi` under every chip and never prints its objective, and
`run_live_chip.py` still prints its decision and never persists it. The
planner is still cash-blind. Nothing here touches the model.

---

## O89 — the planner now prices the week it will actually play

O85's first site, fourteen weeks after it was recorded and three entries
after it was listed as "not fixed". O87 fixed the same blindness in the
reviewer; this is the half that decides rather than reports.

### The defect, as O85 left it

`run_live_chip.py` said `policy says: bboost`. `plan_gw.py` ranked every
transfer on `optimise.best_xi` -- eleven players plus captain -- while under
bench boost all fifteen score. The objective the planner optimised was not
the objective the week would be scored on, and the best move under the chip
sat EIGHTH in its printed table.

**O85 was careful to call this a declared limitation rather than a bug**:
line 3 of the docstring read *"This gameweek's decision with no chip"*. That
distinction is what made it survive three entries. It should not have:
**R111 -- a tool that declares its assumption in a docstring has not
disclosed it. The caveat belongs in the OUTPUT, next to the number it
conditions.** A confident ranked table with no objective printed on it is
read as the answer, at a deadline, by someone who has just been told to play
a chip by the other half of the same workflow.

### What it is worth, on live GW18 data

Same squad, same forecast, same bank. Only the objective changes:

| objective | value of the squad | best transfer | gain |
|---|---:|---|---:|
| XI + captain | 45.90 | N.Williams -> Hall | +1.33 |
| all 15 + captain (bboost) | **53.88** | **Truffert -> Hall** | **+3.54** |
| XI + 3x captain (3xc) | 51.47 | N.Williams -> Hall | +1.33 |

**The chip changes the ARGMAX, not only the magnitudes.** Under bench boost
the player to sell is Truffert, not N.Williams.

And the mechanism is sharper than "the numbers get bigger". Under the
chipless objective those two reads were **tied at +1.33**:

```
N.Williams   1.59   Hall  NEW  3.54  £+0.5m  +1.33
  Truffert   0.00   Hall  NEW  3.54  £-0.2m  +1.33
```

A benched player's own xp does not enter XI + captain AT ALL, so a dead
bench slot and a healthy one are worth exactly the same to sell. The planner
was choosing between them on nothing, and the tie was being broken by row
order -- O83/R109 territory, reached from a different direction. Bench boost
makes all fifteen score, the two stop being interchangeable, and Truffert
(suspended, 0.00 xp) is worth £2.21 of expected points more to move on.

Triple captain moves the total by exactly the armband (+5.57, Haaland) and
leaves the transfer alone, which is correct: the swap does not touch the
captain.

### The fix

`optimise.chip_value(rows, score, chip)` returns `(xi, captain, value)` under
the chip in force. The planner's `best()` calls it; so does the horizon.

**One definition, not three.** O87 gave `run_gw_review.py` its own
`scores_all_15` / `captain_copies` / `CHIP_LABEL`. Those moved into
`optimise.py` and the reviewer now imports them under the same names. A
second copy of "which chip pays the bench" is a second thing to get wrong,
and the reviewer and the planner disagreeing about it is how a week gets
planned under one objective and scored under another.

**`simulate.py` IS DELIBERATELY NOT TOUCHED.** It scores chips inline and
every recorded backtest in this ledger depends on its arithmetic. Changing it
would silently re-date results going back to S1.

**A chip is one week long.** `horizon_value(frame, gws, chip, chip_gw)`
applies the chip to `chip_gw` and to no other week. Summing a four-week
horizon with bench boost switched on throughout would price three weeks that
will never be played that way -- the opposite error to O85's and just as
wrong. Under free hit section D is skipped outright with its reason printed:
the squad reverts, so the horizon prices players the user will not own.

**Free hit and wildcard do not rescore a squad**, they change which squads
are reachable. `CHIPS_THAT_RESCORE` is `("bboost", "3xc")` and the two
unlimited-transfer chips get a banner saying section B is ranking one swap
and is the wrong question for that week.

### How the chip reaches the planner, and why that is still unsatisfying

`FPL_CHIP=bboost|3xc|freehit|wildcard`, validated -- a misspelling stops the
run rather than quietly pricing a chipless week.

**An environment variable is not an artefact, and this is the weak part of
the fix.** Before a deadline there is nothing to read: `active_chip` appears
on the picks endpoint only once the week has started. `run_live_chip.py`
computes its recommendation and prints it without ever persisting it (O85's
second unfixed site), so there is no stamped file to join to. The human still
carries the chip between the two scripts. What has changed is that the tool
now says which week it priced, so a human carrying it wrongly can see that
they did.

### The armband under bench boost, measured rather than assumed

FPL lets the captain be any of the fifteen, so `chip_value` takes the maximum
over the SQUAD. `simulate.py` takes it from the best XI. **These never
disagree on a legal squad** -- the XI bounds always admit a formation holding
the best outfielder and `best_xi` starts the better goalkeeper, so the global
maximum is always in the eleven. 0 divergences in 20,000 random 2/5/5/3
squads.

The squad form is used because it is what the RULES say, not because it
changes an answer. A test pins the equivalence so that a future change to the
bounds or the composition fails loudly instead of quietly costing points in a
bench-boost week.

### Controls

30 tests (`fpl2/tests/test_chip_objective.py`), suite 451 -> **481**.

**The no-chip path is unchanged.** The live GW18 run before and after the fix
is identical in every figure -- 45.90, 47.22, the same XI, the same horizon
table -- differing only in the new objective labels and in
`selected_by_percent`, which the API moves between runs and this change does
not touch.

Fourteen negative controls, each reverting the FIX (R81), each diffed against
its backup before its result was read (R112), md5-verified after each:

| control | result |
|---|---|
| `chip_value` ignores the chip (the original blindness) | 5 failed |
| `scores_all_15` always False | 11 failed |
| `scores_all_15` always True | 14 failed |
| `captain_copies` always 1 (3xc does nothing) | 4 failed |
| `captain_copies` always 2 | 12 failed |
| bench boost forgets the armband | 2 failed |
| free hit treated as rescoring the week | 1 failed |
| the chip applied to EVERY week of the horizon | 3 failed |
| the chip never applied in the horizon | 1 failed |
| a misspelt chip accepted silently | 4 failed |
| `objective_label` never names the chip | 1 failed |
| the bench stays a bench under bench boost | 1 failed |
| the reviewer keeps its own private copy | 1 failed |
| **bboost armband from the XI, not the squad** | **0 failed -- EXPECTED** |

**The last one passes and is reported as passing.** It is the documented
no-op: the two forms are equivalent on a legal squad, which is the measured
claim above, so no behavioural test can distinguish them. Reporting it as a
failing control would be claiming evidence that does not exist; dropping it
would hide that one line of the fix is unpinnable by behaviour. The
equivalence test is what guards it.

### What this does NOT establish

**No chip decision is improved by this.** O75 and `chips.py` decide WHICH
chip to play and WHEN, and nothing here touches them. This makes the planner
answer correctly once a chip has been chosen; choosing it remains the weaker
link, and the GW16 bench boost returned 11 points from four boosted slots
(S77) under a policy with no null attached.

**+3.54 against +1.33 is a forecast difference, not a measured gain.** S53
and O80 put effects of that size inside the noise.

### Status

**Two of O85's four sites fixed** (reviewer O87, planner here). Remaining:
`run_live_chip.py` still prints its decision and never persists it, which is
why this fix needs an environment variable; and the planner is still
cash-blind -- the transfer table shows `spend` but never the bank left after,
nor whether a named next-week target survives the move. Nothing here touches
the model.

---

## O90 — the planner now says what the bank holds after the move, and what that forecloses

O85's second and third sites, closed together because they are one question.
With O87 (reviewer) and O89 (planner chip), this leaves one of the four.

### The defect

`plan_gw.py` ranked on xp gain and printed `spend`. **`spend` is what the move
costs; it is not what is left for the next one.** At GW17 the recommended
`N.Williams -> Muharemović` spent £0.6m of a £1.2m bank and the user's intended
`Barry -> Calvert-Lewin` needed £0.7m -- **short by £0.1m**, with nothing on
screen saying so.

O85's third site is the same shape: Trafford is Leeds, so `Muharemović` plus
`Calvert-Lewin` would be three Leeds players. The planner enforced the cap for
the transfer in hand and reported `squad clubs: none beyond 2` -- true of the
squad owned, uninformative about the squad the user was two moves from owning.

**"Can I still afford him?" and "would he be a third Leeds player?" are one
two-move question**, so they are answered by one function or neither is
answered.

### The fix

* **`bank_aft` on every row** of the transfer table, and under the
  recommendation in words.
* **`FPL_TARGET="Name, Name"`** adds a column per target: `ok`, `-£x.xm` when
  the bank cannot reach it even by selling the dearest player in that
  position, `NxCLU` when it is affordable but would put N in one club, `own`
  when it is already yours.
* **The club check uses both caps**: over `C.MAX_PER_CLUB` (3) reads ILLEGAL,
  over `CLUB_CAP` (2, the default) reads as a breach of the user's own
  preference and says it is legal. R66 is a preference and is now printed as
  one rather than enforced or ignored.
* **The selling-price caveat is in the OUTPUT** (R111 again), next to the bank
  line it conditions, instead of in the docstring where it has sat since the
  file was written.

### "Reachable" was the easy answer and the wrong one

The first version printed `ok` whenever ANY sale reached the target. Run live
for GW18 with `FPL_TARGET="Calvert-Lewin"` it said `ok` -- correctly, and
uselessly:

```
Calvert-Lewin stays reachable: sell N.Jackson (£7.0m), leaving £1.1m
   -- but your cheapest FWD, Barry (£5.7m), is £0.2m short
```

The only route to the target sells a starter. A bare `ok` hides exactly the
thing O85 was about, so the detail now names the cheapest sale that does NOT
reach it and the gap. **The judgement stays with the human; the arithmetic
does not.**

That is the same squad and the same shortfall as GW17, one week later and
£0.1m wider.

### What it found on the live GW18 bench

Six of the top ten transfers by one-week gain are Leeds defenders. Every one
of them turns a later `Calvert-Lewin` move into a **third Leeds player**:

| out -> in | spend | bank after | Calvert-Lewin |
|---|---:|---:|---|
| N.Williams -> Hall (NEW) | +£0.5m | £0.6m | ok |
| Truffert -> Hall (NEW) | -£0.2m | £1.3m | ok |
| Truffert -> Muharemović (LEE) | +£0.1m | £1.0m | **3xLEE** |
| N.Williams -> Muharemović (LEE) | +£0.8m | £0.3m | **3xLEE** |
| Mfuni -> Bogle (LEE) | +£0.9m | £0.2m | **3xLEE** |

The ranking column does not know any of this and should not: these are
constraints on the NEXT decision, not a correction to this one's xp. The point
is that they are now on the same screen.

### What this does NOT establish

**No gain is claimed.** This is an interface fix, as O85 said the whole class
was: "a tool whose scope is narrower than the decision it is used to make, and
which does not say so where it is read." Nothing here changes a projection, an
optimiser, or a ranking -- the live no-chip run is identical in every xp and
gain figure before and after.

**Affordability remains MILDLY OPTIMISTIC and now says so.** Prices are
`now_cost`; a player who has risen sells for less (you keep half the profit),
measured at about £1.0m across a full squad. A move reading as just affordable
may not be. The number is printed with that sentence attached.

**One sale, one position.** `target_reach` assumes you buy the target by
selling one player in the same position. That is the ordinary route, not the
only one, and the function does not search two-move combinations. It is a
disclosure, not an optimiser.

### Controls

22 tests (`fpl2/tests/test_cash.py`), suite 481 -> **503**. Sixteen negative
controls, each reverting the FIX (R81), each diffed before reporting (R112),
md5-verified after:

| control | result |
|---|---|
| the bank left is ignored (cash-blind again) | 4 failed |
| affordability comparison inverted | 9 failed |
| the DEAREST sale reported instead of the cheapest | 3 failed |
| the "your cheapest is short" clause dropped | 1 failed |
| the player you sell still counts towards the cap | 1 failed |
| soft and hard caps swapped | 1 failed |
| the club cap not checked at all | 2 failed |
| out-of-reach reported as ok | 2 failed |
| a substring beats an exact name | 1 failed |
| an ambiguous name silently takes the first match | 1 failed |
| an unknown name skipped without complaint | 1 failed |
| the float tolerance dropped | 3 failed |
| a target already owned treated as buyable | 1 failed |
| **`bank_aft` is just the bank** | **4 failed (was 0 -- see below)** |
| `spend` has the wrong sign | 4 failed |
| the concentration price not charged | 1 failed |

**THE HEADLINE OF THIS FIX WAS VACUOUS ON THE FIRST PASS.** Breaking
`bank_aft` outright -- replacing `bank - spend` with `bank` -- left all
sixteen tests passing. The column was built inline inside `main()`, which is
unreachable from a test, so the one number O85 actually asked for was the one
number nothing checked. The row builder came out to module level as
`candidate_row(...)` and six tests now cover it.

Fifth entry in a row to catch a vacuous control (O83, O84, O86, O88, this),
and the first where the gap was in the PRIMARY deliverable rather than a
secondary assertion. R112 found it because the control was run at all; the
habit of running a control even when the fix is "obviously" correct is what
turned an untested headline into a tested one.

### Status

**Three of O85's four sites fixed** (O87 reviewer, O89 planner chip, O90 cash
and club). Remaining: `run_live_chip.py` still prints its decision and never
persists it, which is why O89 needs an environment variable. The planner is no
longer one week long in its candidate set (O88) nor stateless about money, but
it still models exactly one transfer -- the budget constraint linking this week
to next is DISCLOSED now, not optimised. Nothing here touches the model.

---

## O91 — the chip decision is an artefact now, not a line of terminal output

O85's fourth and last site. With O87, O89 and O90 this closes the entry.

### The defect

`run_live_chip.py` computed `decision` at one line and `print`ed it four lines
later. **That was all.** `fpl2_live_chip_out.pkl` carries the forecast frame,
not the chip call, so nothing joined this script's answer to `plan_gw.py` --
which has to know it, because a chip changes what scores (O89).

The join was **a human reading two terminal outputs**. O85 recorded that as
the root of its first site and was right: at the GW16 deadline `policy says:
bboost` was on screen while the planner ranked transfers on XI + captain, and
I passed the wrong ranking through twice before the user caught it.

O89 could only work around this. It had to read the chip from `FPL_CHIP`,
and its own entry said so: *"an environment variable is not an artefact, and
this is the weak part of the fix."*

### The fix

`C.chip_archive(decide_gw)` -- `data/cache/chip_archive/fpl2_live_chip_gw18.json`
-- **keyed by the week it decided**, for the same reason as `proj_archive`
(O76): a chip call for GW17 is not a chip call for GW18, and a consumer that
cannot tell the difference acts on a stale one silently.

The producer writes the decision and stamps it, with **nothing duplicated
between the two files**: who and when live in the sidecar (`C.stamp`), what
was decided lives in the JSON. A consumer reads both.

The planner resolves in this order, and prints the sentence that explains it:

| | |
|---|---|
| `FPL_CHIP=<chip>` | you are playing this, whatever the policy said |
| `FPL_CHIP=none` | you are playing NOTHING, whatever the policy said |
| the stamp for THIS week | the policy's answer, adopted and attributed |
| nothing | no chip, said out loud |

**"Unset" and "none" are different intentions and do not collapse.** Unset
defers to the stamp; `none` overrules it and says what it overruled. When you
and the policy disagree, your choice wins and the output says the policy
disagreed.

### Every refusal names itself

A stale file, a corrupt file, a decision naming something that is not a chip,
and a policy that genuinely said PLAY NOTHING all produce "no chip" -- and
they are four different facts. **Treating the first as the last is exactly
how a chip week gets priced as a chipless one**, which is the defect O85
found, reintroduced through the back door of a quiet failure path. So each
has its own sentence and three of them carry `IGNORED`.

An UNSTAMPED file is still read -- the decision in it is usable -- but the
note says the producer is unknown rather than naming one that was never
recorded. Presence is not provenance (O73/R95).

### What this does NOT establish

**The policy is not improved and is not validated here.** `chips.rolling_policy`
was measured at +119.8 pts/season over 8 holdout seasons (S50) and nothing in
this entry re-tests it. This makes its answer REACH the tool that needs it; it
says nothing about whether the answer is right. The GW16 bench boost returned
11 points from four boosted slots (S77).

**Adoption is a real decision and it is defended by disclosure, not by
proof.** The planner now acts on a file it did not previously read. The mirror
of O85's defect would be pricing a chip the user has no intention of playing,
so `FPL_CHIP=none` exists, the adopted chip is printed above every table with
its provenance, and a stamp for another week is never used.

### Controls

22 tests (`fpl2/tests/test_chip_handoff.py`), suite 503 -> **525**. Eleven
negative controls, each reverting the FIX (R81), each diffed before reporting
(R112), md5-verified after:

| control | result |
|---|---|
| the week key is not checked (a stale chip call is used) | 2 failed |
| a missing week key defaults to the week asked for | 1 failed |
| a corrupt file silently treated as no chip | 1 failed |
| "play nothing" and "no file" collapse into one message | 1 failed |
| a decision naming a non-chip is passed through | 1 failed |
| the environment no longer overrides the stamp | 1 failed |
| disagreement between you and the policy not flagged | 1 failed |
| `FPL_CHIP=none` falls through to the stamp | 2 failed |
| "none" rejected by the validator | 1 failed |
| an unstamped file claims a producer it never recorded | 1 failed |
| a missing file reported as a decision to play nothing | 2 failed |

**THE PRODUCER SIDE IS NOT UNIT-TESTED**, and this is a real gap rather than
an oversight: the write sits inside `run_live_chip.py`'s `main()`, after a
panel rebuild, a model fit and several API calls, and nothing short of the
whole pipeline reaches it. It was verified by RUNNING it end to end and
reading the artefact it produced, then re-running the planner against that
artefact. That is weaker than the consumer's eleven controls and is recorded
as such.

### Status

**O85 is closed.** All four sites: the reviewer (O87), the planner's chip
objective (O89), cash and the club cap (O90), and the handoff (this). The
planner is no longer chip-blind, cash-blind, one week long in its candidate
set, or dependent on a human to carry the chip decision.

What O85's root sentence still describes correctly: **the planner optimises
ONE TRANSFER.** The budget and club constraints linking this week to next are
disclosed, not optimised, and a two-move plan remains the user's judgement.
Nothing in any of the four entries touches the model.

---

## S78 — R66 re-priced on BOTH axes, and the "fixture clash" was backwards

The user asked, on the GW18 deadline day, whether the rules HE had imposed are
backed by evidence: "No quiero imponer nada subjetivo." Two of his rules were
live that morning — R66 (max 2 per club) and a new one about non-starters
(S79 below). This prices R66 against the alternative he had just rejected.

### The setup

GW18, after the agreed Barry -> Calvert-Lewin, three candidate second
transfers, all legal, all affordable, scored under 3xc with
`optimise.chip_value` and with `run_conflict.squad_variance` using S64's
cached covariances (`fpl2_s64_pairs.pkl`, 11 seasons, control at ~0).

| option | xp | sd | cov contribution | bank | clubs > 2 |
|---|---:|---:|---:|---:|---|
| A  no 2nd transfer | 51.03 | 11.68 | +3.93 | £0.3m | none |
| B  Truffert -> Kayode (BRE) | 52.19 | 11.68 | +3.93 | £1.1m | none |
| C  Truffert -> Ajayi (HUL) | 52.17 | **11.48** | **-0.78** | £1.5m | none |
| D  Truffert -> Muharemovic (LEE) | **52.57** | 12.02 | +12.06 | £0.2m | **LEE 3** |

Against B: C is **-0.02 xp and -0.20 sd**; D is **+0.38 xp and +0.34 sd**.

### The clash claim was BACKWARDS and I had told the user it was a concern

Option C buys Ajayi (HUL) while the squad holds Calvert-Lewin and Trafford
(LEE), and **HUL v LEE is the GW18 fixture**. I presented that collision to
the user as a reason to prefer Kayode, decomposing Ajayi's xp to show that
41% of it needs a Leeds clean sheet while Calvert-Lewin is bought for Leeds
goals. All of that arithmetic is correct and the conclusion drawn from it was
wrong.

S64 measured opposing-pair covariance at **-1.474** for attacker vs defender,
negative in **11 of 11 seasons** against a control at +0.034. Opposing players
HEDGE each other. Option C therefore has the LOWEST spread of the four, and
its expected points are indistinguishable from B (-0.02). The collision is a
mild diversification benefit, not a cost.

The recommendation (Kayode) survived, because B and C are within 0.02 xp of
each other and B leaves a simpler bank position. **The reasoning given for it
did not.** R54 already says a confirmed mechanism must be reported with its
size; this is the same failure one level down — a confirmed mechanism reported
with the wrong SIGN, because "both my players are in one match" was read as
concentration when S64 had already classified it as the opposite.

**R117: a within-match pair is not concentration unless the players are on the
SAME side. Opposing players are negatively correlated (-1.474 att_vs_def,
11/11 seasons); same-club players are positively correlated (+3.319 def_vs_def).
The two have opposite signs and the word "clash" hides which one is in play.**

### What R66 is actually worth

Option D's covariance contribution is +12.06, of which **+6.64 — more than
half — is the single Trafford/Muharemovic pair**, two Leeds defenders sharing
one clean sheet (p = 0.369). That is the `same_team def_vs_def` cell, S64's
largest measured effect at +3.319, positive in 11 of 11 seasons.

So R66 is **NOT subjective**. The mechanism it guards against is measured, with
a control, across eleven seasons, and today it is the dominant term in the
squad's covariance.

**But the size is what it has always been.** +0.38 xp for +0.34 sd on a
~52-point week, against a single-season noise floor of 112-125 (R1). Both
sides of the trade are far below anything this project can resolve in a season,
let alone a week. S64's verdict stands verbatim: CONFIRMED MECHANISM, MARGINAL
EFFECT.

And enforcing it is not free. M38 already measured the cost of restoring it:
**0.00 at the GW9 wildcard, 2.81 xp over GW12-15, and -6 realised points in
the week it was restored.**

### Verdict

R66 is evidence-backed as a mechanism and marginal as a quantity. M38's design
— price it, do not forbid it, `CLUB_PENALTY = 0.0` by default — is the correct
response and needs no change. What the user should NOT do is treat the rule as
free: it has cost real points twice and its benefit has never exceeded the
noise floor.

**The evidence can say what each side costs. It cannot say which side to
prefer, because that is a risk preference and not a fact.** Stated here so it
is not mistaken for a measurement later.

---

## S79 — the "no non-starters" rule is already enforced for free, except under bench boost

Stated by the user on 2026-12-29: never transfer in a player who will not be
in the starting XI, unless bench boost is in force.

Measured on all 2,003 legal GW18 transfers, re-optimising the XI after each:

| objective | transfers with gain > 0 | of those, incoming BENCHED | best benched gain |
|---|---:|---:|---:|
| XI + captain | 203 | **0** | +0.00 |
| XI + captain x3 (3xc) | 203 | **0** | +0.00 |
| all 15 + captain (bboost) | 360 | **157** | **+1.92** |

1,554 of 2,003 legal transfers (77.6%) bring in a player who would not start.

**The rule has NO BITE in section B.** A benched incoming player contributes
exactly 0 to XI+captain, so his gain is exactly +0.00 and he can never
outrank a starter. The rule is a restatement of the objective, not a
constraint on it. **The bench-boost exception the user attached is exactly
right and is now measured**: under bboost all 15 score, 157 positive-gain
moves bench the incoming player, the best worth +1.92.

**Where it DOES bite: section D, the horizon.** `hz_gain` sums the objective
over four weeks, so a player benched THIS week can rank high on later ones.
GW18's own table had it at rank 11 of 2,003:

    Verbruggen -> Tzolakis   gw_rank 548   gw_gain +0.00   hz_gain +2.85
    Trafford   -> Tzolakis   gw_rank 696   gw_gain -0.18   hz_gain +2.68

A `gw_gain` of exactly +0.00 is the signature of a benched incoming player.
Nothing in the output says so.

**R118: before coding a rule, measure whether the objective already enforces
it. A constraint that never binds is not a safeguard — it is a belief that
the tool is doing something it is not, and it will be trusted in the one case
where it does not hold (here: bench boost, where the sign flips entirely).**

Fix: FLAG in section D, do not filter. A hard filter would delete the point of
a horizon. Two edge cases left to the user and NOT resolved: an enabling move
(sell a starter for bench fodder to fund an upgrade elsewhere) is forbidden by
the rule as stated, and the planner models only one transfer so it cannot
express that anyway.

### The exception has a trap, and the user's own squad is the case

Raised by the user the same day: "compramos a Neto y aún no ha jugado ninguna
jornada para nosotros."

Checked against `entry/{id}/transfers/` and the weekly picks:

    GW16  OUT Tavernier GBP6.4m  ->  IN Neto GBP6.5m
    GW16  squad slot 13 (BENCH), multiplier 1 | played 90 min, 2 pts
    GW17  squad slot 13 (BENCH), multiplier 0 | played 90 min, 2 pts
    GW18  would be benched again

**GW16 was the BENCH BOOST week.** The multiplier of 1 on a bench slot is the
chip, not an error: under bboost all 15 score. So the GW16 recommendation to
buy a player who would not start was CORRECT under the objective in force that
week — it is the 157-of-360 case measured above — and it stopped being correct
the moment the chip was spent. Neto has since been a bench slot that returns
nothing, and the transfer bought roughly 2 points of one-off chip value.

**The mechanism.** The planner prices ONE week. Under a chip that re-scores the
squad (`CHIPS_THAT_RESCORE`), the set of good transfers is structurally
different — 157 of 360 positive moves bench the incoming player, against 0 of
203 with no chip. The chip lasts one week; the player you bought with it stays
until you spend another transfer removing him.

**R120: a transfer made under a chip that re-scores the squad must be priced
over the weeks the player will be HELD, not the week the chip is played. The
chip expires; the asset does not.** This is R55 ("price a HELD decision over
the horizon it is held for") recurring one level up — there it was a wildcard
squad priced off one gameweek, here it is a single transfer priced off one
chip week. Second occurrence of the same error class.

Fix, for O92's list: when a chip in `CHIPS_THAT_RESCORE` is in force, section B
must ALSO show each candidate's gain under the no-chip objective, and say
plainly which weeks of the horizon the incoming player is expected to start.
A move that is positive only under the chip is a one-week rental being paid
for with a permanent transfer, and the output should say so.

---

## M42 — the projection archive carries GW17's fixtures under a GW18 label

`data/cache/proj_archive/fpl2_live_proj_gw18.pkl` has, for all 20 teams and
all four projected weeks (GW18-21), the opponent pairings of the real **GW17**
fixtures, home/away unchanged, the same ten pairings repeated every week. The
archive says Ajayi (HUL) faces LIV and Calvert-Lewin (LEE) is away at AVL. The
published GW18 fixture is **HUL v LEE**.

Cause: `run_live_project.py` builds the decide-week row `syn` as a copy of
week `last` and the blanking loop clears the STAT columns only. `opponents`
rides along untouched.

**The model is NOT affected, and this was proved rather than argued.** The
opponent-strength features are built in `features.py` from `tf_ext`, which
comes from the published fixture list. For all 20 teams the GW18
`opp_conceded_r5` matches the REAL GW18 opponent — **20/20** — and in **16 of
the 20 the real and stale values differ**, so the test discriminates rather
than passing vacuously. `is_home` matches too.

**Cosmetic, and that is what makes it expensive.** It consumed roughly twenty
minutes of a live deadline window to prove that a forecast was not built on
the wrong fixtures, at a point where the alternative conclusion would have
invalidated the whole run.

### Fixed

The real site is `project.project`, which already recomputes `is_home` and
`fixtures` for the target week and simply missed these two -- so one edit
corrects ALL four projected weeks, not only the decide week. `run_live_project`
is fixed too, because the `to_gw == from_gw` shortcut can return `base`
directly and never reach the recompute, and it now carries each fixture's
`kickoff` so the label can be set rather than blanked.

9 tests (`fpl2/tests/test_fixture_labels.py`), no model fitted: `project` only
needs an object with `.predict`, so a stub exercises the label logic in under
a second. The synthetic fixture SWAPS both pairings between the two weeks so a
stale frame is detectable on every team rather than on some of them -- and a
test asserts that swap, because without it the rest of the file is vacuous.

Three negative controls, all failed correctly:

| control | result |
|---|---|
| remove the `opponents` recompute | 2 failed -- *"gw3 was labelled with gw2's fixtures"*, M42 verbatim |
| remove the `kickoff_first` recompute | 1 failed |
| remove the `.notna().any()` guard | 1 failed |

The third control exists because that guard was initially UNTESTED: the only
case covering it had no `kickoff` column at all, which the FIRST guard catches,
so the second was never exercised. R113 -- a branch only wrong under a
condition the fixture has not met is untested, not correct. The missing case is
the one the live run actually produces: `tf_ext` concatenates played rows
carrying no kickoff onto future rows that do, so the column exists and half of
it is NaN.

**DECLARED GAP: the `run_live_project` half is not unit-tested.** It sits
inside `main()` behind API calls and a panel rebuild, exactly as O91's producer
side did. The archive on disk was deliberately NOT regenerated either --
re-running the producer would have overwritten the GW18 forecast the user had
already decided on. That half is verified by reading, not by executing.

**R119: a descriptive column that no longer means what its name says is a trap
even when nothing reads it. It costs nothing until someone trusts it, and then
it costs the credibility of the whole artefact.** Same family as R95 —
`exists()` is not a validity check — one level down, at the column.

---

## M43 — defensive-contribution points are predicted at exactly zero, cause not traced

In the live GW18 projection `pred_defensive_return_prob` is identically zero:
min 0.0000, max 0.0000, nonzero count 0, over 691 rows. The model assigns zero
value to a real FPL scoring category.

`rates.py` has the machinery. `fit_defensive_within_season` (L376) fits on
earlier gameweeks of the same season; `predict` seeds the column to 0.0 (L412)
before filling it. The all-zero output means the fit returned early
(`dd.empty or dd["y_defensive_return"].sum() == 0`, L388) or the per-position
guard rejected every bucket (`nunique() < 2 or len(sub) < 200`, L392).

**WHICH branch has NOT been established and no cause is claimed here.**

Context already in the ledger: `defensive_contribution` is recorded as 0.00
before 2025-26, so three of five training seasons teach the model it is always
zero; and only 2 of the top 10 defenders average 10+ DC, so "DC is not what is
scoring them". The cost may well be small.

**It is NOT measured, so this is not yet a defect.** Next step: trace the
branch, then price it as S70 priced a frozen Understat — refit with and
without over the holdout seasons, with an MDE attached. Until then it is an
observation with an unknown sign.

---

## O92 — the planner now says what it could already see

Four display changes. No objective is touched, and that is deliberate: the
optimiser maximises `sum(xp)`, expectation is linear, and **the optimiser is
not wrong to ignore covariance** (S64). S64's verdict is CONFIRMED MECHANISM,
MARGINAL EFFECT at 0.62 sd; S64 also showed its own one-week recommendation
flipped sign once the horizon was made honest (R55); and O84 found no evidence
the horizon objective beats the simpler per-player one. Three reasons not to
optimise this, and one reason to print it.

| change | what it says |
|---|---|
| the club cap is counted on the **XI** | the squad count stays one line down, weaker. Under bench boost the SQUAD is the right set, because all fifteen score |
| **shared clean sheet** named | two held players at one club paid by ONE event -- S64's largest cell, +3.319, 11/11 seasons |
| **`starts`** in section D | the incoming player does not make THIS week's XI (S79) |
| **`gain_nc`** in section B | the same move valued with no chip, when a re-scoring chip is in force (R120) |

The first was raised by the user: "si en mi XI titular no estan los 3, la
regla no deberia aplicarse." Structurally right -- R66 guards VARIANCE and a
benched player contributes none. It did NOT change the GW18 decision, because
all three Leeds players would have STARTED and the +0.38 gain existed BECAUSE
Muharemovic started, so the gain and the exemption were the same fact.

### What the live diff showed

Suite 525 -> **559**. `plan_gw` run before and after on live GW18 data, both
arms: **every xp, gain, hz_gain and rank byte-identical**, only new lines. The
`starts` column found exactly the row S79 predicted:

    Verbruggen  Tzolakis   gw_rank 548   gw_gain +0.00   hz_gain +2.85   NO

`gain_nc` equals `gain` on every GW18 row, and that is the correct reading:
triple captain multiplies only Haaland, who is in no candidate, so no transfer
changes value under it. The column earns its place under bench boost, where
157 of 360 positive moves bench the incoming player.

### Two negative controls that did NOT fail, and what they cost

**NC-e passed with all fourteen tests green.** Reverting the XI count to the
squad count changed nothing any test could see, because the block lived inside
`main()`. Extracted to `concentration_lines(squad, xi, chip, cap)` and
re-controlled: 2 failures. Same shape and same remedy as O90's `bank_aft`, and
the SIXTH vacuous control caught on this project. The fixture had to be built
so the XI and the squad DISAGREE -- two Leeds in the eleven, a third on the
bench -- and a test asserts that disagreement, or every other assertion would
pass on either set.

**NC-g passed because the control was broken, not the test.** The mutation
`[] or cc.shared_clean_sheet(...)` evaluates to the original call. R112 says a
negative control must prove it changed the CODE; this one proved it changed the
TEXT. Redone as `[] and ...`: 2 failures.

### A defect no test could catch, and the live diff did

The first version of O92 computed `gain_nc` for all 2,003 candidates and never
added it to the printed column list. The value was collected and dropped. No
test failed, because the column list was a literal inside `main()`. Nothing was
wrong except that the user would never see the number.

Extracted to `transfer_columns(has_penalty, has_gain_nc, targets)`, 6 tests,
three controls -- never adding it, appending it at the end instead of beside
`gain`, showing it with no chip -- 2, 2 and 3 failures.

**R121: a value computed and not printed is indistinguishable, from outside,
from a value never computed. The before/after diff of a real run is the only
check that sees it, and it belongs in the procedure BESIDE the test suite, not
after it.** R111 said the caveat belongs beside the number; this is the same
rule failing one step earlier -- the number never reached the page at all.

### Sequencing

Landed AFTER the GW18 deadline decisions were made, not between the forecast
and the deadline. M38 is explicit that "a decision tool that silently changes
its advice is worse than one that cannot express a preference", and the
byte-identical diff above is what makes that claim checkable rather than
asserted.

---

## S80 — GW18 decisions priced against what happened (PROVISIONAL)

**This entry is NOT the GW18 scoring run, and must not be read as one.**
Measured 2026-12-31 at 10:37 UTC. All ten GW18 fixtures read
`finished=True, finished_provisional=True`, but the EVENT reads
`finished=False, data_checked=False`, and `run_gw_review.py` refuses it with
its own words: *"not final, refusing to score it. Bonus and the last fixtures
are still outstanding."* That refusal is correct and was not worked around.
The population scoring -- spearman, MAE, the cohort split, the deciles --
belongs in a later entry produced by that script once the event closes.

What is recorded here is narrower and survives a small bonus correction: the
four DECISIONS taken for GW18 and what the alternatives on the table actually
returned.

### Provenance

| | |
|---|---|
| forecast | `data/cache/proj_archive/fpl2_live_proj_gw18.pkl` (written 2026-12-29, information through GW17) |
| outcomes | `/api/event/18/live/`, `/api/entry/<id>/event/18/picks/`, `/api/bootstrap-static/` |
| refitted | nothing |
| produced by | a scratchpad script, NOT a committed one -- **a declared R91 gap**, see "What this entry does not have" |

### Headline

77 points. Provisional gameweek average 56, so +21 -- and R115 says the
provisional average flatters by 3-5 points, so +21 is the ceiling of that
margin, not the floor. Overall rank 4,509,652 -> 3,717,547. Bench 9. Two
transfers, no hit. Chip played: triple captain.

### The squad, forecast against outcome

| player | xp | actual | err |
|---|---:|---:|---:|
| Wirtz | 2.85 | **16** | +13.15 |
| Rogers | 3.91 | **16** | +12.09 |
| Barnes | 3.62 | **15** | +11.38 |
| Thiaw | 2.94 | 5 | +2.06 |
| Trafford | 4.08 | 6 | +1.92 |
| Calvert-Lewin | 4.35 | 6 | +1.65 |
| Odegaard | 3.84 | 4 | +0.16 |
| De Cuyper | 2.51 | 2 | -0.51 |
| N.Jackson | 4.10 | 2 | -2.10 |
| Haaland (x3) | 5.67 | 2 | -3.67 |
| Ajayi | 3.08 | **-1** | -4.08 |

XI with no chip: 40.96 xp against 73 actual. Bench: 9.76 xp against 9 actual
-- the only part of the week the forecast got right.

### The four decisions, priced through the planner's OWN selection rule

This is the part that was got wrong first time and is stated carefully here.
A counterfactual is not "what did the player I rejected score"; it is "what
would the squad I would have held have SCORED, after the selection rule that
would actually have run chose its XI". Those are different numbers.

| decision | counterfactual that would have run | realised |
|---|---|---:|
| Barry -> Calvert-Lewin | Barry 1, both start | **+5** |
| Truffert -> Ajayi | Ajayi -1 vs **Mfuni 0** | **-1** |
| started Wirtz over the planner's Neto | planner XI 60 vs held XI 73 | **+13** |
| triple captain on Haaland | Haaland 2, so the chip doubled 2 | **+4** (expected +5.67) |

**Why the Truffert line is -1 and not -5.** Truffert did not play (suspended,
0 minutes). The tempting arithmetic is "the XI would have started N.Williams,
who scored 4, so Ajayi cost 5". It would not have. `plan_gw.adjust` scales xp
by chance of playing, which puts suspended Truffert at 0.00 and benches him;
the third starting defender is then the highest remaining xp, which is
**Mfuni at 1.94**, not N.Williams at 1.36. Mfuni scored 0. N.Williams'
4 points were only reachable by a bench ordering nothing would have produced
ex ante.

**The planner, obeyed exactly, scores 64 this week** (XI 60, plus 2 for the
tripled captain). The squad as held scored 77. **The two human overrides --
starting Wirtz, and the second transfer -- are worth +13 net**, essentially
all of it Wirtz.

### R66 cost 7 realised points, and this is the SECOND such observation

S78 priced four options for the second transfer. Option D, Truffert ->
Muharemovic (LEE), was the highest-xp option on the board (+0.38 over the
chosen one) and was rejected under R66's max-2-per-club preference, because
the squad already held Trafford and Calvert-Lewin.

| | xp | actual |
|---|---:|---:|
| Muharemovic (LEE) -- rejected under R66 | 3.478 | **6** |
| Ajayi (HUL) -- chosen | 3.081 | **-1** |

**7 points forgone.** M38 records the rule costing -6 realised points when it
was restored over GW12-15. That is now **two observations, both negative,
totalling -13**.

**This does not demote R66 and must not be read as doing so.** Two draws is
not a measurement; R1's season-total noise floor is 150 and a single-season
floor is 112-125, so -13 is not distinguishable from nothing. S78 also
measured the mechanism the rule is actually buying, and it was real: option D
carried squad covariance +12.06, of which **+6.64 came from the single
Trafford/Muharemovic pair** -- two Leeds defenders paid by one clean sheet,
S64's largest same-team term. Leeds kept that clean sheet. The rule paid a
variance premium and the variance landed on the favourable side; we were on
the other side of the trade twice.

What this entry claims is only the bookkeeping: **the premium is being paid
in realised points, it has now been charged twice, and nothing yet prices the
protection it buys over a season.** That measurement does not exist and is
named as open below.

### The Ajayi draw

S78 chose Ajayi over Kayode and Muharemovic partly because it carried the
lowest squad sd of the four options (11.48 against 11.68) with xp within 0.02
of the best. HUL lost 0-5; Ajayi took a yellow and -16 bps for -1 point.

**This is one draw and it is not evidence the hedge was wrong.** It is
recorded because R54 asks for sizes, and because the opposite reading -- "the
variance argument failed" -- is the one a reader will reach for. The variance
argument makes no claim about a single week. What would refute it is a
measured distribution, not this.

### Wirtz: the forecast knew why it was wrong

Wirtz was forecast at 2.85 and benched by the planner. He played 90 and
scored 16. The cause is visible in the features and was visible before the
deadline: a 19-minute substitute appearance in GW17 -- his only one in 17
matches -- dragged `minutes_r3` to 66.3 and `starts_r3` to 0.667, giving
p_start 0.712 and 56.5 expected minutes. Per-90 rates were unchanged and
matched Rogers almost exactly (xg .183/.176, xa .199/.167, bonus .413/.407).
The API carried status `a`, chance 100, no news.

**A single short appearance moving a three-week window is a known and
intended property of the rolling features, not a defect**, and this entry
does not propose changing it. It is logged because it is the second live week
where the gap between "the model's minutes prior" and "a human reading the
team news" was the largest single decision of the week, and because if it
recurs it becomes a measurable question rather than an anecdote.

### R122

**R122: a counterfactual must be priced through the selection rule that would
actually have run, not through the raw forecast. The alternative squad does
not score its best eleven in hindsight; it scores the eleven its own
objective would have picked.** The first version of this review valued the
rejected Truffert branch at -5 by silently assuming an XI nothing would have
chosen. R55 says price a held decision over the horizon it is held for; R122
is the same error on the other axis -- the right horizon, the wrong chooser.

### What this entry does not have

- **The population scoring.** Pending `data_checked`. `run_gw_review.py` is
  the instrument and it refused; it has not been run on GW18.
- **A committed script.** The counterfactuals above were computed in the
  scratchpad. That is an R91 gap, stated rather than hidden: the inputs are
  named above and the arithmetic is four subtractions, but no repository code
  reproduces this table. If these counterfactuals are wanted every week, they
  need a script and tests like every other instrument here.
- **Provisional points.** Bonus is applied but the event is not
  `data_checked`. Every integer in this entry can still move. It must be
  re-verified against the final live endpoint before anything downstream
  leans on it.
- **A season-level price for R66.** Still unmeasured. S78 priced one week on
  both axes; nobody has run the rule forward over a holdout to see what the
  variance reduction is worth against what it costs in expectation. Until
  that exists, the realised tally here is bookkeeping, not evidence.

---

## S81 — GW18 scored by the instrument; S80's integers did not move

Measured 2026-12-31 at roughly 12:10 UTC, when GW18 finally reached
`data_checked=True`. This is the entry S80 said was missing, produced by
`run_gw_review.py` as that entry promised, refitting nothing. The forecast is
`data/cache/proj_archive/fpl2_live_proj_gw18.pkl`, written 2026-12-29T14:04:34Z
with information through GW17 -- genuinely ex-ante, archived before the
deadline by O76's per-week archive.

### Four live weeks, and the ranking still has not broken

| | GW15 (S76) | GW16 (S77) | GW17 (S77) | **GW18** |
|---|---:|---:|---:|---:|
| players with a fixture | 679 | 683 | 686 | **691** |
| sum xp | 761.2 | 785.4 | 752.9 | **750.4** |
| sum actual | 924.0 | 921.0 | 921.0 | **950.0** |
| ratio | 0.824 | 0.853 | 0.817 | **0.790** |
| **spearman** | **0.6793** | **0.7269** | **0.7213** | **0.6761** |
| MAE | 1.150 | 1.073 | 1.032 | **1.125** |
| RMSE | 2.264 | 2.134 | 2.044 | **2.266** |
| minutes spearman | 0.7802 | 0.7875 | 0.7692 | **0.7539** |
| predicted starters / actual 60+ | 204/206 | 203/204 | 201/208 | **198/210** |

GW18's spearman sits INSIDE the holdout band of 0.661-0.709, where GW15 also
sat; GW16 and GW17 sat above it. S77's caveat is repeated here unchanged and
is the important part: the band is the spread of a SEASON-level holdout
spearman, a single gameweek is a different statistic with a different sampling
distribution, and reading one week against that band borrows a threshold
across statistics (R27). The honest reading remains the weak one -- **four
live weeks have produced nothing that looks like a broken ranking.**

GW18 is the WEAKEST of the four on every line: lowest ratio, lowest spearman,
highest RMSE, and the widest miss on starters (198 predicted against 210). It
is still in band. Nothing here is a trend; four points is four points.

### The level gap is appearance mass, for the fourth time (R102)

| cohort | n | sum xp | actual | ratio |
|---|---:|---:|---:|---:|
| played 60+ | 210 | 484.9 | 827 | 0.586 |
| played 1-59 | 97 | 129.5 | 123 | 1.053 |
| **did not play** | **384** | **135.9** | **0** | -- |

384 players carried 135.9 points of appearance probability and returned
nothing. The 0.790 ratio is that, not an 18% under-prediction.

### Deciles

Monotone from decile 5 to decile 10 (0.40->0.68, 0.87->1.43, 1.38->1.64,
1.97->2.22, 2.64->3.06, 3.43->4.52). Two inversions, at deciles 2 and 4,
where predicted xp is 0.02 and 0.11 -- noise at that level, and not the
rotation-risk band where S76 and S77 found the real under-prediction.

### S80 IS RE-VERIFIED AND NOTHING MOVED

S80 was written against provisional points and carried an explicit obligation
to re-check. Every integer in it survives the final data unchanged: 77 points,
XI 40.96 xp against 73 actual, squad15 50.72 against 82, and every individual
error in its squad table. The four decision prices (+5, -1, +13, +4) stand,
and so does R66's -7. **S80 does not need amending; it needs this entry beside
it.**

### R115 DID NOT BITE THIS WEEK, and that is worth recording

R115 says the provisional gameweek average flatters by 3-5 points. On the
strength of it I told the user that GW18's +21 margin over the average was a
ceiling. **The provisional average was 56 and the final average is 56.** The
margin was real.

One observation does not refute R115 -- it was itself drawn from a small
number of weeks -- but a rule that has been used to discount a live number
should be checked whenever the chance arises, and this is the check. It
failed. R115 should be treated as "sometimes, by an amount nobody has sized"
until someone measures it over the season, which nobody has.

### A STATISTIC I REPORTED THAT WAS NOT COMPARABLE TO ANYTHING

Before the instrument would run, I computed calibration by hand in the
scratchpad and reported MAE 2.089, Pearson 0.299 and spearman 0.329. Those
were computed over the 307 players who APPEARED. The instrument computes over
all 691 with a fixture and reports MAE 1.125 and spearman 0.6761.

Neither arithmetic is wrong. The error was presenting a cohort-conditioned
statistic as calibration and implicitly inviting comparison with a holdout
band computed on a different population -- R27 again, committed by me within
hours of quoting it. The instrument exists precisely so that the population is
not a free choice made fresh each week.

### Where the top end landed

The model's top 15 by xp returned 78 against 62.4 predicted. Its number one,
Haaland, scored 2 on 5.67 xp -- under a triple captain (S80). Of the ten
highest actual scorers, the model ranked them 11, 82, 6, 72, 20, 42, 99, 323,
30 and 66. **Wirtz at rank 82 scoring 16 is the GW18 decision from S80, and it
is the second-worst-ranked of the ten.** Stach at rank 323 scored 14 in 29
minutes; nothing in this model is meant to catch that.

Perfect hindsight from the held 15 was 111 points. The script prints its own
caveat and it is repeated here: hindsight has NO null attached, it is not a
verdict on the decisions, and this project does not have the shuffle control
that would make it one.

---

## O93 — the free-hit squad is built by an objective that pays for a bench it cannot score

Observed 2026-12-31 while building the GW19 free-hit squad. **No code was
changed and none is proposed here.** This records a size and a gap.

### What was observed

`build_wildcard_now.py` calls `optimise.optimise_squad(pool, "xp",
budget=budget)` and does not pass `bench_weight`, so it takes the default of
1.0. The default's own docstring calls it "wrong but kept":

> FPL scores eleven players, not fifteen. Maximising over fifteen makes the
> optimiser pay full price for bench points it can never score.

That is kept deliberately, so every result recorded before 2026-10-22 keeps
its meaning, and it is the right call for a ledger. But under a **free hit**
the argument against it is stronger than under a wildcard: the squad is
discarded after one week, so the bench has only its autosub value and no
tenure value at all. The GW19 squad it produced spends **£18.8m on four bench
players worth 13.4 xp that cannot score.**

### The size, measured

GW19 projection, budget £102.3m, 484 available players. XI + captain:

| club cap | w=1.0 | w=0.5 | w=0.25 | w=0.0 |
|---|---:|---:|---:|---:|
| max 3 | 50.35 | 50.35 | 50.75 | 50.85 |
| **max 2 (R66)** | **50.18** | **50.18** | **50.46** | **50.76** |

So lowering the weight is worth **+0.28 at w=0.25 and +0.58 at w=0.0**, and
w=0.5 changes nothing at all. Bench cost falls from £18.8m to £15.5m and bench
xp from 13.36 to 2.45 at w=0.0 -- which is the all-cheap bench the docstring
warns is an overcorrection, because autosubs are real.

**It bites harder as the budget tightens.** The API reports purchase prices,
and a free hit spends at SELLING price, so the real budget is roughly £1m
lower across a squad. Re-run at lower budgets, cap 2:

| budget | w=1.0 | w=0.25 |
|---|---:|---:|
| £102.3m | 50.18 | 50.46 |
| £101.8m | 50.16 | 50.43 |
| £101.3m | 50.16 | 50.16 |
| £100.8m | **49.58** | **50.16** |

At £100.8m the default objective gives up 0.58 xp that a lower weight keeps.
Slack hides the defect; a tight budget exposes it.

### WHY THIS IS NOT BEING ACTED ON

The project has already measured this knob and found nothing:

- **F25 refuted**, -13.9 to -21.8, all arms straddling zero.
- **O37's dense sweep**: 16 values of `bench_weight` across 3 holdout seasons
  produced no curve. "`bench_weight` is therefore NOT optimisable."
- **S27's "338-point swing" was retired** as fork variance.

Against that, +0.28 xp on one squad in one week is nothing. R1's noise floor
is 150 points a season. Changing a default on this evidence would be exactly
the mistake the ledger exists to prevent.

### THE GAP, STATED PLAINLY

**Every one of those measurements is a SEASON-level simulation of squad
building, where the bench is held for many weeks and autosubs accumulate. None
of them is a one-week disposable squad.** A free-hit bench is held for 90
minutes of autosub exposure and then deleted. That the knob is flat over a
season says nothing about whether it is flat in this case, and nobody has
measured it.

What would settle it is not a sweep. It is the same shape as S70: price the
two objectives over the holdout seasons **restricted to one-week disposable
squads**, with an MDE attached, and see whether the difference clears it.
Until then this is an observation with a size, not a finding.

### R123

**R123: a parameter measured as flat under one objective has not been measured
under a different one. "Not optimisable" is a statement about the experiment
that produced it, not about the parameter.** F25 and O37 both swept
`bench_weight` for a KEPT squad; the free-hit case changes what the bench is
for, and inherits neither their null nor their MDE. This is R27 one level up:
R27 forbids borrowing a threshold across statistics, R123 forbids borrowing a
null across objectives.

### What this entry does not have

- No code change, so no test and no negative control. There is nothing to
  control: the squads above were produced by calling the shipped
  `optimise_squad` with different arguments from a scratchpad script, and the
  repository is untouched.
- No measurement of the one-week case, which is the whole question.
- The GW19 free-hit squad actually recommended to the user was the **shipped
  w=1.0, cap 2** squad at 50.18, not any variant above. Recommending a
  configuration on the strength of an unmeasured +0.28 would have been the
  error this entry is about.

---

---

# Appendix — script index

| Script | Answers |
|---|---|
| `baseline_showdown.py` | Does model xP beat dumb heuristics end-to-end? (S1) |
| `squad_drag.py` | What does a weak opening squad cost? (W8 — construct is flawed) |
| `horizon_sweep.py` / `_clean.py` | How far ahead should decisions look? (F10, M1 — both leak) |
| `price_wildcard.py` / `_horizon.py` | What is a wildcard worth? |
| `training_window_sweep.py` | Best training window X and feature windows (F4) |
| `understat_features.py` | Does PPDA/np-xG team context help? (F6) |
| `per_position_models.py` | Pooled vs per-position models (F7) |
| `selection_experiments.py` | Fixture cap, captain rules (F8, F9) |
| `validate_on_real_folds.py` | Candidate layers on the notebook's own cached folds |
| `validate_chip_timing.py` | Chip policy vs random (S4) |
| `team_value_model.py` | Price prediction and value-aware play (S5, F3) |
| `bonus_model.py` | Rank-based bonus (F2) |
| `deadline_check.py` | Pre-deadline re-run, diff and availability check |
| `make_charts.py` | Diagnostic charts |
| `fpl2/run_g9.py` | Do manual Championship priors fix the new-to-PL blind spot? (F16, G9) |
| `fpl2/run_g9_detail.py` | Matched vs unmatched split — is the effect diluted? (S9) |
| `fpl2/run_g9_xi.py` | Decision metric: unconstrained best-legal-XI points (F16, instrument 1) |
| `fpl2/run_g9_sim.py` | Decision metric: budget-constrained squad + SHUFFLED negative control (F16, instrument 2, R26) |
| `fpl2/fpl2/external.py::load_manual` | Reads hand-exported FBref tables from `data/external_manual/` |
| `fpl2/fpl2/simple.py` | The no-training tier model (S10, G10) |
| `fpl2/fpl2/chips.py` | SHIPPED chip policy: rolling 4-gameweek horizon (S25, M17, M18) |
| `fpl2/run_chips.py` | What chips are worth; calendar vs hindsight (S23) |
| `fpl2/run_chip_policy.py` | Secretary-rule timing (F21, F22) |
| `fpl2/run_chip3.py` | Four timing policies compared (S24, withdrawn by M17) |
| `fpl2/run_chip_honest.py` | Timing without future fixture knowledge (S25) |
| `fpl2/run_s1_check.py` | Does S1 reproduce? Simulator handicap (S22) |
| `fpl2/run_template.py` | Most-owned XI as a stand-in for the average |
| `fpl2/run_minutes_fix.py` | Minutes recency blend vs legacy vs average (F20) |
| `fpl2/run_o28.py` | Decision-conditioned gate for the minutes fix (O29) |
| `fpl2/diag_minutes_coldstart.py` | Minutes over-shrinkage by start rate (S19) |
| `fpl2/diag_bruno.py` | Why Bruno outranks Haaland (S20) |
| `fpl2/run_simple_gate.py` | Simple model vs legacy on the unmodified G1 gate |
| `fpl2/run_decompose.py` | Where legacy's ~300 pts come from: opening squad vs rest (S11) |
| `fpl2/run_opening.py` | Opening-squad horizon sweep + hindsight bound |
| `fpl2/run_shrink_sweep.py` | Empirical-Bayes shrinkage dose-response (O15) |
| `fpl2/run_captain_floor.py` | Noise floor for ARMBAND points (R27) |
| `fpl2/run_captain_rules.py` | 13 captain arms, disagreement rates, paired inference (F18) |
| `fpl2/run_captain_control.py` | Shuffled-ceiling negative control (R26) |
| `fpl2/run_captain_squad.py` | Captain rule inside a budget-constrained squad |
| `fpl2/run_ceiling_gate.py` | Ceiling features A/B + G1 (F17) |
| `fpl2/run_ceiling_minperiods.py` | min_periods robustness for the ceiling signal |
| `fpl2/run_conflict.py` | Does holding both sides of a fixture cost anything? (S64/O61) |
| `fpl2/pull_understat.py` | Re-scrape Understat; distinguishes an outage from a scraper bug (M32) |
| `fpl2/run_freehit.py` | When is a free hit worth playing? Is BLANK_WEIGHT inert? (S65/M35) |
| `fpl2/run_freehit_policy.py` | Does a convex free-hit penalty win points? (S66) |
| `fpl2/pull_managers.py` | Scrape every PL managerial spell (S67/O60) |
| `fpl2/run_managers.py` | Do managers carry an attacking signature? Placebo-controlled (S67) |
| `fpl2/run_mgr_signal.py` | Does manager identity predict beyond the club? Shuffle-controlled (S68) |
| `fpl2/run_form_blend.py` | Should form be over-weighted? Dose-response, 8 seasons (S69) |
| `fpl2/run_us_stale.py` | What does a stale Understat cost? Freeze-and-forecast (S70) |
| `fpl2/run_stale_mask.py` | Is masking a drifting feature better than letting it drift? (S71/M39) |
| `fpl2/run_xi_signal.py` | Does the XI/bench split carry signal? Shuffle-controlled, 8 seasons (S72) |
| `fpl2/run_xi_decomp.py` | How much of S72 was the XI and how much the armband? (S73, O63) |
| `fpl2/run_2425.py` | Does removing Salah restore XI selection in 2024-25? (S74, S74b) |
| `fpl2/run_formation.py` | Formation vs selection: what actually breaks 2024-25 (S75, M40) |
| `fpl2/run_gw_review.py` | Score a finished gameweek's live forecast against what happened (S76, R102); chip-aware from O87 |
| `fpl2/run_regret_bench.py` | Where does a 15-gameweek regret stretch sit in the 8-season null? (O79, R106) |
| `fpl2/run_mde_audit.py` | Is the MDE constant right, and what changes if not? (O80, R107) |
| `fpl2/run_tiebreak.py` | How often does the greedy face an exact tie, and what is breaking it worth? (O83, R109) |
| `fpl2/run_xi_policy.py` | Does the planner's XI+captain gain beat the simulator's per-player one? (O84, R110) |
| `fpl2/run_g3.py` | G3 unfrozen: does winsorising the per-90 training targets pass its gate? (O86) |
| `fpl2/run_g3_null.py` | Is G3's gate movement about the tail, or about perturbing targets at all? (O86, R112) |
| `fpl2/tests/test_chip_review.py` | Does the reviewer score a week under the chip that was played? (O87, R113, R114) |
| `fpl2/tests/test_horizon_candidates.py` | Does section D score EVERY legal transfer over the horizon, and stop where the forecast stops? (O88, R113, R116) |
| `fpl2/tests/test_chip_objective.py` | Does the planner price the week under the chip that will be played? (O89, R111) |
| `fpl2/tests/test_cash.py` | Does the planner say what the bank holds after the move, and what that forecloses? (O90, R111, R112) |
| `fpl2/tests/test_chip_handoff.py` | Does the chip policy's decision reach the planner as an artefact, keyed by its week? (O91, O76, R95) |
| `fpl2/tests/test_fixture_labels.py` | Does a projected week carry ITS OWN opponents and kickoff, not the decide week's? (M42, R119) |
| `fpl2/tests/test_o92_output.py` | Does the planner report XI concentration, the shared clean sheet, and transfers whose incoming player does not start? (O92, S79, R120) |
