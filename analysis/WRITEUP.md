# Bend Score: the turn the stopwatch doesn't time

*Which movement at the Combine shows up on Sundays? For receivers, tight ends and defensive backs, it is how hard they turn at speed.*

## The problem

A receiver breaking on a dagger route and a corner matching that break need the same thing: to turn hard without losing speed. Scouts call it bend. The Combine does not time it directly. The short shuttle and 3-cone come closest, but they time quick changes of direction in a small space, and 63% of the receivers, tight ends and defensive backs in this dataset have neither time.

All 271 of them ran position drills, though, and those drills are tracked ten times a second. We asked whether the drills contain a reading of bend, and whether it shows up in NFL games.

**Our answer: yes, modestly.** Players who turn harder in drills also tend to turn harder in games. The score describes how a player moves. It does not predict yards or separation, and we show that too.

## What we measured

When a player runs a curve, he accelerates sideways. The faster he runs and the tighter he turns, the larger that number. We calculate it at every tenth of a second from speed and direction, and keep each attempt's 95th percentile: a near-peak value that one bad frame cannot set.

![Figure 1](figures/final/fig1_what_it_measures.png)
*Figure 1. A high and a low Bend Score. We chose two players whose drills and games match; Figure 5 shows those who do not. Each NFL play is the player's median in route by peak turning, among routes of at least 2.5 seconds. "Peak" is the 95th percentile within the route.*

**In drills.** We use only drills with real turning (at least 60 degrees in total). Each attempt is compared with players at the same position, in the same drill and the same year, then averaged across drills. The result is the **Bend Score**, a percentile within position.

**In games.** We apply the same formula to regular-season routes and coverage snaps, from the snap until the ball arrives or the play ends. A slant demands more turning than a go route, so we subtract what a model expects for the situation: route, alignment, coverage, down and distance. What remains is the player's own tendency.

This gives 158 players from the 2023 to 2025 classes with at least 80 measured snaps: 65 receivers, 22 tight ends and 71 defensive backs.

## What we found

![Figure 2](figures/final/fig2_drill_to_game.png)
*Figure 2. Drill rank against NFL rank, by position.*

The correlation between drill and game cornering is **0.32 (95% interval 0.15 to 0.47)**, adjusted for size, position and draft class. It appears at all three positions. The 40-yard dash and the NGS athleticism score show no link with in-game cornering.

This was not our only test. We compared ten movements between drills and games, for skill players and for linemen: 20 tests. Two survived a strict correction for that many attempts: cornering, and top speed in the 40, which the stopwatch already captures almost as well. Nothing clearly carried over for linemen. A cautious model that fits all the tests together, and pulls lucky results toward zero, puts cornering at **0.24 (0.06 to 0.39)**. We consider that the safer estimate.

**It is a different skill from the shuttle.** The two barely agree (0.13, 91 players), while the shuttle and 3-cone agree strongly with each other (0.64). Yet both relate to in-game cornering: among the 58 measured players with a shuttle time, the shuttle scores 0.31 and the Bend Score 0.32, and it keeps that link once shuttle time is accounted for.

### Does it work on players it has not seen?

We held out one draft class at a time, trained on the other two, and predicted each player's NFL cornering percentile.

| Outcome (players) | Draft slot, size and official tests | Same, plus Bend Score | Gain (95% interval) |
|---|---|---|---|
| In-game cornering, all (158) | 0.00 | 0.07 | +0.07 (0.001 to 0.14) |
| In-game cornering, WR and TE only (87) | -0.01 | 0.06 | +0.07 (-0.03 to 0.16) |
| Year-1 snaps (271) | 0.46 | 0.47 | +0.01 (-0.01 to 0.02) |
| Yards per route, WR and TE (88) | -0.06 | -0.07 | -0.01 (-0.07 to 0.05) |
| Separation, WR and TE (86) | 0.12 | 0.09 | -0.03 (-0.07 to 0.01) |

*Table 1. Share of variation explained on held-out classes (R²). Zero means no better than guessing the average. The second row is the first row's model, scored on receivers and tight ends.*

What a team already has explains none of the difference in NFL cornering. The Bend Score adds about 7%. The gain is positive in all three held-out classes, but treat it as borderline: the interval barely clears zero here and included zero under other library versions. We also designed the score after exploring all three classes, so the 2026 class will be the first clean test.

### Where it is weak

![Figure 3](figures/final/fig3_robustness.png)
*Figure 3. The same link under different cuts of the data.*

- **The 2025 class is unclear:** 0.19 overall, and -0.05 for its 22 receivers and tight ends.
- **Regulars show a weaker link:** 0.18 with 300 or more measured snaps. It looks stronger for receivers and tight ends (0.34) than for defensive backs (0.07), but that gap could be chance.
- **Players are missing:** 113 of the 271 had too few measured snaps, and 45% of those went undrafted. Reweighting for them gives 0.39, but no method fully recovers players we never saw.

Our measurement choices matter little. Across four smoothing settings and three percentiles, the link stays between 0.32 and 0.34.

## What it means in football terms

**The physical difference is small.** A clearly better Bend Score (one standard deviation) goes with about 0.05 yd/s² more sideways acceleration in games, on a typical level of 4.0. That is roughly 1%: invisible on one play, a tendency across hundreds.

**It is not a production score.** We tested whether drill cornering predicts yards per route or target rate, with the pass mark fixed before the final test but after an early look at the data. Both missed it. The yards-per-route link also fell from 0.30 to 0.18 when we removed one player, Puka Nacua.

## How a team would use it

**The proposed decision:** which receivers and tight ends get a second film review before the draft. **Who:** the area scout and the position coach. **When:** between the Combine and final board meetings.

Rather than a precise ranking, scouts get three bands, cut on all 149 receivers and tight ends as they would be before a draft.

![Figure 4](figures/final/fig4_bands.png)
*Figure 4. What each band went on to do, among players with enough NFL snaps.*

From low to high, 4%, 21% and 48% reached the top quarter of NFL cornering at their position. These are the players we used to find the link, so expect smaller gaps in a new class. A few players sit close to the cutoff, so the percentages also move with technical choices: across the setups we tried, the high band ranged from 42% to 48% and the low band from 4% to 8%. When we cut the bands within each class, the gap between middle and high shrinks (33% and 42%) and vanished in one setup. We also estimate that about 3 in 10 high-band players do not truly belong in the top third.

The rule we propose: **when the band disagrees with the scout's written grade on bend, watch the film again.** A band never changes a grade alone. A big receiver who wins with strength and hands may score low and still be a starter. We have no scout grades, so we cannot say how many reviews would pay off. A team could find out by running the flag silently for one draft.

![Figure 5](figures/final/fig5_hits_misses.png)
*Figure 5. The ten highest and six lowest receivers.*

Figure 5 shows why a band is a prompt and not a verdict. Nacua, the 177th pick, had the highest score and turns like it in the NFL. Ricky Pearsall is another hit. But Jaylin Noel and Jack Bech scored high and, so far, sit in the bottom half of NFL cornering, while A.T. Perry scored low and sits just above the middle.

We would not publish individual scores for defensive backs. Their drills agree poorly with each other (reliability 0.34, against 0.65 for receivers and 0.54 for tight ends).

### What about week to week?

A Combine score never changes during the season, so on its own it is a seasonal tool. In-game bend, though, can be recalculated after every game. We asked whether the two work better together: once a rookie has played, does his Bend Score still improve the forecast of his later cornering?

**It missed our pass mark.** Across a rookie's first four games it added 3 points of explained variation (-4 to 10), and nothing in the 2023 class.

![Figure 6](figures/final/fig6_weekly.png)
*Figure 6. A secondary comparison, not the test that failed: each source alone, forecasting the rest of a rookie season for 140 players on held-out classes.*

What we learned is when to let go of the Combine. After four games, a rookie's own tracking explains 18% of his later cornering (4 to 31%); the Bend Score explains 2%. (Table 1 uses different players, games and models, so its 7% is not comparable.)

So the weekly version of this tool is in-game bend, for the position coach to read beside the film. It should be a running average: a single game is mostly noise. Once a rookie has played about four games, a team can lean on his own tracking.

In-game bend is a movement reading too. Across 106 receivers and tight ends, its link to yards per route was weak and uncertain (0.13, -0.07 to 0.32). We have not tested any weekly decision, or whether a change in bend signals fatigue or injury.

### Which drills to watch

![Figure 7](figures/final/fig7_drills.png)
*Figure 7. The drills that best represent a player's overall bend.*

For a scout with limited time, the dagger and slot sail routes say the most about a receiver's bend, and the hook route about a tight end's. Post-corner is a caution: the left version ranks third and the right version last, and we do not know why.

## What did not work

| Idea | Result |
|---|---|
| Braking hard into cuts, for pass rushers | No link to pressure rate |
| Defensive back break time out of the backpedal | Missed the pass mark; barely repeatable |
| Better turning left than right | Not repeatable in drills |
| Grouping players into movement types | No better than size at predicting role |
| Sprint power for interior rushers | Passed, but on only 26 players; not claimed here |

*Table 2. Other ideas tested. Pass marks were written down before each test; for the two pass-rush ideas, we had already seen early results.*

## Limits and next step

The drills have no defender, contact or pads. The data covers three classes. We chose to group receivers, tight ends and defensive backs after seeing early results.

The next step is a fair test: freeze the score today, apply it to the 2026 class, and check after their rookie season. If the link holds, teams gain a reading of bend at speed that the stopwatch does not give them.

## Appendix

**Code:** [Bend Score notebook](https://www.kaggle.com/code/kwasibaidoo/bend-score-combine-to-nfl)

The notebook rebuilds the results and charts here from the raw competition files. It also checks the main numbers against this text and lists the rules we set for judging each test. Numbers here are from its Kaggle run. Other library versions shift them slightly; the Figure 4 bands move most.
