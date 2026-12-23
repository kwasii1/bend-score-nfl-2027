# Rules for the four new ideas (written 23 Dec 2026, before any result was computed)
Size (weight, height) and class year are controlled throughout. Repeatability gate: a trait with split-half reliability below 0.30 on either side is not used as a headline.

1. **Same route (WR + TE).** Pairs: slant-SLANT, curl/hook-HITCH, dagger/in-IN, speed out-OUT, go-GO, post corner/corner-CORNER, flat-FLAT.
   Primary traits: cornering (lat95) and top speed (vmax). Pass = drill-to-game link on the SAME route has p < 0.025 (player-level permutation) AND is stronger than the link to OTHER routes.
2. **DB backpedal and break.** Drills: 45-degree transition, 90-degree break, W drill.
   Primary: post-break burst and break time, drill vs the same measure on NFL coverage snaps. Pass = p < 0.025.
3. **Left vs right.** Gate first: is the left-minus-right cornering gap repeatable in drills and in games? Only if both pass 0.30 is the link tested (p < 0.05).
4. **Movement types.** Pass = clusters are stable (bootstrap adjusted Rand > 0.6) AND drill traits improve cross-validated prediction of NFL role over size alone.

Everything else reported is exploratory and labelled as such.

Measurement note (before linking to NFL data): break detection was corrected for the 45-degree drill (12-degree heading threshold) and the W drill (last plant), because the first version placed breaks visibly wrong.

# Rules for cornering -> production (written before running 09_*)
Not blind: earlier runs already showed, for WR with 80+ routes, drill cornering vs yards per route r = 0.18 (p = 0.17), targets r = 0.22 (p = 0.09), separation r = -0.07.
- **Definition:** choose among 6 drill cornering definitions by split-half repeatability (mean of WR, DB, TE) ONLY. The original definition is always reported beside it.
- **Players:** WR + TE with 20+ non-screen routes, weighted by how precisely production is measured. Controls: position, class, weight, height.
- **Primary (2 tests, pass at p < 0.025):** chosen definition vs (a) yards per route run over expected, (b) target rate over expected.
- **Secondary (exploratory):** separation on breaking routes, yards after catch over expected, year-1 snaps; all primary results repeated with draft pick and 40 top speed added, and leaving out one class at a time.
- **Confound check:** in-game cornering vs production must hold when cornering is measured only on NON-targeted routes in different weeks from production, since chasing a throw could itself create curvature.
- **Go** if a primary test passes. Otherwise the story becomes "which Combine movements show up in games", with no production claim.

# Rules for pass rush (written before running 10_*)
Not blind: already seen for DL with 80+ rushes: drill cut braking vs pressure r = 0.30 (p = 0.017 with draft pick); interior (<285 lb excluded) power per kg vs pressure r = 0.61 (n = 24); drill cut braking vs in-game cut braking r = -0.30 (wrong direction).
- **Players:** combine DL group with 50+ regular-season pass rushes, weighted by precision. Controls: weight, height, class. Outcome: pressure rate over expected (alignment, down, distance, formation, blitz).
- **Definition:** best of 6 braking definitions by split-half repeatability only; original `sk_cut_brake` reported beside it. Repeatability below 0.30 = cannot be a headline.
- **Primary (2 tests, pass at p < 0.025, robust HC3):** (a) drill braking vs pressure, all rushers; (b) 40-yard power per kg vs pressure, interior rushers (285+ lb).
- **Must also hold:** correlation stays above 0.20 whichever player is removed; and for braking, drill braking must relate positively to in-game braking.
- **Secondary (exploratory):** quick pressure (<2.5 s), get-off, sacks; edge vs interior; draft pick added; leave one class out; official tests as rivals.
- **Go** only if a primary test passes and its "must also hold" conditions are met.

# Rules for weekly use (written before running 19_weekly.py)
Not blind: the Bend Score's link to rookie-season cornering was already known (r = 0.30). Not yet seen: anything about early weeks.
- **Question:** in a rookie season, does the Combine Bend Score improve the forecast of later in-game cornering beyond the games already played?
- **Players:** WR, TE, DB with at least 40 measured snaps after their 4th rookie game. The same players and the same target (all rookie games after the 4th) are used throughout.
- **Game-only forecast:** position average plus the player's situation-adjusted cornering so far, pulled toward average when snaps are few. **Combined forecast:** the same, starting from the Bend Score instead of the average, so the Combine counts less as snaps build up.
- **Test:** each draft class held out in turn. Reported before the first game and after 1, 2, 3 and 4 games.
- **Primary:** average gain in held-out R2 after 1 to 4 games. PASS = 95% player-bootstrap interval above zero. PARTIAL = positive in all three classes AND shuffled Bend Scores match it less than 5% of the time. Otherwise FAIL.
- **Secondary (no pass mark):** before the first game; WR/TE and DB apart; how many games it takes game data alone to match the Combine score alone.
