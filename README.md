# Bend Score: the turn the stopwatch doesn't time

An entry for the [NFL Big Data Bowl 2027](https://www.kaggle.com/competitions/nfl-big-data-bowl-2027). It asks which movement in tracked NFL Combine drills shows up again in regular-season games.

![A high and a low Bend Score, in a drill and in an NFL game](analysis/figures/final/fig1_what_it_measures.png)

[![Watch the 20-second video](analysis/figures/gallery/gallery_1_title.png)](analysis/figures/gallery/bend_score_20s.mp4)

*Click the image to watch the 20-second video, with sound.*

**Bend Score** measures how hard a player accelerates sideways through turning drills, as a percentile within his position.

## What we found

- **Players who turn harder in drills tend to turn harder in games:** r = 0.32 (95% interval 0.15 to 0.47) for 158 receivers, tight ends and defensive backs. A more cautious model puts it at 0.24.
- **On draft classes the model had not seen**, it explains about 7% more of the variation in NFL cornering than draft slot, size and the official tests. That gain is borderline.
- **It is not a production score.** We found no reliable link to yards per route or separation, and the physical difference is about 1%.
- **The 2025 class is unclear**, and the score has not yet been tested on an untouched class.

The full story, including what did not work, is in [the writeup](analysis/WRITEUP.md).

## Run it

**Easiest:** open the [public Kaggle notebook](https://www.kaggle.com/code/kwasibaidoo/bend-score-combine-to-nfl), where the data is already attached. It rebuilds everything in about 7 minutes and checks the writeup's main numbers.

**On your computer:**

1. Join the competition on Kaggle, accept its rules and download the data. **The data is not in this repository, because the rules do not allow sharing it.**
2. Install the libraries: `pip install -r requirements.txt`
3. Set the `NFL_DATA` environment variable to the folder that holds the CSV files.
4. Run `analysis/bend_score_kaggle.ipynb`. It writes its results to a `bend_work` folder.

Other library versions shift some numbers slightly. The Figure 4 percentages move most.

## What is here

| Path | Contents |
|---|---|
| `analysis/WRITEUP.md` | The competition writeup |
| `analysis/bend_score_kaggle.ipynb` | The whole analysis in one notebook |
| `analysis/07_bend_score.ipynb` | The final charts and tables, with their output |
| `analysis/TEST_RULES.md` | The rules set for judging each test, including which were not blind |
| `analysis/*.py` | The same scripts the notebook runs, as separate files |
| `analysis/tables/` | Summary results |
| `analysis/figures/final/` | The seven charts and the cover image |
| `analysis/figures/gallery/` | The 20-second video and three gallery images |

Start with `kinematics.py` for the movement formula, `09a_definition.py` for the score and `15_unseen_players.py` for the held-out test.

The code is under the [MIT License](LICENSE). It does not cover the competition data, which the National Football League provides through Kaggle under its own terms.
