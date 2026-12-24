# Longest Wait

A prototype for the Kaggle competition "PetFinder.my - AI Fur Good".

Some pets on an adoption site wait far longer than others. Longest Wait estimates, from the facts on a listing, the chance that a pet is still waiting after 100 days, puts the pets with the highest estimates on a sponsor board, and shows a rescuer what would lower the estimate for their own listing.

Everything runs in the browser as a static page. There is no server.

Live demo: https://letweaker.github.io/longest-wait/

## What is real and what is not

- The model is real: it was trained on the competition's Adoption Prediction data and is shipped as JSON in `site/data.js`.
- The pets on the page are made up. No listing from PetFinder.my is shown or stored.
- Sponsorships are simulated. No payment provider is connected and no money moves.
- The daily limit per pet is enforced only in the browser, so it is a demonstration, not a control.

## Run it

    python -m http.server 5197 --bind 127.0.0.1 --directory site

Then open http://127.0.0.1:5197.

## Rebuild the model

The training data is not in this repository. Download `train.csv` from the Kaggle competition "PetFinder.my Adoption Prediction" into `data/`. Its licence allows non-commercial use only.

    python -m venv .venv
    .venv/Scripts/python -m pip install -r requirements.txt
    .venv/Scripts/python train.py data/train.csv         # writes site/data.js and parity.json
    .venv/Scripts/python experiments.py data/train.csv   # model comparison -> results/
    .venv/Scripts/python ablate.py data/train.csv        # which facts matter -> results/
    .venv/Scripts/python make_notebook.py                # rebuilds notebook.ipynb from train.py
    node --test test.mjs

On macOS or Linux use `.venv/bin/python`. Running `train.py` with no file trains on generated data, which replaces the shipped model with a meaningless one.

## The model

- 200 boosted trees with 8 leaves each, on 11 listing facts: species, age, sex, size, fur length, breed group, second breed, health, number of animals in the listing, photo count and description length.
- A fifth of rescuers, chosen by a hash of the rescuer ID, was held back. All tuning used 5-fold cross-validation grouped by rescuer on the rest.
- More photos or a longer description can only lower an estimate.
- Vaccination, deworming and sterilisation are left out on purpose. In the data they go with longer waits, and a tool for rescuers must not argue against care. Leaving them out costs 0.006 AUC.
- The sponsor board ignores photo count and description length, so a thin listing cannot climb it.

| | AUC |
|---|---|
| Held-back rescuers (3,218 listings) | 0.758 |
| 5-fold by rescuer on the rest (11,775 listings) | 0.737 (0.72 to 0.76) |
| Sponsor board variant, held-back | 0.738 |
| First linear version, 5-fold | 0.681 |
| Photo count alone, 5-fold | 0.574 |

On the held-back rescuers, 54% of the fifth with the highest estimates were still waiting after 100 days, against 24% overall. Estimates there run 2 to 5 points high. The held-back set was scored three times in all.

`test.mjs` checks that the browser code gives the same probabilities as Python to 1e-9, and checks the limits above.

## Limits

- The data was published in 2018 and covers one country, Malaysia. Nothing here has been tested on current listings.
- The model finds associations, not causes. A tip such as "add photos" is a reasonable guess, not a measured effect.
- Photo content and description text are not used.
- The funding estimate on the page is built from assumptions the reader can change, including an assumed payment fee of 3% + RM1.00.

## Licence

Code: MIT, see `LICENSE`. The competition data is not included and keeps its own terms.
