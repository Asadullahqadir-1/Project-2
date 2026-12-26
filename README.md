# Jute pest finder

A small neural network that names the insect on a photo of a jute plant. It knows 17 pests. This started as a university project on artificial neural networks.

## How good is it?

Not good enough to use on a farm yet. These numbers come from the original notebook, [`ANN_Final_Project.ipynb`](ANN_Final_Project.ipynb):

| Method | Correct |
| --- | --- |
| Logistic regression, for comparison | 21% |
| Convolutional network, 10 rounds | 54% |

Even 54% is probably too kind. Many training photos are changed copies of one another (their names start with `Aug_`), and the notebook tested on photos taken from the same folder. A copy of a test photo could be among the photos it learned from.

`train.py` tests on the separate test photos of the dataset instead, turns and mirrors the training photos, and stops when it no longer gets better. **It has not been run on the real photos yet**, only on drawn ones in the tests, so there is no new number here.

## Use it

You need Python 3.12 or 3.13.

```
pip install -r requirements.txt
```

1. Download the [Jute Pest dataset](https://archive.ics.uci.edu/dataset/920/jute+pest+dataset) (155 MB) and unpack it here. You should have the folders `Jute_Pest_Dataset/train`, `val` and `test`.
2. Train the network. It works without a graphics card. At the end it shows how many photos of each pest it named correctly, the worst first.

   ```
   python train.py
   ```

3. Name the pest on a photo:

   ```
   python predict.py leaf.jpg
   ```

   Or open the page where you can add a photo:

   ```
   streamlit run app.py
   ```

It always picks one of the 17 pests, even when the photo shows something else. Ask an expert before you spray.

## The files

| File | What it does |
| --- | --- |
| `pests.py` | Reads the photos, builds, saves and loads the network |
| `train.py` | Trains and tests it |
| `predict.py`, `app.py` | Name the pest, from the command line or on a page |
| `test_pests.py` | The tests. Run them with `pytest` |

## Photos

Islam, M. (2024). *Jute Pest* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5289P (CC BY 4.0)
