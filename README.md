# BrickStash

Turn a photo into a mosaic you can build with the LEGO® plates you already own.
You enter how many plates you have of each size and color. It decides where every plate goes
and makes a printable building guide.

## Start the app

With [uv](https://docs.astral.sh/uv/), from this folder:

```
uv run streamlit run app.py
```

The first run creates a `.venv` with Python 3.12 (set in `.python-version`) and installs everything.
To use another version, for example 3.15.2:

```
uv python pin 3.15.2
uv run streamlit run app.py
```

Without uv: make a virtual environment with Python 3.12 or newer, then
`pip install -r requirements.txt` and `streamlit run app.py`.

Your browser opens the app. For a first try, click **Use a sample pile**, switch on
**Use the sample photo**, and click **Make my mosaic**.

## Without the app

```
uv run python -m brickstash sample_photo.jpg sample_bricks.csv --width 48 --height 48 -o guide.pdf
```

## Your brick list

A CSV file like this (see `sample_bricks.csv`):

```
size,color,count
1x1,Black,21
2x4,Reddish Brown,8
```

A parts list exported from Rebrickable (`Part,Color,Quantity`) also works. Pieces that are not
plain plates are skipped and reported. The sizes and colors it knows are in `brickstash/catalog.py`.

## How it works

Each possible placement (size, color, rotation, position) is a yes/no variable.

- **Minimize** the total color error, measured in CIE Lab, where distance is close to how different
  two colors look. Bricks more vivid than the photo at that spot cost extra.
- **Each stud** is covered by at most one plate. Bare studs show the baseplate and pay a penalty,
  so there is always a plan, even if you are short of bricks.
- **Each size and color** is used at most as many times as you own it.

A 48x48 picture has up to about a million placements, so it is solved in three steps:

1. Solve the linear relaxation by column generation. This also gives a proven lower bound, which is
   where "from best possible" comes from.
2. Keep the placements the relaxation is sure of and fill the holes with an exact integer program.
3. Until time runs out, lift out the plates in a small area or two and refill them optimally.

| File | What it does |
|---|---|
| `app.py` | Web app |
| `brickstash/solver.py` | The optimization |
| `brickstash/mosaic.py` | Set up, solve, save, re-plan after losing a piece |
| `brickstash/image.py` | Photo to target colors |
| `brickstash/guide.py` | PDF guide |
| `brickstash/inventory.py` | Brick list files |
| `brickstash/catalog.py` | Plate sizes and colors |
| `tests/` | Run with `uv run pytest` |

## Known limits

- Up to 64x64 studs. Larger pictures take too long to finish well.
- Color values are approximate. If yours look different, edit them in `catalog.py`.
- Plain plates only. No tiles, round plates or slopes.

LEGO® is a trademark of the LEGO Group of companies, which does not sponsor, authorize or endorse this software.
The sample photo is "Chelsea" by Stéfan van der Walt (public domain, CC0), from scikit-image.
