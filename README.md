# Brickture 积木成画

Turn a photo into a mosaic you can build with the LEGO® plates you already own.
You enter how many plates you have of each size and color, and which baseplates. It decides where
every baseplate and plate goes, and makes a printable building guide.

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

Your browser opens the app, in five steps: **Photo, Pieces, Size, Make, Build**. For a first try, click
**Try an example**, then **Next: Make**, then **Make my mosaic**. Switch between English and 中文 at the top right.

## Put it online

It runs as it is on [Streamlit Community Cloud](https://share.streamlit.io), which is free:

1. Put this whole folder in a GitHub repository. Include `.streamlit` and `.python-version`: names that
   start with a dot are hidden in Finder (press Cmd+Shift+. to see them).
2. On Streamlit Community Cloud, click **Create app**, choose the repository, and set the main file to `app.py`.
3. Under **Advanced settings**, choose Python 3.12. Then click **Deploy**.

On any other server: `uv run streamlit run app.py --server.port 8080 --server.headless true`.

It used about 330 MB of memory in a test with one person making a 48x48 mosaic. A search keeps one to two
processor cores busy, so several people searching at once will slow each other down. Photos and brick lists
stay in memory while the page is open and are never saved on the server. A search stops by itself 5 minutes
after its page is closed.

## Without the app

```
uv run python -m brickture sample_photo.jpg sample_bricks.csv --width 48 --height 48 -o guide.pdf
```

Add `--lang zh` for a guide in Chinese. For back plates, add for example
`--strength board --backing behind --back-plates 2x4:120,4x4:8 --space 2`.

## Your brick list

A CSV file like this (see `sample_bricks.csv`):

```
size,color,lego_color,count
1x1,Black,26,21
2x4,Reddish Brown,192,8
baseplate 32x32,Light Bluish Gray,194,1
```

`color` is the common (BrickLink) name and `lego_color` is LEGO's own number. The number is optional,
but it wins if the two disagree, because some names mean different colors to LEGO and to hobbyists.

On the Pieces step you can also start from LEGO set 40179 (Mosaic Maker: 900 plates 1x1 in each of five
colors and a 48x48 baseplate), a mixed sample pile, or a random pile of any size.

A parts list exported from Rebrickable (`Part,Color,Quantity`) also works. Pieces that are not
plain plates are skipped and reported. Any plate size up to 64 studs works. The colors are in
`brickture/catalog.py`.

## How it works

Each possible placement (size, color, rotation, position) is a yes/no variable.

- **Minimize** the total color error, measured in CIE Lab, where distance is close to how different
  two colors look. Bricks more vivid than the photo at that spot cost extra.
- **Each stud** is covered by at most one plate. Bare studs show the baseplate and pay a penalty,
  so there is always a plan, even if you are short of bricks.
- **Each size and color** is used at most as many times as you own it.
- **Baseplates:** each stud of the board lies on exactly one baseplate, and you can't use more of a kind
  than you own. A bare stud takes the color of the baseplate under it, so the baseplate layout and the
  plates are optimized together (`boards.py`).
- **Holding the baseplates together** (optional): plates must lie across the joins. The *stitch rule* asks
  for a plate across every stretch of a join, and the *one-piece rule* asks for enough links around every
  group of baseplates that the board survives losing a few plates. Groups are added only when they turn out
  to be badly linked, like subtour elimination in the traveling salesperson problem (`links.py`).

- **Back plates** (the other way to hold the baseplates together): LEGO plates clipped across the joins from
  behind. Whether they can do it depends on the baseplates and not on the picture, so a small integer program
  settles it first, trying several layouts of the baseplates. The layout that works is then locked while the
  picture is made. They can also stick out past the baseplates, to leave empty studs for a border (`backs.py`).
  Color plates then stay off the joins, but may cross one rather than leave a stud bare.
- **Small baseplates** can lie under the joins between plates, which links the plates just as well. So the
  picture is made first, then the baseplates are laid under it in a few different ways, and each time the
  plates adapt. The best one is kept. A baseplate under a single plate is only filler and doesn't count
  toward strength, and a plate never sits exactly on a baseplate of the same outline.

A 48x48 picture has up to about a million placements, so it is solved in three steps:

1. Solve the linear relaxation by column generation. This also gives a proven lower bound, which is
   where "from best possible" comes from.
2. Keep the placements the relaxation is sure of and fill the holes with an exact integer program.
3. Until time runs out, lift out the plates in a small area or two and refill them optimally.

| File | What it does |
|---|---|
| `app.py` | Web app |
| `brickture/solver.py` | The optimization |
| `brickture/mosaic.py` | Set up, solve, save, re-plan after losing a piece |
| `brickture/boards.py` | Which boards your baseplates can make, and where each one goes |
| `brickture/links.py` | Whether the baseplates hold together, and how firmly |
| `brickture/piles.py` | LEGO set 40179 and random piles |
| `brickture/preview.py` | The quick picture shown before the search |
| `brickture/lang.py` | English and Chinese. Sentences are written in both languages where they are used |
| `brickture/backs.py` | Whether back plates can hold the baseplates together, and where they go |
| `brickture/backing.py` | Wood boards and back plates in the guide: pieces to get, measurements and steps |
| `brickture/fixes.py` | What to suggest when they don't |
| `brickture/timing.py` | Suggested search time |
| `brickture/style.py`, `style.css` | Colors, type and spacing of the web app |
| `brickture/widgets.py` | Crop box and color picker |
| `brickture/image.py` | Photo to target colors |
| `brickture/guide.py` | PDF guide |
| `brickture/inventory.py` | Brick list files |
| `brickture/catalog.py` | Plate sizes and colors |
| `tests/` | Run with `uv run pytest`. `test_app.py` tests the web app |

## Known limits

- The design relies on details of Streamlit 1.68, so `pyproject.toml` stays on that version. The app would still
  work on a newer one, but might look different.
- Up to 64x64 studs. Larger pictures take too long to finish well.
- 50 current solid colors and 29 retired ones. No transparent, metallic or glow-in-the-dark colors.
- Baseplate layouts are found by a method that is exact in every case we could check by brute force, but
  when plates should stay off the joins it is not proven to be the best.
- The connection levels (Basic, Firm, Strong) count plates across joins. They are judgment, not measured
  force, so back anything you plan to hang. The numbers are in `links.py`.
- Back plates have not been tested with real bricks. "Firm" means a plate across each join at least every 8
  studs; it says nothing about weight or bending, so put wood behind anything big that you plan to hang.
- With very many tiny baseplates, the search for back plates can run out of time ("not found").
- Color values are approximate. If yours look different, edit them in `catalog.py`.
- Plain plates only. No tiles, round plates or slopes. That leaves out the LEGO Art sets, which use round pieces.
- The quick picture on the Size step treats each stud on its own, so the real mosaic is a little blockier.
- Chinese color names are translations, not LEGO's. LEGO's number, shown next to each, is what counts.

LEGO® is a trademark of the LEGO Group of companies, which does not sponsor, authorize or endorse this software.
The sample photo is "Chelsea" by Stéfan van der Walt (public domain, CC0), from scikit-image.
The Chinese font is Noto Sans SC, cut down to common characters (SIL Open Font License, see `brickture/fonts/OFL.txt`).
