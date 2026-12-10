import itertools
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
from brickture import boards, guide, image, inventory, solver, timing   # noqa: E402
from brickture.boards import Base, Stock                        # noqa: E402
from brickture.catalog import (BASEPLATE_COLORS, BY_LEGO_NUMBER, COLORS, GROUPS, SIZES,   # noqa: E402
                                group_colors, label, rgb, size_name)
from brickture.links import LEVELS                                # noqa: E402
from brickture.mosaic import Mosaic                             # noqa: E402

NAMES = list(COLORS)


def picture(rows, cols, seed=0):
    rng = np.random.default_rng(seed)
    coarse = rng.random((rows // 4 + 2, cols // 4 + 2, 3))
    return np.kron(coarse, np.ones((4, 4, 1)))[:rows, :cols] * 0.8 + rng.random((rows, cols, 3)) * 0.2


def pile(rows, cols, slack, colors, sizes, seed=0):
    rng = np.random.default_rng(seed)
    w, v = rng.dirichlet(np.ones(len(colors)) * 3), rng.dirichlet(np.ones(len(sizes)) * 3)
    return {(s, c): n for (i, s), (j, c) in itertools.product(enumerate(sizes), enumerate(colors))
            if (n := int(round(slack * rows * cols * w[j] * v[i] / (s[0] * s[1])))) > 0}


def check(m):
    """The rules every plan must obey."""
    R, C = m.shape
    seen = Counter(x for p in m.plates for x in p.studs)
    assert all(n == 1 for n in seen.values()), "two plates overlap"
    assert all(0 <= r < R and 0 <= c < C for r, c in seen), "a plate hangs off the edge"
    for k, n in m.used().items():
        assert n <= m.inventory.get(k, 0), f"used {n} of {k}, only own {m.inventory.get(k, 0)}"
    for p in m.plates:
        assert tuple(sorted((p.h, p.w))) == p.size
    region = m.region()
    for p in m.plates if region is not None else []:
        assert len({region[x] for x in p.studs}) == 1, "a plate crosses a line it may not cross"
    mask = m.mask()
    assert all(mask[x] for x in seen), "a plate lies outside the picture"
    if m.layout:
        ground = Counter(x for b in m.layout for x in itertools.product(
            range(b.row, b.row + b.h), range(b.col, b.col + b.w)))
        assert ground == Counter(itertools.product(range(R), range(C))), "baseplates do not fit exactly"
        have = Counter()
        for k in m.stock:
            have[tuple(sorted((k.h, k.w))), k.color] += k.count
        for k, n in Counter((tuple(sorted((b.h, b.w))), b.color) for b in m.layout if m.stock).items():
            assert n <= have[k], f"used {n} baseplates of {k}, only own {have[k]}"
    if m.gap is not None:
        assert 0 <= m.gap <= 1


@pytest.mark.parametrize("rows,cols,slack,keep,seed", [
    (16, 16, 1.5, True, 1), (16, 24, 1.1, True, 2), (24, 16, 0.6, False, 3),
    (40, 24, 2.5, True, 4), (17, 19, 1.3, False, 5), (32, 32, 1.0, True, 6)])
def test_rules_hold(rows, cols, slack, keep, seed):
    m = Mosaic(picture(rows, cols, seed), pile(rows, cols, slack, NAMES[:8], list(SIZES), seed),
               "White", cross=16 if keep else "free", bare_penalty=30.).solve(6)
    check(m)
    assert m.gap is not None and m.gap < 0.05
    if slack >= 1.5:
        assert m.bare() == 0


@pytest.mark.parametrize("seed", range(6))
def test_tiny_problems_match_exact_answer(seed):
    """Compare with an independent exact model that lists every placement directly."""
    import highspy
    R, C = 6, 7
    inv = pile(R, C, 1.2, NAMES[:4], [(1, 1), (1, 2), (1, 3), (2, 2), (2, 4)], seed)
    m = Mosaic(picture(R, C, seed), inv, "Black", cross="free", bare_penalty=30.)
    names, pb = m.problem()
    chroma = lambda lab: np.hypot(lab[1], lab[2])
    d = lambda r, c, lab, loud=1.0: (((pb.target_lab[r, c] - lab) ** 2).sum() + loud * max(
        0, chroma(lab) - chroma(pb.target_lab[r, c])) ** 2) / 100
    bare = {(r, c): d(r, c, pb.base_lab[r, c], 0) + pb.bare_penalty for r in range(R) for c in range(C)}
    h = highspy.Highs(); h.setOptionValue("output_flag", False); h.setOptionValue("mip_rel_gap", 0.0)
    cover, stock = {x: [] for x in bare}, {k: [] for k in inv}
    for (s, name), n in inv.items():
        for hh, ww in {s, s[::-1]}:
            for r, c in itertools.product(range(R - hh + 1), range(C - ww + 1)):
                cells = [(r + a, c + b) for a in range(hh) for b in range(ww)]
                lab = pb.color_lab[names.index(name)]
                x = h.addBinary(obj=float(sum(d(*q, lab) - bare[q] for q in cells)))
                stock[s, name].append(x)
                for q in cells:
                    cover[q].append(x)
    for xs in cover.values():
        h.addConstr(sum(xs) <= 1)
    for k, xs in stock.items():
        if xs:
            h.addConstr(sum(xs) <= inv[k])
    h.run()
    exact = h.getInfo().objective_function_value + sum(bare.values())
    sol = solver.solve(pb, 8)
    assert sol.cost >= exact - 1e-3 and sol.bound <= exact + 1e-3       # bound is honest
    assert sol.cost <= exact * 1.005 + 1e-3                             # and we reach the optimum


def test_only_1x1_matches_assignment_problem():
    m = Mosaic(picture(16, 16, 9), pile(16, 16, 1.4, NAMES[:6], [(1, 1)], 9), "White")
    names, pb = m.problem()
    t = pb.target_lab.reshape(-1, 3)
    cols = np.repeat(np.arange(len(names)), [m.inventory[(1, 1), n] for n in names])
    cost = ((t[:, None] - pb.color_lab[None]) ** 2).sum(2)
    vivid = np.hypot(*pb.color_lab[:, 1:].T)[None] - np.hypot(t[:, 1], t[:, 2])[:, None]
    cost = (cost + pb.loud * np.maximum(vivid, 0) ** 2)[:, cols] / 100
    r, c = linear_sum_assignment(cost)
    m.solve(10)
    assert m.bare() == 0
    assert solver.total_cost(*_indexed(m)) == pytest.approx(cost[r, c].sum(), rel=1e-4)


def _indexed(m):
    names, pb = m.problem()
    return pb, [solver.Plate(p.row, p.col, p.h, p.w, p.size, names.index(p.color)) for p in m.plates]


def test_one_brick_and_no_usable_brick():
    m = Mosaic(picture(16, 16), {((2, 4), "Red"): 1}, "White").solve(3)
    check(m)
    assert len(m.plates) <= 1
    m = Mosaic(picture(16, 16)[:1, :1], {((2, 4), "Red"): 1}, "White").solve(3)
    assert m.plates == [] and m.bare() == 1
    with pytest.raises(ValueError):
        Mosaic(picture(16, 16), {}, "White").solve(1)


def test_replan_keeps_finished_sections_and_drops_lost_pieces():
    m = Mosaic(picture(32, 32, 2), pile(32, 32, 1.3, NAMES[:8], list(SIZES), 2), "White", cross=16).solve(5)
    done = [1, 4]
    before = {p for p in m.plates if m.sections_of(p) & set(done)}
    assert len(before) > 4
    used = Counter((p.size, p.color) for p in m.plates if p not in before)
    lost = {k: n for k, n in used.most_common(3)}
    own = dict(m.inventory)
    old_plates = list(m.plates)
    new = m.replan(lost, done, 5)
    assert m.inventory == own and m.plates == old_plates, "re-planning changed the original"
    m = new
    check(m)
    assert before <= set(m.plates), "a finished section changed"
    for k, n in lost.items():
        assert m.inventory[k] <= max(own[k] - n, sum((p.size, p.color) == k for p in before))


def test_replan_when_everything_is_gone():
    m = Mosaic(picture(16, 32, 3), pile(16, 32, 1.2, NAMES[:4], [(1, 1), (2, 2)], 3), "White", cross=16).solve(3)
    before = {p for p in m.plates if 1 in m.sections_of(p)}
    m = m.replan({k: n for k, n in m.inventory.items()}, [1], 3)
    check(m)
    assert set(m.plates) == before


def test_save_and_open():
    m = Mosaic(picture(16, 16), pile(16, 16, 1.2, NAMES[:5], list(SIZES)[:6]), "Tan", 0.4, cross=8, picture=(2, 3, 10, 9), stock=[Stock(8, 16, "Green", 1),
               Stock(16, 8, "Red", 1), Stock(8, 8, "Blue", 2)]).solve(2)
    n = Mosaic.loads(m.dumps())
    assert n.plates == m.plates and n.inventory == m.inventory and n.shape == m.shape
    assert n.base == "Tan" and n.fit == 0.4 and n.cross == 8
    assert n.layout == m.layout and n.stock == m.stock and n.picture == m.picture
    check(n)
    for bad in ("", "[]", "{}", '{"format":"brickstash-1"}', "hello"):
        with pytest.raises(ValueError):
            Mosaic.loads(bad)


def test_brick_list_files():
    inv, bases, notes = inventory.read_csv("size,color,count\n2x4,red,3\n4x2,Red,2\n0x9,Red,1\n1x1,Mauve,4\n1x2,Blue,two\n1x3,Tan,0\n")
    assert inv == {((2, 4), "Red"): 5} and len(notes) == 3
    stock = [Stock(16, 32, "Dark Green", 2), Stock(5, 7, "Tan", 1)]
    inv2, bases2, notes = inventory.read_csv(inventory.write_csv(inv, stock))
    assert inv2 == inv and bases2 == stock and not notes and not bases
    inv, _, notes = inventory.read_csv("Part,Color,Quantity,Is Spare\n3020,4,7,False\n3023b,71,9,False\n3626c,14,2,False\n")
    assert inv == {((2, 4), "Red"): 7, ((1, 2), "Light Bluish Gray"): 9} and "2 pieces" in notes[0]
    for bad in ("", "a,b\n1,2\n"):
        with pytest.raises(inventory.InventoryError):
            inventory.read_csv(bad)


def test_lab_reference_values():
    lab = image.srgb_to_lab([[1, 1, 1], [0, 0, 0], [1, 0, 0]])
    assert np.allclose(lab, [[100, 0, 0], [0, 0, 0], [53.24, 80.09, 67.20]], atol=0.05)


def test_guide_shows_every_section_and_odd_shapes():
    import pypdfium2
    for shape in ((16, 16), (40, 24), (24, 72)):
        m = Mosaic(picture(*shape), pile(*shape, 1.3, NAMES[:30], list(SIZES)), "Black", cross=16).solve(4)
        doc = pypdfium2.PdfDocument(guide.build_pdf(m, "Test: ünïcode 猫", "a4"))
        text = [doc[i].get_textpage().get_text_range() for i in range(len(doc))]
        last = m.section_map().max()
        for s in range(1, last + 1):
            assert any(f"Section {s} of {last}" in t for t in text)
        counted = sum(int(t.split(" pieces")[0].split()[-1]) for t in text if t.startswith("Section "))
        assert counted == len(m.plates)


def test_long_picking_list_stays_on_the_page():
    import pypdfium2
    m = Mosaic(np.random.default_rng(0).random((16, 16, 3)),
               pile(16, 16, 1.4, NAMES, [(1, 1), (1, 2), (1, 3), (2, 2)]), "White", loud=0).solve(4)
    doc = pypdfium2.PdfDocument(guide.build_pdf(m, "Busy"))
    for page in doc:
        for obj in page.get_objects():
            left, low, right, top = obj.get_bounds()
            assert low > 15 and right < page.get_width() - 15 and top < page.get_height()



# ---------------------------------------------------------------- colors
def test_colors_are_complete_and_unambiguous():
    assert len(BY_LEGO_NUMBER) == len(COLORS), "two colors share a LEGO number"
    shown = [c for g in GROUPS for c in group_colors(g, True)]
    assert sorted(shown) == sorted(COLORS) and sum(not i.retired for i in COLORS.values()) == 50
    assert label("Green") == "Dark Green 28 (Green)" and label("Dark Green") == "Earth Green 141 (Dark Green)"
    assert label("Reddish Brown") == "Reddish Brown 192" and label("Red", False) == "Bright Red 21"
    assert set(BASEPLATE_COLORS) <= set(COLORS)
    for g in GROUPS:
        now = group_colors(g)
        assert COLORS[now[0]].parts == max(COLORS[c].parts for c in now)      # most common first


def test_lego_number_beats_the_name():
    inv, _, notes = inventory.read_csv("size,color,lego_color,count\n1x1,Dark Green,28,3\n1x2,Dark Green,,4\n1x1,Red,9999,1\n")
    assert inv == {((1, 1), "Green"): 3, ((1, 2), "Dark Green"): 4} and len(notes) == 1


# ---------------------------------------------------------------- baseplates
def test_board_examples():
    stock = [Stock(32, 32, "Green", 1), Stock(16, 16, "Blue", 4)]
    assert boards.options(stock, 1.0, 0)[0][:2] == (32, 32)           # square photo: show all of it
    assert boards.options(stock, 2.0, 0)[0][:2] == (32, 64)           # wide photo: use all five
    assert boards.tile(stock, 48, 48) is None                         # not enough studs
    assert boards.tile([Stock(16, 16, "Blue", 3)], 32, 24) is None
    assert boards.tile([Stock(1, 1, "Blue", 6)], 2, 3) is not None
    assert boards.options([Stock(48, 48, "Blue", 2)], 2.0, 0)[0][:2] == (48, 48)     # 96 is too wide
    assert boards.options([Stock(70, 70, "Blue", 2)], 1.0, 0) == []
    assert boards.options([], 1.0, 0) == []
    # a spiral of four around a center cannot be cut into rows or columns
    pinwheel = [Stock(1, 2, "Blue", 4), Stock(1, 1, "Red", 1)]
    layout = boards.tile(pinwheel, 3, 3)
    assert layout and len(layout) == 5


def test_awkward_baseplates_still_give_a_board():
    stock = [Stock(7, 13, "Blue", 5), Stock(3, 9, "Red", 11), Stock(1, 1, "Tan", 50), Stock(8, 16, "Green", 4)]
    found = boards.options(stock, 1.4, 2000)
    assert found
    for R, C, layout in found:
        assert sum(b.h * b.w for b in layout) == R * C


def _every_layout(stock, R, C):
    out = []

    def go(done, left, placed):
        free = np.argwhere(~done)
        if not len(free):
            out.append(placed)
            return
        r, c = map(int, free[0])
        for i, s in enumerate(left):
            for h, w in {(s.h, s.w), (s.w, s.h)} if s.count else ():
                if r + h <= R and c + w <= C and not done[r:r + h, c:c + w].any():
                    d = done.copy()
                    d[r:r + h, c:c + w] = True
                    go(d, left[:i] + [s._replace(count=s.count - 1)] + left[i + 1:],
                       placed + [Base(r, c, h, w, s.color)])
    go(np.zeros((R, C), bool), stock, [])
    return out


@pytest.mark.parametrize("seed,cross", [(0, "free"), (1, "joins")])
def test_baseplate_layout_is_the_best_of_all(seed, cross):
    """Try every possible layout and compare with the one the optimizer picked."""
    from dataclasses import replace
    stock = [Stock(4, 4, "Green", 2), Stock(4, 4, "Red", 1), Stock(4, 8, "Blue", 1)]
    inv = {((1, 1), "Yellow"): 4, ((1, 2), "Black"): 3, ((2, 2), "Tan"): 3, ((2, 4), "White"): 2}
    m = Mosaic(picture(8, 8, seed), inv, stock=stock, cross=cross, bare_penalty=0.0)
    layouts = _every_layout(stock, 8, 8)
    assert len(layouts) > 8
    costs = [solver.solve(replace(m, layout=l).problem()[1], 0.6).cost for l in layouts]
    m.solve(4)
    check(m)
    mine = solver.total_cost(*_indexed(m))
    assert max(costs) > min(costs) * 1.2                    # the choice matters here
    assert mine <= min(costs) * 1.005


def test_bare_stud_choices():
    R = C = 16
    sky = np.broadcast_to(np.array(rgb("Blue")) / 255, (R, C, 3)).copy()
    inv = pile(R, C, 1.3, ["Blue", "Dark Blue"], [(1, 1), (1, 2), (2, 2)])
    show = Mosaic(sky, inv, "Blue", bare_penalty=0.0).solve(3)
    cover = Mosaic(sky, inv, "Blue", bare_penalty=100.0).solve(3)
    assert len(show.plates) == 0 and cover.bare() == 0      # a matching baseplate is enough on its own


def test_border_and_baseplates_together():
    m = Mosaic(picture(32, 48, 7), pile(20, 30, 1.4, NAMES[:10], list(SIZES), 7), picture=(6, 9, 20, 30),
               stock=[Stock(16, 16, "Tan", 2), Stock(32, 32, "Green", 1), Stock(48, 48, "Red", 1)]).solve(6)
    check(m)
    assert len(m.layout) == 3 and m.bare() >= 0
    guide.build_pdf(m)
    new = m.replan({next(iter(m.used())): 1}, [1], 3)
    check(new)
    assert new.layout == m.layout


def test_impossible_board_says_so():
    with pytest.raises(ValueError, match="cannot make a board"):
        Mosaic(picture(16, 20), {((1, 1), "Red"): 9}, stock=[Stock(16, 16, "Tan", 2)]).solve(2)


# ---------------------------------------------------------------- time, stopping, cropping
def test_time_text():
    assert timing.from_text("01:02:03") == 3723 and timing.to_text(3723) == "01:02:03"
    for bad in ("", "abc", "90", "1:75:00", "00:00:00", "-1:00:00"):
        with pytest.raises(ValueError):
            timing.from_text(bad)
    assert timing.suggest(32 * 32, 60) < timing.suggest(64 * 64, 60) < timing.suggest(64 * 64, 200)


def test_stop_and_settle():
    import time
    m = Mosaic(picture(32, 32, 1), pile(32, 32, 1.1, NAMES[:12], list(SIZES), 1), cross=16)
    t = time.time()
    m.solve(120, stop=lambda: time.time() - t > 3)
    assert m.ended in ("stopped", "best") and time.time() - t < 30
    check(m)


def test_crop_box():
    from PIL import Image
    img = Image.new("RGB", (400, 200))
    assert image.crop_to(img, 10, 10).size == (200, 200)
    assert image.crop_to(img, 10, 20, (0.25, 0.5, 0.5, 0.5)).size == (200, 100)
    assert image.crop_to(img, 10, 10, (0.999, 0.999, 0.001, 0.001)).size == (1, 1)


def test_first_version_files_still_open():
    old = {"format": "brickstash-1", "shape": [2, 2], "target": [0] * 12, "inventory": [[1, 2, "Red", 3]],
           "base": "White", "fit": 0.0, "bare_penalty": 30.0, "keep_sections": True, "gap": None,
           "plates": [[0, 0, 1, 2, "Red"]]}
    import json
    m = Mosaic.loads(json.dumps(old))
    assert len(m.plates) == 1 and m.cross == 16 and m.layout is None


# ---------------------------------------------------------------- sizes people add themselves
def test_any_plate_size():
    from brickture.catalog import read_size
    assert read_size("5 x 3") == (3, 5) and read_size("16X2") == (2, 16) and read_size("1\u00d71") == (1, 1)
    for bad in ("", "x", "3", "0x4", "2x65", "-1x2", "2x2x2", "axb"):
        assert read_size(bad) is None
    sizes = [(1, 1), (1, 5), (3, 3), (3, 5), (5, 7), (6, 8), (16, 16)]
    m = Mosaic(picture(32, 32, 4), pile(32, 32, 1.4, NAMES[:6], sizes, 4), cross="free").solve(6)
    check(m)
    assert any(p.size in ((3, 5), (5, 7), (3, 3)) for p in m.plates)
    inv, _, notes = inventory.read_csv(inventory.write_csv(m.inventory))
    assert inv == m.inventory and not notes


def test_guide_with_many_sizes():
    import pypdfium2
    sizes = [(a, b) for a in range(1, 7) for b in range(a, 8)]
    m = Mosaic(picture(32, 32, 5), pile(32, 32, 3.0, NAMES[:8], sizes, 5), cross="free").solve(5)
    used = {p.size for p in m.plates}
    assert len(used) > 12
    doc = pypdfium2.PdfDocument(guide.build_pdf(m))
    text = " ".join(doc[i].get_textpage().get_text_range() for i in range(len(doc)))
    assert all(f"{a}x{b}" in text for a, b in used)


# ---------------------------------------------------------------- holding the baseplates together
def _squares(n, s, color="Tan"):
    return [Base(r, c, s, s, color) for r in range(0, n, s) for c in range(0, n, s)]


def _plate(r, c, h, w, color="Red"):
    return solver.Plate(r, c, h, w, tuple(sorted((h, w))), color)


def _split_by_removing(layout, n, plates, most):
    """Fewest plates to remove to split the board, by trying every combination (slow but sure).
    Baseplates that are only filler may drop out."""
    from brickture.links import Links
    L = Links(layout, n, n, None, 1)
    real = set(range(len(layout))) - L.fillers(plates)
    if len(L._pieces(L._bridges(plates))) > 1:
        return 0
    across = [p for p in plates if len({L.ix[r * n + c] for r, c in p.studs}) > 1]
    for k in range(most + 1):
        for gone in itertools.combinations(range(len(across)), k):
            rest = [p for i, p in enumerate(across) if i not in gone]
            cut = [frozenset(b & real) for b in L._bridges(rest)]
            if sum(1 for g in L._pieces([b for b in cut if len(b) > 1]) if g & real) > 1:
                return k
    return most + 1


def test_connection_report_by_hand():
    from brickture.links import Links
    two = [Base(0, 0, 16, 16, "Tan"), Base(0, 16, 16, 16, "Tan")]
    R, C = 16, 32

    def rep(plates, every, keep):
        return Links(two, R, C, every, keep).report(plates, full=True)
    one = [_plate(2, 14, 1, 4)]
    assert rep([], None, 1).pieces == 2 and not rep([], None, 1).ok
    assert rep(one, None, 1).ok and rep(one, None, 1).strength == 1
    assert not rep(one, None, 2).ok                             # any one may come loose: no
    pair = one + [_plate(12, 14, 2, 4)]
    assert rep(pair, 8, 2).ok and rep(pair, 8, 2).strength == 2
    assert not rep(pair, 4, 2).ok and len(rep(pair, 4, 2).weak) == 2
    # a 1x2 grips one stud on each side: enough to link, not enough to count as a stitch
    thin = [_plate(2, 15, 1, 2), _plate(12, 15, 1, 2)]
    assert rep(thin, None, 2).ok and not rep(thin, 8, 2).ok
    # a plate that only touches the join does not cross it
    assert rep([_plate(0, 12, 1, 4), _plate(0, 16, 1, 4)], None, 1).pieces == 2


@pytest.mark.parametrize("seed", range(8))
def test_strength_matches_brute_force(seed):
    from brickture.links import Links
    rng = np.random.default_rng(seed)
    layout, plates, used = _squares(12, 4), [], set()
    while len(plates) < 26:
        h, w = [(1, 2), (2, 1), (1, 4), (2, 2), (2, 4), (4, 1)][rng.integers(6)]
        p = _plate(int(rng.integers(0, 13 - h)), int(rng.integers(0, 13 - w)), h, w)
        if not used & set(p.studs):
            plates.append(p)
            used |= set(p.studs)
    rep = Links(layout, 12, 12, None, 1).report(plates, full=True)
    slow = _split_by_removing(layout, 12, plates, 3)
    assert min(rep.strength, 4) == slow
    assert (rep.pieces > 1) == (slow == 0)


@pytest.mark.parametrize("side,level,seconds", [(16, "firm", 8), (8, "strong", 14), (4, "basic", 14)])
def test_plates_hold_the_baseplates_together(side, level, seconds):
    from brickture.links import LEVELS
    every, keep = LEVELS[level]
    m = Mosaic(picture(32, 32, side), pile(32, 32, 1.5, NAMES[:8], list(SIZES)[:9], side), layout=_squares(32, side),
               hold="plates", every=every, keep=keep).solve(seconds)
    check(m)
    rep = m.links().report(m.plates, full=True)
    assert m.verdict == "ok" and rep.ok and rep.pieces == 1 and rep.strength >= keep
    guide.build_pdf(m)


def test_backing_board_leaves_joins_alone():
    m = Mosaic(picture(32, 32, 1), pile(32, 32, 1.4, NAMES[:6], list(SIZES), 1), layout=_squares(32, 16)).solve(4)
    check(m)
    assert m.verdict is None and m.links().report(m.plates).pieces == 4


def test_impossible_connections_are_proven_and_explained():
    from brickture import fixes, render
    ones = {((1, 1), c): 200 for c in NAMES[:6]}
    m = Mosaic(picture(16, 32), ones, layout=[Base(0, 0, 16, 16, "Tan"), Base(0, 16, 16, 16, "Tan")],
               hold="plates", every=8, keep=2).solve(3)
    assert m.verdict == "impossible" and "1x1" in fixes.why(m, m.links().report(m.plates))
    found = {f.kind: f for f in fixes.find(m, 20)}
    assert "16x32" in str(found["bigger"].text) and "2x4" in str(found["plates"].text) and "board" in found
    assert "lower" not in found                          # not even Basic can work with 1x1 plates
    render.weak_joins(m, m.links().report(m.plates))
    guide.build_pdf(m)
    # 1x1 baseplates can never be joined
    m = Mosaic(picture(8, 8), pile(8, 8, 1.5, NAMES[:4], [(2, 4), (2, 2)]), layout=_squares(8, 1),
               hold="plates", every=None, keep=1).solve(3)
    assert m.verdict == "impossible"


def test_possible_connections_are_never_called_impossible():
    from brickture.links import LEVELS
    for seed in range(4):
        m = Mosaic(picture(16, 16, seed), pile(16, 16, 1.4, NAMES[:4], [(1, 2), (1, 4), (2, 2), (2, 4)], seed),
                   layout=_squares(16, 8), hold="plates", every=LEVELS["firm"][0], keep=2).solve(6)
        if m.links().report(m.plates).ok:
            assert not solver.prove_impossible(m.problem()[1], m.links())


def test_lower_strength_suggestion_really_works():
    from brickture import fixes
    few = {((1, 1), c): 200 for c in NAMES[:5]} | {((1, 4), "Red"): 9}
    m = Mosaic(picture(32, 32, 3), few, layout=_squares(32, 16), hold="plates", every=4, keep=4).solve(4)
    assert m.verdict == "impossible"
    lower = next(f for f in fixes.find(m, 25) if f.kind == "lower")
    check(lower.mosaic)
    assert lower.mosaic.links().report(lower.mosaic.plates).ok
    assert lower.mosaic.keep <= 4 and (lower.mosaic.every or 99) >= 4
    again = Mosaic.loads(lower.mosaic.dumps())
    assert (again.hold, again.every, again.keep) == ("plates", lower.mosaic.every, lower.mosaic.keep)


def test_replan_keeps_the_board_together():
    m = Mosaic(picture(32, 32, 2), pile(32, 32, 1.4, NAMES[:8], list(SIZES), 2), layout=_squares(32, 16),
               hold="plates", every=8, keep=2).solve(6)
    assert m.verdict == "ok"
    size, color = next(k for k in m.used() if k[0] == (2, 4))
    new = m.replan({(size, color): 2}, [1], 8)
    check(new)
    assert new.verdict == "ok"


def test_connection_words():
    from brickture import render
    from brickture.links import describe, level_name
    assert "any 1 plate comes loose" in describe(8, 2) and "any 3 plates come loose" in describe(4, 4)
    assert level_name(8, 2) == "firm" and level_name(3, 7) == "custom"
    import xml.etree.ElementTree as ET
    for every in (None, 1, 2, 3, 5, 8, 16):
        for keep in (1, 2, 4, 10):
            ET.fromstring(render.connection_diagram(every, keep))


# ---------------------------------------------------------------- small baseplates and equal sizes
def test_fillers_do_not_weaken_the_board():
    from brickture.links import Links
    # one 2x8 baseplate on the left; a column of 1x1 fillers on the right, under plates that reach both
    layout = [Base(0, 0, 8, 2, "Tan")] + [Base(r, 2, 1, 1, "Tan") for r in range(8)]
    plates = [_plate(r, 0, 2, 3) for r in range(0, 8, 2)]
    rep = Links(layout, 8, 3, 8, 4, None, {(2, 3)}).report(plates, full=True)
    assert rep.ok and rep.pieces == 1
    assert Links(layout, 8, 3, None, 1).fillers(plates) == frozenset(range(1, 9))


def test_exact_stacks_are_separate_pieces():
    from brickture.links import Links
    layout = _squares(8, 4)
    stacked = [_plate(r, c, 4, 4) for r in (0, 4) for c in (0, 4)]
    assert Links(layout, 8, 8, None, 1).report(stacked).pieces == 4
    # two 2x4 plates that together cover one 4x4 baseplate are just as separate
    halves = [_plate(r, c, 2, 4) for r in range(0, 8, 2) for c in (0, 4)]
    assert Links(layout, 8, 8, None, 1).report(halves).pieces == 4


def test_baseplates_are_laid_to_lock_with_the_plates():
    from brickture.links import Links
    plates = [_plate(r, c, 4, 4) for r in range(0, 16, 4) for c in range(0, 16, 4)]
    stock = [Stock(2, 4, "Tan", 40), Stock(2, 2, "Tan", 40)]
    layout = boards.arrange(stock, 16, 16, plates)
    assert sum(b.h * b.w for b in layout) == 256
    cover = Counter(x for b in layout for x in itertools.product(range(b.row, b.row + b.h), range(b.col, b.col + b.w)))
    assert set(cover.values()) == {1}
    # every plate linked to every other, through the baseplates
    up = list(range(len(plates)))

    def top(x):
        return x if up[x] == x else top(up[x])
    for b in layout:
        on = [i for i, p in enumerate(plates) if p.row < b.row + b.h and b.row < p.row + p.h
              and p.col < b.col + b.w and b.col < p.col + p.w]
        for i in on[1:]:
            up[top(i)] = top(on[0])
    assert len({top(i) for i in range(len(plates))}) == 1
    assert Links(layout, 16, 16, None, 1).report(plates).ok


@pytest.mark.parametrize("stock,sizes", [
    ([Stock(8, 8, "Tan", 4)], [(2, 4), (1, 2), (2, 2)]),                              # baseplates larger
    ([Stock(2, 2, "Tan", 40), Stock(1, 4, "Tan", 40)], [(4, 4), (2, 8), (2, 4), (2, 2)]),    # plates larger
    ([Stock(2, 4, "Tan", 32)], [(2, 4), (1, 1), (2, 2)])])                            # some the same size
def test_three_size_cases_hold_together(stock, sizes):
    m = Mosaic(picture(16, 16, 5), {(s, c): 14 for s in sizes for c in NAMES[:4]}, stock=stock, hold="plates",
               every=None, keep=1).solve(16)
    check(m)
    assert m.verdict == "ok"
    under = {(b.row, b.col, b.h, b.w) for b in m.layout}
    assert not [p for p in m.plates if (p.row, p.col, p.h, p.w) in under], "a plate sits exactly on a baseplate"


# ---------------------------------------------------------------- backing boards and borders
def _with_layout(R, C, layout, inv=None):
    m = Mosaic(picture(R, C), inv or {((1, 1), "Red"): 5}, layout=layout)
    m.plates = []
    return m


SAMPLE = [Stock(32, 32, "Light Bluish Gray", 1), Stock(16, 16, "Tan", 3), Stock(16, 16, "Light Bluish Gray", 2)]


def check_back(f, R, C, own):
    """Everything a set of back plates must obey."""
    from brickture import backs
    assert sorted(Counter(x for b in f.layout for x in itertools.product(
        range(b.row, b.row + b.h), range(b.col, b.col + b.w))).items()) == \
        [(x, 1) for x in itertools.product(range(R), range(C))]
    on = Counter(x for b in f.plates for x in itertools.product(range(b.row, b.row + b.h), range(b.col, b.col + b.w)))
    assert set(on.values()) <= {1}, "back plates overlap"
    w = f.space
    assert all(-w <= r < R + w and -w <= c < C + w for r, c in on), "a back plate sticks out too far"
    rim = set(itertools.product(range(-w, R + w), range(-w, C + w))) - set(itertools.product(range(R), range(C)))
    assert rim <= set(on), "a hole in the border space"
    for b in f.plates:
        rows, cols = min(R, b.row + b.h) - max(0, b.row), min(C, b.col + b.w) - max(0, b.col)
        if (rows, cols) != (b.h, b.w):
            assert rows >= 2 and cols >= 2, "a border plate without a grip on the baseplates"
    for size, n in Counter(tuple(sorted((b.h, b.w))) for b in f.plates).items():
        assert n <= own.get(size, 0) + f.buy.get(size, 0), f"too many {size}"
    assert backs.report(f.layout, R, C, f.plates, backs.RULES[f.level]).ok
    assert (f.status == "possible") == (not f.buy) and w <= f.asked


@pytest.mark.parametrize("R,C,stock", [
    (48, 48, SAMPLE), (48, 48, [Stock(16, 16, "Tan", 9)]), (64, 64, [Stock(32, 32, "Tan", 4)]),
    (16, 32, [Stock(16, 16, "Tan", 2)]), (32, 32, [Stock(8, 8, "Tan", 16)]), (16, 16, [Stock(4, 4, "Tan", 16)]),
    (32, 64, [Stock(16, 32, "Tan", 2), Stock(16, 16, "Tan", 4)]), (21, 37, [Stock(7, 37, "Tan", 3)]),
    (5, 9, [Stock(4, 5, "Tan", 1), Stock(5, 5, "Tan", 1)])])
def test_back_plates(R, C, stock):
    from brickture import backs
    ways = boards.ways(stock, R, C, boards.tile(stock, R, C))
    for own, space in (({}, 0), ({(2, 4): 99}, 0), ({(2, 4): 1, (2, 8): 1, (1, 2): 40}, 0),
                       ({(2, 4): 160, (4, 4): 8}, 2), ({(2, 6): 160, (6, 6): 4, (2, 4): 60}, 4)):
        f = backs.fit(ways, R, C, own, space)
        assert f.plates and f.status in ("possible", "short")
        check_back(f, R, C, own)
        if own.get((2, 4), 0) >= 60:
            assert f.status == "possible"
        if own.get((2, 4)) == 160 and min(R, C) > 8 and not (R % 2 or C % 2):      # 2-wide plates
            assert f.space == 2
        if not own:
            assert f.status == "short"


def test_back_plates_by_hand():
    from brickture import backs
    two = [boards.tile([Stock(16, 16, "Tan", 2)], 16, 32)]             # one join of 16 studs: two plates
    for have, status, buy in ((2, "possible", {}), (1, "short", {(2, 4): 1}), (0, "short", {(2, 4): 2})):
        f = backs.fit(two, 16, 32, {(2, 4): have})
        assert (f.status, f.buy) == (status, buy)
    # a 1x2 or 1x3 can't grip two studs on both sides; a 1x4 or a 2x2 can
    assert [backs.fit(two, 16, 32, {s: 9}).status for s in ((1, 2), (1, 3), (1, 4), (2, 2))] == ["short"] * 2 + ["possible"] * 2
    assert backs.fit(two, 16, 32, {(2, 4): 30}).level == "strong"
    # 2 studs of border need 4x4 corners
    for corners, space in ((4, 2), (3, 0)):
        f = backs.fit(two, 16, 32, {(2, 4): 90, (4, 4): corners}, 2)
        assert f.status == "possible" and f.space == space
    f = backs.fit(two, 16, 32, {(2, 4): 90, (4, 4): 4}, 4)             # too wide: a smaller one is found
    assert f.asked == 4 and f.space == 2
    tiny = [[Base(0, c, 1, 1, "Tan") for c in range(4)]]
    assert backs.fit(tiny, 1, 4, {}).status in ("impossible", "short")


def test_other_baseplate_layouts_are_tried_before_giving_up():
    """Two 8x32 baseplates share a join of 32 studs, two 16x16 only one of 16."""
    from brickture import backs
    stock = [Stock(8, 32, "Tan", 2), Stock(16, 16, "Tan", 2)]
    long_join = [Base(0, 0, 8, 32, "Tan"), Base(8, 0, 8, 32, "Tan")]
    ways = boards.ways(stock, 16, 32, long_join)
    assert ways[0] == long_join and len(ways) >= 2
    f = backs.fit(ways, 16, 32, {(2, 4): 2})
    assert f.status == "possible" and all(b.h == 16 for b in f.layout)
    assert backs.fit(ways, 16, 32, {(2, 4): 4}).layout == long_join     # the favorite wins when it works


def test_the_checked_layout_stays_locked():
    """Whatever the picture looks like, the joins stay where the back plates expect them."""
    from brickture import backs
    own = {(2, 4): 30}
    f = backs.fit(boards.ways(SAMPLE, 48, 48, boards.tile(SAMPLE, 48, 48)), 48, 48, own)
    for seed in range(3):
        m = Mosaic(picture(48, 48, seed), pile(48, 48, 1.3, NAMES[:12], list(SIZES), seed), stock=SAMPLE,
                   layout=f.layout, backing="behind", backs=own, behind=f.plates).solve(4)
        check(m)
        assert m.layout == f.layout and backs.report(m.layout, 48, 48, m.behind).ok


def test_color_plates_cross_joins_only_to_fill_holes():
    # baseplates 3 wide, plates 2 wide: without crossing the join, a column would stay bare
    pair = [Base(0, 0, 4, 3, "Tan"), Base(0, 3, 4, 3, "Tan")]
    red = np.broadcast_to(np.array(rgb("Red")) / 255, (4, 6, 3)).copy()
    m = Mosaic(red, {((2, 2), "Red"): 6}, layout=pair).solve(3)
    check(m)
    assert m.bare() == 0 and m.crossing()
    for seed in range(3):                                      # with small plates there is no need to
        m = Mosaic(picture(32, 32, seed), pile(32, 32, 1.4, NAMES[:8], [(1, 1), (1, 2), (2, 2)], seed),
                   layout=_squares(32, 16)).solve(5)
        check(m)
        assert m.bare() == 0 and not m.crossing()


def test_back_plates_in_saved_builds_and_guides():
    from brickture import backing, backs
    own = {(2, 4): 100, (4, 4): 4, (2, 8): 1}
    f = backs.fit([_squares(32, 16)], 32, 32, own, 2)
    m = _with_layout(32, 32, f.layout)
    m.backing, m.backs, m.behind, m.space = "behind", own, f.plates, f.space
    n = Mosaic.loads(m.dumps())
    assert (n.backing, n.backs, n.behind, n.space) == ("behind", own, f.plates, 2)
    p = backing.plan(n)
    assert p.outer == (36, 36) and sum(x.need for x in p.parts) == len(f.plates) and backing.to_get(p) == 0
    guide.build_pdf(n)
    short = backs.fit([_squares(32, 16)], 32, 32, {(2, 4): 1})
    m.backs, m.behind, m.space = {(2, 4): 1}, short.plates, 0
    p = backing.plan(m)
    assert backing.to_get(p) == sum(short.buy.values()) and all(x.need == x.have + x.get for x in p.parts)
    assert len(backing.shopping_csv(p).splitlines()) == len(p.parts) + 1
    guide.build_pdf(m)
    # builds from before back plates had a plan of their own
    import json
    d = json.loads(m.dumps())
    for k in ("backs", "behind", "space"):
        del d[k]
    old = Mosaic.loads(json.dumps({**d, "border": True}))
    assert old.backing == "behind" and backing.to_get(backing.plan(old)) > 0
    guide.build_pdf(old)


def test_wood_backing_measurements():
    from brickture import backing
    m = _with_layout(48, 48, [Base(0, 0, 32, 32, "Tan")] + [Base(r, 32, 16, 16, "Tan") for r in (0, 16, 32)] +
                     [Base(32, c, 16, 16, "Tan") for c in (0, 16)])
    p = backing.plan(m)
    text = " ".join(backing.steps(m, p))
    assert p.kind == "wood" and not p.parts
    assert "38.4 cm wide x 38.4 cm tall" in text and "12.8 cm, 25.6 cm from the left" in text
    assert backing.inches(38.4 * 10) == "15 1/8 in" and backing.inches(25.4) == "1 in" and backing.inches(12.7) == "1/2 in"
    assert Mosaic.loads(m.dumps()).backing == "wood"


def test_builds_saved_with_the_old_hidden_layer_still_open():
    m = _with_layout(16, 16, _squares(16, 8))
    m.backing = "between"
    assert Mosaic.loads(m.dumps()).backing == "wood"


# ---------------------------------------------------------------- ready-made piles
def test_mosaic_maker_set():
    from brickture import piles
    inv, bases = piles.set_contents("40179")
    assert sum(inv.values()) == 4500 and set(inv.values()) == {900} and {s for s, _ in inv} == {(1, 1)}
    assert {COLORS[c].lego for _, c in inv} == {1, 194, 199, 26, 24}
    assert bases == [Stock(48, 48, "Light Bluish Gray", 1)]


def test_random_piles():
    from brickture import piles
    for n in (20, 199, 200, 599, 600, 3000):
        seen = set()
        for seed in range(5):
            inv, bases = piles.random_pile(n, seed)
            assert sum(inv.values()) == n and len({c for _, c in inv}) >= 5
            assert boards.recommend(bases, 1.3, inventory.studs(inv)) is not None
            seen.add(tuple(sorted(inv.items())))
        assert len(seen) == 5
    assert [piles.pile_size(n) for n in (20, 199, 200, 599, 600, 6000)] == list("SSMMLL")
    for size, (lo, hi, usual) in piles.SIZES_OF_PILE.items():
        assert lo <= usual <= hi and piles.pile_size(usual) == size


# ---------------------------------------------------------------- the recommended size
@pytest.mark.parametrize("aspect", [0.4, 0.66, 0.75, 1.0, 1.01, 1.33, 1.5, 1.78, 2.5])
@pytest.mark.parametrize("stock", [[], [Stock(48, 48, "Tan", 1)], [Stock(16, 16, "Tan", 9)],
                                   [Stock(32, 32, "Tan", 1), Stock(16, 16, "Tan", 5)], [Stock(8, 16, "Tan", 7)]])
def test_recommended_size_shows_the_whole_photo(aspect, stock):
    for studs in (0, 300, 1500, 6000):
        a = boards.recommend(stock, aspect, studs)
        assert 1 <= a.rows <= a.R <= 64 and 1 <= a.cols <= a.C <= 64
        assert not studs or a.rows * a.cols * 1.1 <= studs
        if min(a.rows, a.cols) >= 12:                  # whole studs only, so small ones are less exact
            assert abs(a.cols / a.rows / aspect - 1) < 0.08, "the photo would look stretched"
        if stock:
            m = Mosaic(picture(a.R, a.C), {((1, 1), "Red"): 1}, stock=stock, layout=a.layout)
            m.plates = []
            check(m)
        else:
            assert (a.R, a.C) == (a.rows, a.cols)


def test_recommended_size_by_hand():
    def size(*args):
        a = boards.recommend(*args)
        return a.R, a.C, a.rows, a.cols
    assert size([Stock(48, 48, "Tan", 1)], 1.0, 4500) == (48, 48, 48, 48)
    assert size([Stock(48, 48, "Tan", 1)], 2.0, 4500) == (48, 48, 24, 48)      # a bare border
    assert size([Stock(16, 16, "Tan", 9)], 2.0, 4500) == (32, 64, 32, 64)      # no border needed
    assert size([Stock(16, 16, "Tan", 9)], 1.0, 400) == (16, 16, 16, 16)       # better than 18x18 on a mostly bare 32x32
    assert boards.recommend([Stock(1, 1, "Tan", 0)], 1.0, 0) is None


def test_quick_look_uses_only_the_plates_there_are():
    from brickture import preview
    for seed in range(6):
        m = Mosaic(picture(24, 24, seed), pile(24, 24, 1.1 if seed % 2 else 0.7, NAMES[:9], [(1, 1), (2, 4)], seed), "Magenta")
        out = np.round(preview.quick(m) * 255).astype(int).reshape(-1, 3)
        room = Counter()
        for ((a, b), c), n in m.inventory.items():
            room[rgb(c)] += a * b * n
        for color, n in Counter(map(tuple, out.tolist())).items():
            assert n <= room[color] or color == rgb("Magenta")
    white = Mosaic(np.ones((8, 8, 3)), {((1, 1), "Black"): 64})
    black = Mosaic(np.zeros((8, 8, 3)), {((1, 1), "White"): 64})
    assert preview.brightness(white)[0] > 99 > 10 > preview.brightness(white)[1]
    assert preview.brightness(black)[0] < 1 < 99 < preview.brightness(black)[1]


# ---------------------------------------------------------------- English and Chinese
@pytest.fixture
def chinese():
    from brickture import lang
    lang.use("zh")
    yield
    lang.use("en")


def test_every_sentence_is_in_both_languages():
    """Every tr(...) has two versions, the second one is Chinese, and both fill in the same numbers."""
    import ast
    import re
    han = re.compile("[\u4e00-\u9fff\u3001-\u3002\uff0c\uff1a]")
    seen = 0
    for path in [ROOT / "app.py", *sorted((ROOT / "brickture").glob("*.py"))]:
        source = path.read_text()
        for node in ast.walk(ast.parse(source)):
            if not (isinstance(node, ast.Call) and getattr(node.func, "id", "") == "tr"):
                continue
            assert len(node.args) == 2, f"{path.name}:{node.lineno}"
            en, zh = (ast.get_source_segment(source, a) for a in node.args)
            if not any(isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value.strip()
                       and re.search("[A-Za-z]{3}", n.value) for n in ast.walk(node.args[0])):
                continue                                          # punctuation, or a variable
            seen += 1
            assert not han.search(en), f"{path.name}:{node.lineno} English has Chinese in it"
            assert han.search(zh) or "ZH" in zh or zh == "zh", f"{path.name}:{node.lineno} is not translated: {en}"

            def names(a):
                return {n.id for n in ast.walk(a) if isinstance(n, ast.Name)}
            assert names(node.args[1]) <= names(node.args[0]) | {"cm"}, f"{path.name}:{node.lineno}"
    assert seen > 200


def test_chinese_colors(chinese):
    from brickture.catalog import GROUPS_ZH, ZH, group_name
    assert set(ZH) == set(COLORS) and len(set(ZH.values())) == len(ZH)
    assert set(GROUPS_ZH) == set(GROUPS) and group_name(GROUPS[1]) == "红色系"
    assert label("Green") == "绿色 28 (Green)" and len({label(c) for c in COLORS}) == len(COLORS)


def test_chinese_guide(chinese):
    import pypdfium2
    from brickture import fixes
    m = Mosaic(picture(32, 48), pile(32, 48, 1.3, NAMES[:12], list(SIZES)), stock=[Stock(16, 16, "Tan", 6)], cross="joins").solve(5)
    from brickture import backs
    own = {(2, 4): 120, (4, 4): 6}
    for kind, space in (("wood", 0), ("behind", 0), ("behind", 2)):
        m.backing, m.backs = kind, own
        m.behind, m.space = backs.fit([m.layout], 32, 48, own, space).plates, space
        doc = pypdfium2.PdfDocument(guide.build_pdf(m, "我的猫", "a4"))
        text = [doc[i].get_textpage().get_text_range() for i in range(len(doc))]
        whole = "".join(text)
        assert "我的猫" in text[0] and "制作背板" in whole and "第 1 分区" in whole and "需要的薄板" in whole
        assert "\ufffd" not in whole and "Section" not in whole and "Baseplates" not in whole
        for page in doc:                                          # nothing runs off the paper
            for obj in page.get_objects():
                left, low, right, top = obj.get_bounds()
                assert low > 15 and right < page.get_width() - 15 and top < page.get_height()
    m.backing, m.hold, m.every, m.keep = "wood", "plates", 8, 2
    assert "不够" in fixes.why(m, None) or "接缝" in fixes.why(m, None)


def test_chinese_lines_fit_and_keep_punctuation():
    from brickture import lang
    from reportlab.pdfgen import canvas
    import io
    c = canvas.Canvas(io.BytesIO())
    lang.use("zh")
    try:
        text = "裁一块板：宽 38.4 cm x 高 38.4 cm。使用 5 毫米泡沫板，或约 4 至 6 毫米厚的胶合板、密度板，都可以。" * 3
        lines = guide._wrap(c, text, guide._font(), 11, 300)
        assert all(c.stringWidth(t, guide._font(), 11) <= 312 for t in lines)
        assert not any(t[0] in "，。；：）、" for t in lines)
        assert "".join(lines).replace(" ", "") == text.replace(" ", "")
    finally:
        lang.use("en")
    text = "Cut a board 38.4 cm wide. " * 12
    lines = guide._wrap(c, text, "Helvetica", 11, 300)
    assert " ".join(lines) == text.strip() and all(c.stringWidth(t, "Helvetica", 11) <= 300 for t in lines)


def test_language_belongs_to_each_thread(chinese):
    import threading
    from brickture import lang
    got = []
    t = threading.Thread(target=lambda: got.append(lang.current()))
    t.start()
    t.join()
    assert got == ["en"] and lang.current() == "zh"
    from brickture.fixes import Fix
    f = Fix("lower", lang.Later(lambda: lang.tr("Firm works.", "可以。")))
    assert str(f.text) == "可以。"
    lang.use("en")
    assert str(f.text) == "Firm works."


def test_bold_chinese_shows_as_bold():
    """Markdown ignores a closing ** that has punctuation before it and a letter after it."""
    import re
    assert not re.findall("[、。！（-？”]\\*\\*(?![\\s\"'])", (ROOT / "app.py").read_text())


def test_crop_box_takes_the_shape_of_the_picture():
    rng = np.random.default_rng(1)
    for _ in range(300):
        w, h = rng.uniform(0.05, 1, 2)
        box = (rng.uniform(0, 1 - w), rng.uniform(0, 1 - h), w, h)
        ratio = float(np.exp(rng.uniform(-3, 3)))
        x, y, nw, nh = image.reshape_box(box, ratio)
        assert abs(nw / nh / ratio - 1) < 1e-6 and nw * nh <= w * h + 1e-9
        assert min(x, y) >= 0 and x + nw <= 1 + 1e-9 and y + nh <= 1 + 1e-9
    assert image.reshape_box((0.0, 0.0, 1.0, 1.0), 1.0) == (0, 0, 1, 1)
