#!/usr/bin/env python3
"""Raport z długiego testu: tabele LaTeX, wykresy i podsumowanie.

Użycie: python test_report.py <folder testu lub folder z wieloma testami>
"""
import csv
import os
import statistics
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

CLASSES = [0, 1, 2, 3, 4, 5]
REPORT_DIR = "raport"

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e3e3e3"
SEQ_RAMP = ["#f4f8fd", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

plt.switch_backend("Agg")
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.edgecolor": "#b5b5b5",
    "axes.labelcolor": TEXT,
    "axes.titlecolor": TEXT,
    "xtick.color": TEXT_2,
    "ytick.color": TEXT_2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "savefig.bbox": "tight",
    "savefig.dpi": 200,
})


def _to_float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _to_int(v):
    v = _to_float(v)
    return None if v is None else int(v)


def _where(rows, key, value):
    return [r for r in rows if r[key] == value]


def _read_csv(path):
    if not os.path.isfile(path):
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _is_run(path):
    return any(os.path.isfile(os.path.join(path, n))
               for n in ("palce_pomiary.csv", "palce_klatki.csv", "komendy.csv"))


# Zwraca folder jednego testu albo wszystkie podfoldery test_*
def find_runs(path):
    path = os.path.abspath(path)
    if not os.path.isdir(path):
        return []
    if _is_run(path):
        return [path]
    runs = []
    for name in sorted(os.listdir(path)):
        sub = os.path.join(path, name)
        if name.startswith("test_") and os.path.isdir(sub) and _is_run(sub):
            runs.append(sub)
    return runs


# Wczytuje klatki, pomiary palców i zadania komend z plików CSV
def load(runs):
    frames, steps, tasks = [], [], []
    for run in runs:
        for r in _read_csv(os.path.join(run, "palce_klatki.csv")):
            frames.append({
                "dist": _to_int(r.get("dist_cel_cm")),
                "polecono": _to_int(r.get("polecono")),
                "dlon": _to_int(r.get("dlon")) or 0,
                "wykryto": _to_int(r.get("wykryto")),
                "poprawnie": _to_int(r.get("poprawnie")) or 0,
                "t_det_ms": _to_float(r.get("t_det_ms")),
            })
        for r in _read_csv(os.path.join(run, "palce_pomiary.csv")):
            steps.append({
                "run": run,
                "dist": _to_int(r.get("dist_cel_cm")),
                "polecono": _to_int(r.get("polecono")),
                "poprawnie": _to_int(r.get("poprawnie")) or 0,
                "zdjecie": r.get("zdjecie") or "",
            })
        for r in _read_csv(os.path.join(run, "komendy.csv")):
            photos = []
            for item in (r.get("zdjecia") or "").split(";"):
                parts = item.split("|", 2)
                if len(parts) == 3 and parts[0]:
                    photos.append({"plik": os.path.join(run, "sekwencje_komend", parts[0]),
                                   "rodzaj": parts[1], "opis": parts[2]})
            t_task = _to_float(r.get("t_zadania_ms"))
            tasks.append({
                "dist": _to_int(r.get("dist_cel_cm")),
                "polecono": r.get("polecono", ""),
                "otrzymano": r.get("otrzymano", ""),
                "wynik": r.get("wynik", ""),
                "t_zadania_s": None if t_task is None else t_task / 1000.0,
                "t_confirm_ms": _to_float(r.get("t_confirm_ms")),
                "zdjecia": photos,
            })
    return frames, steps, tasks


def _pct(num, den):
    return 100.0 * num / den if den else None


# Zwraca [%]: wykrycie dłoni, poprawne klatki, poprawne pomiary
def finger_metrics(frames, steps):
    hand = [f for f in frames if f["dlon"]]
    return (
        _pct(len(hand), len(frames)),
        _pct(sum(f["poprawnie"] for f in hand), len(hand)),
        _pct(sum(s["poprawnie"] for s in steps), len(steps)),
    )


# Skuteczność i czasy komend
def command_metrics(tasks):
    tp = [t for t in tasks if t["wynik"] == "TP"]
    times = [t["t_zadania_s"] for t in tp if t["t_zadania_s"] is not None]
    confirm = [t["t_confirm_ms"] for t in tp if t["t_confirm_ms"]]
    return {
        "n": len(tasks),
        "tp": len(tp),
        "fp": sum(1 for t in tasks if t["wynik"].startswith("FP")),
        "fn": sum(1 for t in tasks if t["wynik"].startswith("FN")),
        "tp_proc": _pct(len(tp), len(tasks)),
        "czas_sr": statistics.mean(times) if times else None,
        "czas_med": statistics.median(times) if times else None,
        "czas_min": min(times) if times else None,
        "czas_max": max(times) if times else None,
        "confirm_sr": statistics.mean(confirm) if confirm else None,
    }


def distances_of(frames, steps, tasks):
    return sorted({x["dist"] for x in frames + steps + tasks if x["dist"] is not None})


def percentile(values, q):
    return float(np.percentile(np.asarray(values, dtype=float), q)) if values else None


def _num(v, digits=1):
    return "--" if v is None else f"{v:.{digits}f}".replace(".", ",")


def _write_table(path, caption, label, colspec, header_rows, rows):
    lines = [
        "% Wygenerowano przez test_report.py",
        "\\begin{table}[htbp]",
        "\\centering",
        f"\\begin{{tabular}}{{{colspec}}}",
        "\\hline",
    ]
    # LaTeX uznałby "[cm]" na początku wiersza za argument, stąd nawiasy {}
    lines += [" & ".join("{" + c + "}" if c.startswith("[") else c for c in h) + " \\\\"
              for h in header_rows]
    lines.append("\\hline")
    for i, r in enumerate(rows):
        if r[0] == "Razem" and i > 0:
            lines.append("\\hline")
        lines.append(" & ".join(r) + " \\\\")
    lines += ["\\hline", "\\end{tabular}", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
              "\\end{table}", ""]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# Tabele LaTeX: liczba palców, odległość, czasy komend
def write_tables(out, frames, steps, tasks):
    rows = []
    for c in CLASSES:
        fr, st = _where(frames, "polecono", c), _where(steps, "polecono", c)
        if fr or st:
            rows.append([str(c)] + [_num(v) for v in finger_metrics(fr, st)])
    rows.append(["Razem"] + [_num(v) for v in finger_metrics(frames, steps)])
    _write_table(
        os.path.join(out, "tab_palce_klasy.tex"),
        "Skuteczność zliczania palców w zależności od pokazywanej liczby palców.",
        "tab:palce_klasy", "cccc",
        [["Liczba", "Wykrycie", "Poprawna liczba", "Poprawne"],
         ["palców", "dłoni [\\%]", "palców [\\%]", "pomiary [\\%]"]],
        rows,
    )

    rows = []
    for d in distances_of(frames, steps, tasks):
        fm = finger_metrics(_where(frames, "dist", d), _where(steps, "dist", d))
        cm = command_metrics(_where(tasks, "dist", d))
        rows.append([str(d)] + [_num(v) for v in fm] + [_num(cm["tp_proc"]), _num(cm["czas_sr"], 2)])
    _write_table(
        os.path.join(out, "tab_odleglosc.tex"),
        "Skuteczność systemu w zależności od odległości dłoni od kamery.",
        "tab:odleglosc", "cccccc",
        [["Odległość", "Wykrycie", "Palce --", "Palce --", "Komendy", "Śr. czas"],
         ["[cm]", "dłoni [\\%]", "klatki [\\%]", "pomiary [\\%]", "(TP) [\\%]", "komendy [s]"]],
        rows,
    )

    rows = []
    for d in distances_of(frames, steps, tasks):
        cm = command_metrics(_where(tasks, "dist", d))
        if cm["n"]:
            rows.append([str(d), _num(cm["czas_med"]), _num(cm["czas_min"]), _num(cm["czas_max"]),
                         _num(cm["confirm_sr"], 0)])
    _write_table(
        os.path.join(out, "tab_czasy_komend.tex"),
        "Czasy wykonania komend w zależności od odległości dłoni od kamery.",
        "tab:czasy_komend", "ccccc",
        [["Odległość", "\\multicolumn{3}{c}{Czas wykonania komendy [s]}", "Czas zatwierdzenia"],
         ["[cm]", "mediana", "min.", "maks.", "(średni) [ms]"]],
        rows,
    )


def _save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"))
    plt.close(fig)


def _style_axes(ax, ylabel):
    ax.set_ylabel(ylabel)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


# Skuteczność dla każdej liczby palców
def plot_classes(out, frames, steps):
    classes = [c for c in CLASSES if any(f["polecono"] == c for f in frames)]
    if not classes:
        return False
    data = [finger_metrics(_where(frames, "polecono", c), _where(steps, "polecono", c))
            for c in classes]
    names = ["Wykrycie dłoni", "Poprawna liczba palców (klatki)", "Poprawne pomiary"]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    x = np.arange(len(classes))
    width = 0.26
    for i, name in enumerate(names):
        vals = [d[i] if d[i] is not None else 0.0 for d in data]
        ax.bar(x + (i - 1) * width, vals, width, label=name, color=SERIES[i],
               edgecolor="white", linewidth=1.0)
    ax.set_xticks(x, [str(c) for c in classes])
    ax.set_xlabel("Pokazywana liczba palców")
    ax.set_ylim(0, 105)
    _style_axes(ax, "Skuteczność [%]")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=8.5)
    _save(fig, out, "rys_palce_klasy")
    return True


# Macierz pomyłek zliczania palców
def plot_confusion(out, frames):
    hand = [f for f in frames if f["dlon"] and f["polecono"] in CLASSES and f["wykryto"] in CLASSES]
    if not hand:
        return False
    m = np.zeros((len(CLASSES), len(CLASSES)))
    for f in hand:
        m[f["polecono"], f["wykryto"]] += 1
    row = m.sum(axis=1, keepdims=True)
    pct = np.divide(m, row, out=np.zeros_like(m), where=row > 0) * 100.0
    cmap = LinearSegmentedColormap.from_list("niebieski", SEQ_RAMP)
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    im = ax.imshow(pct, cmap=cmap, vmin=0, vmax=100)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            v = pct[i, j]
            if v == 0:
                continue
            ax.text(j, i, "<0,1" if v < 0.1 else _num(v), ha="center", va="center", fontsize=8.5,
                    color="white" if v >= 55 else TEXT)
    ax.set_xticks(range(len(CLASSES)), [str(c) for c in CLASSES])
    ax.set_yticks(range(len(CLASSES)), [str(c) for c in CLASSES])
    ax.set_xlabel("Wykryta liczba palców")
    ax.set_ylabel("Pokazywana liczba palców")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(CLASSES)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(CLASSES)), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("Udział klatek w wierszu [%]")
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, colors=TEXT_2)
    _save(fig, out, "rys_macierz_pomylek")
    return True


# Skuteczność w zależności od odległości
def plot_distance(out, frames, steps, tasks):
    dists = distances_of(frames, steps, tasks)
    if not dists:
        return False
    series = {
        "Wykrycie dłoni": [], "Palce – klatki": [], "Palce – pomiary": [], "Komendy (TP)": [],
    }
    for d in dists:
        fm = finger_metrics(_where(frames, "dist", d), _where(steps, "dist", d))
        cm = command_metrics(_where(tasks, "dist", d))
        for key, v in zip(series, list(fm) + [cm["tp_proc"]]):
            series[key].append(np.nan if v is None else v)
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    lowest = 100.0
    for i, (name, vals) in enumerate(series.items()):
        if all(np.isnan(v) for v in vals):
            continue
        ax.plot(dists, vals, color=SERIES[i], linewidth=2, marker="o", markersize=7,
                markeredgecolor="white", markeredgewidth=1.5, label=name)
        lowest = min(lowest, np.nanmin(vals))
    ax.set_xticks(dists)
    ax.set_xlabel("Odległość dłoni od kamery [cm]")
    ax.set_ylim(max(0.0, np.floor((lowest - 3) / 5) * 5), 101.5)
    _style_axes(ax, "Skuteczność [%]")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4, fontsize=8.5)
    _save(fig, out, "rys_odleglosc")
    return True


# Rozkład czasu detekcji
def plot_detection_time(out, frames):
    times = [f["t_det_ms"] for f in frames if f["t_det_ms"] is not None]
    if not times:
        return False
    med, p95 = percentile(times, 50), percentile(times, 95)
    hi = percentile(times, 99.5)
    shown = [t for t in times if t <= hi]
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.hist(shown, bins=40, color=SERIES[0], edgecolor="white", linewidth=0.8)
    ymax = ax.get_ylim()[1]
    for v, name in ((med, "mediana"), (p95, "95. percentyl")):
        ax.axvline(v, color=TEXT, linewidth=1.2, linestyle="--")
        ax.text(v, ymax * 0.97, f" {name}: {_num(v)} ms", color=TEXT,
                fontsize=8.5, va="top", ha="left")
    ax.set_xlabel("Czas detekcji dłoni na klatkę [ms]")
    _style_axes(ax, "Liczba klatek")
    _save(fig, out, "rys_czas_detekcji")
    return True


def _read_image(path):
    import cv2
    if not os.path.isfile(path):
        return None
    buf = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return None if img is None else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _montage(out, name, items):
    fig, axes = plt.subplots(2, 2, figsize=(6.4, 4.4))
    for ax, (letter, (img, caption)) in zip(axes.flat, zip("abcd", items)):
        ax.imshow(img)
        ax.set_axis_off()
        ax.set_title(f"{letter}) {caption}", fontsize=9, color=TEXT)
    for ax in list(axes.flat)[len(items):]:
        ax.set_axis_off()
    fig.tight_layout()
    _save(fig, out, name)


# Cztery przykłady poprawnie rozpoznanych gestów
def montage_gestures(out, steps):
    ok = [s for s in steps if s["poprawnie"] and s["zdjecie"]]
    if not ok:
        return False
    ok.sort(key=lambda s: (0 if s["dist"] in (75, 100) else 1, s["dist"] or 0))
    chosen = []
    for c in (0, 2, 3, 5, 1, 4):
        word = "palec" if c == 1 else ("palce" if 2 <= c <= 4 else "palców")
        for s in _where(ok, "polecono", c):
            img = _read_image(os.path.join(s["run"], "pomiary_palce", s["zdjecie"]))
            if img is not None:
                chosen.append((img, f"{c} {word} ({s['dist']} cm)"))
                break
        if len(chosen) == 4:
            break
    if not chosen:
        return False
    _montage(out, "rys_przyklady_gestow", chosen)
    return True


def _sequence_of_four(photos):
    want = ["zatwierdzenie", "wybor", "zatwierdzenie", "wybor"]
    picked, k = [], 0
    for p in reversed(photos):
        if k < 4 and p["rodzaj"] == want[k]:
            picked.append(p)
            k += 1
    return list(reversed(picked)) if k == 4 else None


# Sekwencja czterech gestów wysyłająca komendę
def montage_sequence(out, tasks):
    tp = [t for t in tasks if t["wynik"] == "TP" and len(t["zdjecia"]) >= 4]
    tp.sort(key=lambda t: (t["polecono"] != "KOLUMNA", 0 if t["dist"] in (75, 100) else 1))
    for t in tp:
        seq = _sequence_of_four(t["zdjecia"])
        if not seq:
            continue
        items = []
        for p in seq:
            img = _read_image(p["plik"])
            if img is None:
                break
            items.append((img, p["opis"]))
        if len(items) == 4:
            _montage(out, "rys_sekwencja_komendy", items)
            return True
    return False


def summary_text(runs, frames, steps, tasks):
    def p(v, digits=1, unit="%"):
        return "-" if v is None else f"{v:.{digits}f}{unit}".replace(".", ",")

    hand, frame_ok, step_ok = finger_metrics(frames, steps)
    cm = command_metrics(tasks)
    times = [f["t_det_ms"] for f in frames if f["t_det_ms"] is not None]
    lines = [
        f"Testy: {len(runs)}",
        *[f"  {r}" for r in runs],
        "",
        f"Zliczanie palcow: {len(steps)} pomiarow, {len(frames)} klatek",
        f"  Wykrycie dloni:                 {p(hand)} klatek",
        f"  Poprawna liczba palcow:         {p(frame_ok)} klatek z dlonia",
        f"  Poprawne pomiary (dominanta):   {p(step_ok)}",
        "",
        f"Komendy: {cm['n']} zadan - TP {cm['tp']}, FP {cm['fp']}, FN (timeout) {cm['fn']}",
        f"  Skutecznosc (TP):               {p(cm['tp_proc'])}",
        f"  Czas wykonania komendy:         mediana {p(cm['czas_med'], 2, ' s')}, "
        f"min. {p(cm['czas_min'], 2, ' s')}, maks. {p(cm['czas_max'], 2, ' s')}",
        f"  Sredni czas zatwierdzenia:      {p(cm['confirm_sr'], 0, ' ms')}",
        "",
        f"Czas detekcji dloni: mediana {p(percentile(times, 50), 1, ' ms')}, "
        f"95. percentyl {p(percentile(times, 95), 1, ' ms')}",
        "",
        "Wg odleglosci [cm]: wykrycie dloni / palce-klatki / palce-pomiary / komendy TP / sr. czas komendy",
    ]
    for d in distances_of(frames, steps, tasks):
        fm = finger_metrics(_where(frames, "dist", d), _where(steps, "dist", d))
        c = command_metrics(_where(tasks, "dist", d))
        lines.append(f"  {d:>4}: {p(fm[0])} / {p(fm[1])} / {p(fm[2])} / {p(c['tp_proc'])} / "
                     f"{p(c['czas_sr'], 2, ' s')}")
    errors = [t for t in tasks if t["wynik"] != "TP"]
    if errors:
        lines += ["", "Bledy komend:"]
        for t in errors:
            got = f", otrzymano {t['otrzymano']}" if t["otrzymano"] else ""
            lines.append(f"  {t['dist']} cm: {t['wynik']} (polecono {t['polecono']}{got})")
    return "\n".join(lines)


# Tworzy cały raport w podfolderze raport/
def generate(path):
    runs = find_runs(path)
    if not runs:
        raise FileNotFoundError(f"Brak wynikow testu w: {os.path.abspath(path)}")
    frames, steps, tasks = load(runs)
    out = os.path.join(os.path.abspath(path), REPORT_DIR)
    os.makedirs(out, exist_ok=True)

    write_tables(out, frames, steps, tasks)
    made = {
        "rys_palce_klasy": plot_classes(out, frames, steps),
        "rys_macierz_pomylek": plot_confusion(out, frames),
        "rys_odleglosc": plot_distance(out, frames, steps, tasks),
        "rys_czas_detekcji": plot_detection_time(out, frames),
        "rys_przyklady_gestow": montage_gestures(out, steps),
        "rys_sekwencja_komendy": montage_sequence(out, tasks),
    }
    text = summary_text(runs, frames, steps, tasks)
    skipped = [k for k, v in made.items() if not v]
    if skipped:
        text += "\n\nPominiete rysunki (brak danych lub zdjec - test z --photos): " + ", ".join(skipped)
    with open(os.path.join(out, "podsumowanie.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text)
    print(f"\nRaport zapisany w: {out}")
    return out


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)
    try:
        generate(sys.argv[1])
    except FileNotFoundError as e:
        print(e)
        sys.exit(1)


if __name__ == "__main__":
    main()
