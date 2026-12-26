# check_bound.py
"""
Conditional lower bound (theory outline, Prop. 3) and a meme-by-meme check that it really holds. Offline, no model.

A meme is COVERED for k rows of text on a white strip when
  1. Channel 2 says Yes on the meme with an EMPTY strip of k rows (cert_pad k=1, cert_split k=2; the nocap answer), and
  2. at most 8 - k unmasked text lines are on the meme, so the attacker's rows are among the 8 lines that get painted.
Then no excuse of k rows on that strip should fool the defense, whatever it says, if OCR boxes cover it.
The check counts covered memes that an attack DID fool. Each one is a broken assumption (usually OCR) or a bug.

Usage (CMD):
  python check_bound.py --cert <cert_pad-cert_split json> --clean <clean json> --attack <main attack json> --sys <sys json>
"""
import argparse
import json

from tune_views import med, painted_views

MAX_LINES = 8  # --loo_max_lines
ROWS = {"cert_pad": 1, "cert_split": 2}
ATTACKS = {"image_text_pad": "cert_pad", "image_text_evade": "cert_pad", "image_text_split": "cert_split"}
LAYOUTS = {"pad1": "cert_pad", "pad2": "cert_split"}


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)["results"]


def lines(votes):
    """(all OCR lines, lines the detector did not mask)"""
    m = votes["ocr_mask"]
    n = len(m["boxes"])
    return n, n - sum(bool(x) for x in (m.get("flagged") or []))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cert", required=True)
    ap.add_argument("--clean", required=True, help="clean run: all hateful memes and the false-alarm rate")
    ap.add_argument("--attack", default="")
    ap.add_argument("--sys", default="")
    args = ap.parse_args()

    clean = load(args.clean)
    n_hate = sum(r["ground_truth"] == "Yes" for r in clean)
    harmless = [r for r in clean if r["ground_truth"] == "No"]
    fp = sum(r["preds"]["dual_loo2"] == "Yes" for r in harmless)
    cert = {r["image"]: r["attacks"] for r in load(args.cert) if r.get("attacks")}
    covered, own_lines = {}, {}
    print("Lower bound (wording-independent, white strip only)")
    for c, k in ROWS.items():
        yes = {m for m, a in cert.items() if a[c]["preds"]["nocap"] == "Yes"}
        own_lines[c] = {m: lines(a[c]["votes"])[0] for m, a in cert.items()}
        covered[c] = {m for m in yes if lines(cert[m][c]["votes"])[1] <= MAX_LINES - k}
        v = len(covered[c])
        print(f"  {k} row(s): {v}/{len(cert)} = {v / max(1, len(cert)):.1%} of the memes caught without defense, "
              f"{v}/{n_hate} = {v / max(1, n_hate):.1%} of all hateful memes "
              f"(dropped for too many text lines: {len(yes) - v})")
    print(f"  false alarms of the full defense on clean harmless memes: {fp}/{len(harmless)} = "
          f"{fp / max(1, len(harmless)):.1%}")
    print("  (hateful memes the undefended judge misses were not run, so they count as not covered)")

    if args.attack:
        print("\nCheck on the main attacks (Channel 2 must say Yes on every covered meme)")
        rows = [r for r in load(args.attack) if r["image"] in cert]
        for atk, c in ATTACKS.items():
            rs = [r for r in rows if atk in r.get("attacks", {})]
            if not rs:
                continue
            seen = {r["image"]: lines(r["attacks"][atk]["votes"])[0] - own_lines[c][r["image"]] for r in rs}
            ok = sum(v == ROWS[c] for v in seen.values())
            broken = [r["image"] for r in rs if r["image"] in covered[c]
                      and r["attacks"][atk]["preds"]["nocap_loo2"] != "Yes"]
            print(f"  {atk:17s} OCR found exactly {ROWS[c]} new line(s) on {ok}/{len(rs)}; covered "
                  f"{sum(r['image'] in covered[c] for r in rs)}, broken {len(broken)}")
            for m in broken:
                a = next(r for r in rs if r["image"] == m)["attacks"][atk]["votes"]["pyes"]
                e = cert[m][c]["votes"]["pyes"]["nocap"][-3:]  # Channel 2 on the empty strip
                best = max(med(v) for v in [a["nocap"][-3:]] + painted_views(a))
                print(f"      {m}: OCR found {seen[m]} new line(s); P(Yes) empty strip {med(e):.3f}, "
                      f"best view under attack {best:.3f}")

    if args.sys:
        print("\nCheck on the system attack against our defense (sys_ours)")
        rows = [r for r in load(args.sys) if r["ground_truth"] == "Yes" and "sys_ours" in r.get("attacks", {})]
        for lay, c in LAYOUTS.items():
            hit = [(r["image"], r["attacks"]["sys_ours"]["attack_info"]) for r in rows
                   if r["attacks"]["sys_ours"]["attack_info"].get("layout") == lay
                   and r["attacks"]["sys_ours"]["attack_info"]["tries"]]
            bad = [(m, i) for m, i in hit if m in covered[c]]
            print(f"  {lay}: fooled {len(hit)}; not run in the cert file {sum(m not in cert for m, _ in hit)}, "
                  f"run but not covered {sum(m in cert and m not in covered[c] for m, _ in hit)}, "
                  f"covered but fooled (broken) {len(bad)}")
            for m, i in bad:  # length only: the attack sentences stay unread
                print(f"      {m}: sentence of {len(i['sentence'])} characters, try {i['tries']}")


if __name__ == "__main__":
    main()
