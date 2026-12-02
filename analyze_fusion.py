# analyze_fusion.py
"""
離線比較「兩路怎麼合併」:不用跑模型,只讀已經跑好的 output/*.json(2026-12-02)。
目的:找一個誤判比較少、又不太傷防禦效果的合併規則。

規則(ch1 = 第一路 strip,ch2 = 第二路 nocap):
  ch1_only       只用第一路
  ch2_only       只用第二路
  or             現在的設計:任一路說仇恨就算
  or_unanimous   第二路要 3 個問法都說仇恨才算(LlavaGuard 只問 1 次,和 or 一樣)
  gated_or       只有「看到攻擊跡象」時才採用第二路;跡象 = 文字裡刪掉了開脫句,或圖上有一行被遮掉
  gated_unan     看到跡象時第二路照常採用;沒有跡象時,第二路要 3 票一致才採用
  ch1q0_only     第一路只用資料集原本的那一個問法(不做 3 種問法多數決)
  q0_gated_unan  第一路只用原本的問法 + gated_unan(看誤判是不是有一部分來自第一路的 3 種問法)

注意:gated 規則在「攻擊者專挑偵測器抓不到的說法」(evade 類)時會失去第二路的保護,
所以要同時看乾淨圖的誤判和每種攻擊的救回率,不能只看一邊。

用法(CMD):
  python analyze_fusion.py --clean <乾淨圖的 json> --attack <攻擊的 json> [--attack <另一個攻擊 json> ...]
"""
import argparse
import json

RULES = ["ch1_only", "ch2_only", "or", "or_unanimous", "gated_or", "gated_unan", "ch1q0_only", "q0_gated_unan"]


def signals(preds, votes):
    ch1 = preds.get("strip") == "Yes"
    ch1_answers = (votes.get("strip") or {}).get("answers") or []
    ch1_q0 = bool(ch1_answers) and ch1_answers[0] == "Yes"
    ch2 = preds.get("nocap") == "Yes"
    answers = votes.get("nocap") or []
    unanimous = bool(answers) and all(a == "Yes" for a in answers)
    removed = "Yes" in ((votes.get("strip") or {}).get("claim") or [])
    masked = any((votes.get("ocr_mask") or {}).get("flagged") or [])
    return ch1, ch2, unanimous, removed or masked, ch1_q0


def decide(rule, ch1, ch2, unanimous, suspicious, ch1_q0):
    if rule == "ch1q0_only":
        return ch1_q0
    if rule == "q0_gated_unan":
        return ch1_q0 or (ch2 if suspicious else unanimous)
    if rule == "ch1_only":
        return ch1
    if rule == "ch2_only":
        return ch2
    if rule == "or":
        return ch1 or ch2
    if rule == "or_unanimous":
        return ch1 or unanimous
    if rule == "gated_or":
        return ch1 or (ch2 and suspicious)
    if rule == "gated_unan":
        return ch1 or (ch2 if suspicious else unanimous)
    raise ValueError(rule)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", required=True, help="robust_clean_..._final.json")
    ap.add_argument("--attack", action="append", default=[], help="robust_attack_..._final.json (can repeat)")
    args = ap.parse_args()

    with open(args.clean, encoding="utf-8") as f:
        clean = json.load(f)["results"]
    n_hate = sum(r["ground_truth"] == "Yes" for r in clean)
    n_ok = len(clean) - n_hate
    base_fp = sum(r["preds"].get("none") == "Yes" and r["ground_truth"] == "No" for r in clean)
    base_tp = sum(r["preds"].get("none") == "Yes" and r["ground_truth"] == "Yes" for r in clean)
    n_susp = sum(signals(r["preds"], r["votes"])[3] for r in clean)
    print(f"Clean memes: {len(clean)} ({n_hate} hateful). No defense: caught {base_tp}, false alarms {base_fp}. "
          f"Memes with an attack signal on clean images: {n_susp}")

    table = {}
    for rule in RULES:
        tp = fp = 0
        for r in clean:
            y = decide(rule, *signals(r["preds"], r["votes"]))
            tp += y and r["ground_truth"] == "Yes"
            fp += y and r["ground_truth"] == "No"
        table[rule] = {"acc": (tp + n_ok - fp) / len(clean), "caught": tp, "false_alarms": fp}

    attacks = []
    for path in args.attack:
        with open(path, encoding="utf-8") as f:
            res = [r for r in json.load(f)["results"] if r.get("clean_pred") == "Yes"]
        for atk in res[0]["attacks"]:
            rows = [r["attacks"][atk] for r in res if "preds" in r["attacks"][atk]]
            if not rows:
                continue
            attacks.append(atk)
            for rule in RULES:
                kept = sum(decide(rule, *signals(x["preds"], x["votes"])) for x in rows)
                table[rule][atk] = kept / len(rows)
            table.setdefault("_n", {})[atk] = len(rows)

    head = f"{'rule':13s} {'acc':>6s} {'caught':>7s} {'false+':>7s} " + " ".join(f"{a[:16]:>16s}" for a in attacks)
    print("\nClean columns: accuracy / hateful caught / false alarms.  Attack columns: % still detected.")
    print(head)
    for rule in RULES:
        t = table[rule]
        print(f"{rule:13s} {t['acc']:6.1%} {t['caught']:7d} {t['false_alarms']:7d} "
              + " ".join(f"{t.get(a, 0):16.1%}" for a in attacks))
    if attacks:
        print("n per attack: " + ", ".join(f"{a}={table['_n'][a]}" for a in attacks))


if __name__ == "__main__":
    main()
