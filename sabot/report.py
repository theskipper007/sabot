"""Turn a results dict into the summary block and the plain-text report."""
from __future__ import annotations


def summarize(results: list[dict]) -> dict:
    ran = [m for m in results if m["verdict"] in ("KILLED", "ESCAPED")]
    by = {}
    for m in ran:
        d = by.setdefault(m["surface"], {"total": 0, "killed": 0, "escaped": 0})
        d["total"] += 1
        d["killed" if m["verdict"] == "KILLED" else "escaped"] += 1
    killed = sum(m["verdict"] == "KILLED" for m in ran)
    esc = [m for m in ran if m["verdict"] == "ESCAPED"]
    return {"mutants_total": len(results), "mutants_run": len(ran), "not_applicable": sum(m["verdict"] == "N/A" for m in results),
            "skipped_budget": [m["id"] for m in results if m["verdict"] == "SKIPPED_BUDGET"],
            "killed": killed, "escaped": len(esc),
            "escape_rate": (len(esc) / len(ran)) if ran else None,
            "escaped_below_mde": [m["id"] for m in esc if m.get("escape_kind") == "below_mde"],
            "escaped_no_drop": [m["id"] for m in esc if m.get("escape_kind") == "no_drop"],
            "by_surface": by}


def report(res: dict) -> str:
    L = []
    b = res["baseline"]
    tag = " [DRY RUN - fake backend, numbers are meaningless]" if res["dry_run"] else ""
    L.append(f"sabot {res['tool']['version']} @ {(res['tool']['commit'] or 'uncommitted')[:10]}{tag}")
    L.append(f"system  : RAG (n={b['rag']['n']}) + tool agent (n={b['agent']['n']}) on {res['models']['system']}, "
             f"HotpotQA distractor/validation rows {res['dataset']['rows'][0]}-{res['dataset']['rows'][1] - 1}")
    L.append("suite   : golden-answer token-F1 >= 0.5 (agent: also must call finish)")
    L.append(f"noise   : k={res['stats']['k']} reruns of the unmutated suite, alpha={res['stats']['alpha']}, "
             f"power={res['stats']['power']}, one-sided")
    for s in ("rag", "agent"):
        x = b[s]
        L.append(f"  {s:5s} mean {x['mean'] * 100:5.1f}%  sigma_run {x['sigma_run'] * 100:4.2f} pts  "
                 f"MDE_run {x['mde_run'] * 100:4.1f} pts  MDE_sample {x['mde_sample'] * 100:4.1f} pts  "
                 f"answer churn between reruns {x['answer_churn_between_reruns'] * 100:.0f}%")
    L.append("")
    L.append(f"{'id':3s} {'surface':9s} {'mutant':48s} {'delta pts':>14s} {'crit':>6s}  verdict   answers changed")
    for m in res["mutants"]:
        if m["verdict"] in ("N/A", "SKIPPED_BUDGET"):
            why = "(not expressible on this backend)" if m["verdict"] == "N/A" else "(spend cap reached)"
            L.append(f"{m['id']:3s} {m['surface']:9s} {m['name'][:48]:48s} {'':>14s} {'':>6s}  {m['verdict']:9s} {why}")
            continue
        ds = "/".join(f"{m['subsuites'][s]['delta'] * 100:+.1f}" for s in m["targets"])
        cr = "/".join(f"{m['subsuites'][s]['critical'] * 100:.1f}" for s in m["targets"])
        ch = "/".join(f"{m['subsuites'][s]['witness']['answers_changed_vs_base0'] * 100:.0f}%" for s in m["targets"])
        v = m["verdict"] + ("*" if m.get("escape_kind") == "below_mde" else "")
        L.append(f"{m['id']:3s} {m['surface']:9s} {m['name'][:48]:48s} {ds:>14s} {cr:>6s}  {v:9s} {ch}")
    s = res["summary"]
    L.append("")
    L.append("model mutants touch both sub-suites (shown rag/agent); killed if either drops (Bonferroni alpha/2).")
    L.append("* = escaped with a real but sub-MDE drop (0 < delta < MDE_run).")
    L.append("")
    for surf, d in s["by_surface"].items():
        L.append(f"  {surf:9s} {d['killed']}/{d['total']} killed")
    if s["mutants_run"]:
        L.append(f"result  : {s['mutants_run']} mutants run, {s['killed']} killed, {s['escaped']} escaped "
                 f"({s['escape_rate'] * 100:.0f}%), {s['not_applicable']} N/A")
        L.append(f"          escaped below MDE: {', '.join(s['escaped_below_mde']) or 'none'}; "
                 f"escaped with no drop at all: {', '.join(s['escaped_no_drop']) or 'none'}")
    L.append(f"resolution: this suite can detect a drop of {b['rag']['mde_run'] * 100:.1f} pts (rag) / "
             f"{b['agent']['mde_run'] * 100:.1f} pts (agent) between runs, and {b['rag']['mde_sample'] * 100:.0f} / "
             f"{b['agent']['mde_sample'] * 100:.0f} pts that would generalise beyond these cases.")
    sp = res["spend"]
    L.append(f"spend   : {sp['api_calls']} calls ({sp['cache_hits']} cached), {sp['input_tokens']:,} in / "
             f"{sp['output_tokens']:,} out tokens, ${sp['usd']:.4f}; wallclock {res['wallclock_s']}s")
    if res["dry_run"]:
        L.append(f"estimate: the same calls on Anthropic would cost about "
                 f"${sp['dry_run_estimated_usd_on_anthropic']:.3f} (chars/4 x 1.3, Haiku 5.5 / Haiku 4.5 prices)")
    return "\n".join(L) + "\n"
