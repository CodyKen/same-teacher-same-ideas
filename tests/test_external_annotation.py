"""Second set of annotators: Cohen's kappa is right; agreement compares the two groups' item labels
(majority on shared items, pass from the majority labels) and names the real items only one group
passes; the human evaluation is scored on the external sheets, pooled over six annotators, and its
follow-up refit on the external labels."""
import shutil

from test_human_eval_followup import fill_sheets, setup

from sameteacher.eval import external_annotation as ea
from sameteacher.eval import human_eval as he


def labels(kept, added, plain="Y"):
    return {"kept": kept, "added": added, "plain": plain}


def test_cohen_kappa():
    assert ea.cohen_kappa(list("YYNN"), list("YYNN")) == 1.0
    # Observed agreement 0.75, chance agreement 0.5 * 0.25 + 0.5 * 0.75 = 0.5.
    assert abs(ea.cohen_kappa(list("YYNN"), list("YNNN")) - 0.5) < 1e-12


def test_agreement_uses_group_majorities_and_lists_one_sided_passes():
    names = ("kept", "added", "plain")
    key = {"F0": {"kind": "real"}, "F1": {"kind": "real"}, "F2": {"kind": "decoy"}, "F3": {"kind": "real"}}
    authors = {
        "F0": {1: labels("Y", "N"), 2: labels("Y", "N"), 3: labels("N", "N")},   # shared: majority passes
        "F1": {1: labels("Y", "N")},
        "F2": {2: labels("N", "Y")},
        "F3": {3: labels("Y", "N")},
    }
    external = {
        "F0": {1: labels("Y", "N"), 2: labels("N", "N"), 3: labels("Y", "N")},   # majority passes too
        "F1": {1: labels("N", "N")},                                             # only the authors pass F1
        "F2": {2: labels("N", "Y")},
        "F3": {3: labels("Y", "N")},
    }
    out = ea.agreement(authors, external, key, names)
    assert out["pass"]["agree"] == 0.75 and out["pass"]["items"] == 4
    assert out["real passed by authors only"] == ["F1"] and out["real passed by external only"] == []
    assert out["per sheet"]["a1"]["items"] == 2 and out["per sheet"]["a2"]["items"] == 2
    assert out["fleiss_kappa, all six"]["items"] == 1
    pooled = ea.pooled_pass(authors, external, key, names, 0.95)["real, passed by both groups"]
    assert pooled["n"] == 3 and abs(pooled["rate"] - 2 / 3) < 1e-12


def test_human_evaluation_on_external_sheets(tmp_path):
    cfg = setup(tmp_path)
    cfg[ea.SECTION] = {"folder": "external", "checks": ["main_pairs"], "followup_refit": True, "ci_level": 0.95}
    he.build(tmp_path, cfg)
    folder = he.check_dir(tmp_path)
    (folder / "external").mkdir()
    for a in (1, 2, 3):
        shutil.copy(folder / f"sheet_a{a}.csv", folder / "external" / f"sheet_a{a}.csv")
    key = ea.read_json(folder / "key_DO_NOT_OPEN.json")
    planted = lambda r: "Y" if key[r["item_id"]]["kind"] == "same" else "N"
    flipped = sorted(i for i in key if key[i]["kind"] == "same")[0]
    fill_sheets(folder, planted)
    fill_sheets(folder / "external", lambda r: "N" if r["item_id"] == flipped else planted(r))
    out = ea.check_result(tmp_path, cfg, "main_pairs")
    # The scores come from the external sheets, where one same pair is N.
    assert abs(out["scores"]["same"]["rate"] - 8 / 9) < 1e-12 and out["scores"]["different"]["rate"] == 0.0
    assert abs(out["agreement"]["same_idea"]["agree"] - 17 / 18) < 1e-12 and out["agreement"]["same_idea"]["Y external"] == 8
    assert out["agreement"]["fleiss_kappa, all six"]["items"] == 18
    # Pooled over six annotators: the flipped pair has three Y of six, every other same pair six.
    assert abs(out["pooled"]["mean share of Y, same"] - 8.5 / 9) < 1e-12 and out["pooled"]["mean share of Y, different"] == 0.0
    assert out["pooled"]["same minus different"]["ci_low"] > 0.75
    assert out["followup"]["labeled pairs"] == {"same": 9, "different": 9}
