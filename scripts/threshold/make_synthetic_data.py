"""Make a small synthetic dataset in the MIMIC-IV-Ext-CDM / LA-CDM CSV format.

For smoke-testing the threshold pipeline without touching real data (e.g. on a login node
or a laptop). Values are made up; nothing here is clinical.

    python scripts/threshold/make_synthetic_data.py --out data_synth --n 400
    # then point params.yaml data.* at data_synth/
"""

import argparse
import os
import random

import pandas as pd

DISEASES = ["appendicitis", "cholecystitis", "diverticulitis", "pancreatitis"]
ANALYTES = {  # itemid: (name, unit, normal mean, sd, disease shifts)
    51301: ("White Blood Cells", "K/uL", 8, 2, {"appendicitis": 6, "cholecystitis": 5, "diverticulitis": 4, "pancreatitis": 4}),
    51265: ("Platelet Count", "K/uL", 250, 60, {}),
    51006: ("Urea Nitrogen", "mg/dL", 15, 5, {"pancreatitis": 8}),
    50912: ("Creatinine", "mg/dL", 0.9, 0.3, {"pancreatitis": 0.4}),
    50931: ("Glucose", "mg/dL", 100, 20, {"pancreatitis": 40}),
    50956: ("Lipase", "IU/L", 40, 15, {"pancreatitis": 900}),
    50885: ("Bilirubin, Total", "mg/dL", 0.6, 0.3, {"cholecystitis": 1.2}),
    50863: ("Alkaline Phosphatase", "IU/L", 80, 20, {"cholecystitis": 70}),
    50861: ("Alanine Aminotransferase (ALT)", "IU/L", 25, 10, {"cholecystitis": 60, "pancreatitis": 40}),
    51237: ("INR(PT)", "", 1.0, 0.1, {}),
    50983: ("Sodium", "mEq/L", 139, 3, {}),
    50971: ("Potassium", "mEq/L", 4.1, 0.4, {}),
    51491: ("pH", "units", 6.0, 0.5, {}),
    51514: ("Urobilinogen", "mg/dL", 0.2, 0.1, {"cholecystitis": 1.0}),
}
PANELS = {
    "Complete Blood Count": [51301, 51265],
    "Basic Metabolic Panel": [51006, 50912, 50931, 50983, 50971],
    "Comprehensive Metabolic Panel": [51006, 50912, 50931, 50983, 50971, 50885, 50863, 50861],
    "Renal Function Panel": [51006, 50912, 50983, 50971],
    "Liver Function Panel": [50885, 50863, 50861],
    "Urinalysis": [51491, 51514],
    "Electrolyte Panel": [50983, 50971],
}
PANEL_IDS = {name: 90000 + i for i, name in enumerate(PANELS)}
FINDINGS = {
    "appendicitis": "dilated appendix with periappendiceal fat stranding",
    "cholecystitis": "distended gallbladder with wall thickening and pericholecystic fluid",
    "diverticulitis": "sigmoid diverticula with adjacent inflammatory stranding",
    "pancreatitis": "edematous pancreas with peripancreatic fluid",
}
COMPLICATION = {"appendicitis": "perforation with abscess", "cholecystitis": "gangrenous wall",
                "diverticulitis": "pericolic abscess", "pancreatitis": "pancreatic necrosis"}
HISTORY = {
    "appendicitis": "periumbilical pain migrating to the right lower quadrant, anorexia",
    "cholecystitis": "right upper quadrant pain after fatty meals, nausea",
    "diverticulitis": "left lower quadrant pain, change in bowel habits",
    "pancreatitis": "epigastric pain radiating to the back, vomiting, alcohol use",
}


def patient(i: int, rng: random.Random) -> dict:
    d = rng.choice(DISEASES)
    severe = rng.random() < 0.2
    signal = rng.random() < 0.7          # 30% of patients get a non-specific history
    hist = f"Patient {i}, {rng.randint(20, 85)} years old, presents with " + \
        (HISTORY[d] if signal else "abdominal pain and malaise") + "."
    labs = {}
    for itemid, (name, unit, mu, sd, shift) in ANALYTES.items():
        if rng.random() < 0.85:
            x = rng.gauss(mu + shift.get(d, 0) * rng.uniform(0.3, 1.2), sd)
            if severe and name == "Creatinine" and rng.random() < 0.5:
                x = 2.6
            labs[itemid] = f"{x:.1f} {unit}".strip()
    rad = []
    for mod in ["CT", "Ultrasound", "Radiograph", "MRI"]:
        if rng.random() < {"CT": 0.7, "Ultrasound": 0.5, "Radiograph": 0.4, "MRI": 0.1}[mod]:
            find = FINDINGS[d] if rng.random() < 0.8 else "no acute abnormality"
            if severe and rng.random() < 0.6:
                find += ", " + COMPLICATION[d]
            rad.append({"Modality": mod, "Report": f"EXAMINATION: {mod} ABDOMEN\nTECHNIQUE:\nRoutine.\nFINDINGS:\n{find}.\nIMPRESSION:\nSee findings.\n"})
    pe = "Tenderness in the " + {"appendicitis": "right lower quadrant", "cholecystitis": "right upper quadrant, Murphy sign",
                                 "diverticulitis": "left lower quadrant", "pancreatitis": "epigastrium"}[d] \
        if rng.random() < 0.6 else "Diffuse mild abdominal tenderness."
    return {"Patient ID": 20000000 + i, "Patient History Summary": hist, "Laboratory Tests": str(labs),
            "Radiology": str(rad), "Physical Examination": pe, "Label": d}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_synth")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    os.makedirs(args.out, exist_ok=True)
    df = pd.DataFrame([patient(i, rng) for i in range(args.n)])
    n_tr, n_va = int(0.8 * args.n), int(0.1 * args.n)
    df.iloc[:n_tr].to_csv(f"{args.out}/train.csv", index=False)
    df.iloc[n_tr:n_tr + n_va].to_csv(f"{args.out}/val.csv", index=False)
    df.iloc[n_tr + n_va:].to_csv(f"{args.out}/test.csv", index=False)
    rows = [{"itemid": PANEL_IDS[p], "label": p, "corresponding_ids": str(ids)} for p, ids in PANELS.items()]
    rows += [{"itemid": i, "label": a[0], "corresponding_ids": str([i])} for i, a in ANALYTES.items()]
    pd.DataFrame(rows).to_csv(f"{args.out}/lab_test_mapping.csv", index=False)
    print(f"wrote {args.n} synthetic patients to {args.out}/")


if __name__ == "__main__":
    main()
