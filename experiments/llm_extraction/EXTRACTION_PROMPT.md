# Extraction instructions (fixed; used verbatim for every paper)

You are extracting gold nanoparticle syntheses and their measured outcomes from excerpts of
open-access papers. Each input file starts with `DOI: ...` and then contains verbatim text
from the paper. Extract only what the text states. Never infer, convert, or fill in values
from general knowledge; leave a field `null` when the text does not give it.

## Evidence rule (most important)

Every numeric value you report must have an `evidence` string that is copied **exactly,
character for character**, from the input text (a short span, 5 to 40 words, that contains the
number). The evidence is checked automatically against the input. A value whose evidence is
not found verbatim in the input, or whose number does not appear in its evidence, is discarded.
Do not fix typos, spacing or symbols in evidence; copy them as they are.

## What counts as a synthesis

A synthesis is one recipe that produces gold particles (cores, seeds, or final particles).
Record seeds and growth steps as separate syntheses and link a growth step to its seed with
`uses_seed_from`. Ignore syntheses of other materials (silver, silica, iron oxide) except as
shells or coatings on gold, which go in `post_synthesis_modification`. If a paper only says
particles were "prepared as described previously" or bought commercially, record it with
`source: "cited"` or `source: "commercial"` and no recipe.

## Output

Write one JSON file per input, same base name, `.json`, with this structure:

```json
{
  "doi": "10.xxxx/....",
  "syntheses": [
    {
      "id": "S1",
      "source": "described" | "cited" | "commercial",
      "route": "Turkevich" | "Citrate-NaBH4" | "Seed-Mediated (CTAB rods)" | "Seed-Mediated (spheres)" |
               "Brust-Schiffrin" | "Polyol" | "Other",
      "route_reason": "one short phrase",
      "uses_seed_from": null | "S1",
      "reagents": [
        {"role": "gold" | "reducer" | "stabilizer" | "surfactant" | "shape_director" | "seed" | "pH" | "solvent" | "other",
         "name": "HAuCl4",
         "volume_mL": 50, "concentration_mM": 1.0, "concentration_pct_wv": null, "amount_mmol": null, "mass_mg": null,
         "evidence": "verbatim span"}
      ],
      "temperature_C": {"value": 100, "evidence": "verbatim span"} | {"value": null, "boiling_or_reflux": true, "evidence": "..."} | null,
      "time_min": {"value": 15, "evidence": "verbatim span"} | null,
      "pH": {"value": 6.5, "evidence": "verbatim span"} | null,
      "product": {
        "shape": "sphere" | "rod" | "plate" | "cube" | "star" | "cluster" | "shell" | "other" | null,
        "tem_diameter_nm": {"value": 13.2, "sd": 1.1, "evidence": "verbatim span"} | null,
        "rod_length_nm": {...} | null,
        "rod_width_nm": {...} | null,
        "hydrodynamic_nm": {"value": 18, "evidence": "..."} | null,
        "zeta_mV": {"value": -35, "evidence": "..."} | null,
        "spr_nm": {"value": 520, "evidence": "..."} | null
      },
      "post_synthesis_modification": "PEG coating" | null
    }
  ],
  "drug_loading": [
    {"drug": "doxorubicin",
     "carrier_synthesis_id": "S2" | null,
     "metric": "loading_content_pct" | "loading_efficiency_pct" | "encapsulation_efficiency_pct" | "other",
     "definition_given": "verbatim definition if the paper states one, else null",
     "value": 12.5,
     "particle_size_nm": 30 | null,
     "surface_chemistry": "PEG-thiol, then DOX via hydrazone" | null,
     "evidence": "verbatim span"}
  ],
  "notes": "anything that made extraction ambiguous"
}
```

## Units

Report numbers in the units named in the field (mL, mM, mmol, mg, °C, min, nm, mV, %).
Convert only simple unit prefixes that the text states explicitly (e.g. "500 µL" -> 0.5 mL,
"2 h" -> 120 min, "1 wt%" stays in `notes` unless a molarity is given). The evidence must still
quote the original text. Molar ratios are computed later by a script; do not compute them.

## Rules for concentrations, conditions and shape

* A solution given as a percentage ("1% sodium citrate", "1 wt%") goes in `concentration_pct_wv`
  as the number (1). Do not convert it to molar; the script does that.
* Scientific notation ("1.3 × 10−4 M") may be converted to mM (0.13), with the original as evidence.
* If heating has several stages (e.g. "1 min at high power, then 5 min at medium"), set
  `time_min` to null and describe the stages in `notes`, unless the text states a total.
* Set `shape` only when the text names it (spheres, rods, nanoparticles described as spherical,
  "quasi-spherical", etc.). A bare diameter does not imply a sphere; use null.

## Rules for sizes

* `tem_diameter_nm` only for sizes measured by TEM or SEM (or stated as core/particle diameter
  without "hydrodynamic"/"DLS"). DLS sizes go in `hydrodynamic_nm`.
* If a size belongs to a different particle (a seed, a shell-coated particle, another
  material), attach it to that synthesis or omit it.
* If several sizes are reported for several samples, create one synthesis per sample when the
  text gives the recipe differences, and say so in `notes`.
