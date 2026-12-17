"""
Generate aunp_synthesis_realistic_v2.csv.

Why a v2
--------
In v1 (transformerdatgen.py), reaction temperature never entered any output and reaction
time was drawn but never used; pH reached only zeta potential and drug loading. Particle
size was a route constant plus Gaussian noise, so a four-row lookup table on the route
matched the neural models. The manuscript nevertheless describes temperature, time and pH
as size and polydispersity levers. v2 implements those described effects and changes
nothing else: same columns, same routes and reagents, same biomedical rules, same success
rule and threshold.

What v2 adds, per route (directions from the synthesis literature, magnitudes chosen so
the process effect is comparable to the route-level noise rather than swamping it):

  * Temperature. Turkevich and polyol: hotter means faster nucleation, so smaller and
    tighter particles. Brust-Schiffrin: colder gives smaller thiol-capped cores.
    Seed-mediated: colder growth gives longer rods (higher aspect ratio).
  * Time. Every route: longer reactions ripen (Ostwald), so size grows with the log of
    time relative to the route's nominal time, and PDI drifts up. The time range is
    widened from +-20% to 0.6x-1.8x nominal so the variable actually varies.
  * pH. Turkevich: higher pH within 5-7 gives smaller particles (citrate deprotonation
    raises nucleation). Seed-mediated: lower pH slows ascorbic-acid reduction and gives
    longer rods.
  * Aspect ratio of nanorods is no longer a free uniform draw; it follows temperature and
    pH as above, plus noise.

Run:
    python generate_dataset_v2.py
"""
import numpy as np
import pandas as pd

SEED = 42
N_SAMPLES = 20000
OUT = "aunp_synthesis_realistic_v2.csv"

MORPHOLOGIES = ['nanosphere', 'nanorod', 'nanocube', 'nanoplate', 'nanostar']
METHODS = ["Turkevich", "Seed-Mediated", "Brust-Schiffrin", "Polyol"]

rng = np.random.default_rng(SEED)


def reducer_effect(reducer):
    """Unchanged from v1."""
    if reducer == "NaBH4":
        return {'time_factor': rng.uniform(0.3, 0.6), 'size_base_mod': rng.uniform(-10, -5), 'pdi_mod': 0.08}
    if reducer == "ascorbic_acid":
        return {'time_factor': rng.uniform(0.6, 0.9), 'size_base_mod': rng.uniform(-5, 0), 'pdi_mod': 0.03}
    if reducer == "ethylene_glycol":
        return {'time_factor': rng.uniform(0.5, 0.8), 'size_base_mod': rng.uniform(5, 15), 'pdi_mod': 0.05}
    return {'time_factor': 1.0, 'size_base_mod': 0.0, 'pdi_mod': 0.0}


def stabilizer_effect(stabilizer, pH):
    """Unchanged from v1."""
    e = {'size_add': 0.0, 'zeta_base': 0.0, 'morphology_boost': {}}
    if stabilizer == "PVP":
        e.update(size_add=rng.uniform(3, 8), zeta_base=rng.uniform(-15, -5),
                 morphology_boost={'nanocube': 15, 'nanosphere': 5, 'nanoplate': 10})
    elif stabilizer == "citrate":
        e.update(size_add=rng.uniform(1, 4), zeta_base=rng.uniform(-50, -30),
                 morphology_boost={'nanosphere': 20})
    elif stabilizer == "CTAB":
        e.update(size_add=rng.uniform(2, 6), zeta_base=rng.uniform(30, 60),
                 morphology_boost={'nanorod': 25})
    elif stabilizer == "TOAB":
        e.update(size_add=rng.uniform(1, 3), zeta_base=rng.uniform(20, 50),
                 morphology_boost={'nanosphere': 5, 'nanorod': 10})
    if pH < 6:
        e['zeta_base'] += rng.uniform(5, 15)
    elif pH > 8:
        e['zeta_base'] -= rng.uniform(5, 15)
    return e


ROUTES = {  # unchanged from v1
    "Turkevich":       dict(reducer='citrate', stabilizer='citrate', temp=(90, 100), time_base=15,
                            size_base=18, pdi_base=0.15, pH=(5, 7)),
    "Seed-Mediated":   dict(reducer='ascorbic_acid', stabilizer='CTAB', temp=(25, 40), time_base=120,
                            size_base=40, pdi_base=0.20, pH=(2, 4)),
    "Brust-Schiffrin": dict(reducer='NaBH4', stabilizer='TOAB', temp=(0, 25), time_base=60,
                            size_base=5, pdi_base=0.25, pH=(8, 11)),
    "Polyol":          dict(reducer='ethylene_glycol', stabilizer='PVP', temp=(140, 200), time_base=45,
                            size_base=80, pdi_base=0.18, pH=(7, 9)),
}

# v2: process effects. zT, zpH in [-1, 1] are positions within the route's own range;
# zt = ln(time / nominal time) is the ripening coordinate.
#                    size: zT    zpH   zt     pdi: zT    zt
PROCESS = {
    "Turkevich":       (-6.0, -4.0,  5.0,       -0.03, 0.03),
    "Seed-Mediated":   (-2.0,  0.0,  8.0,        0.00, 0.03),
    "Brust-Schiffrin": ( 2.0,  0.0,  2.0,        0.02, 0.02),
    "Polyol":          (-12.0, 0.0,  8.0,       -0.03, 0.03),
}


def biomedical(size, zeta, stabilizer, morphology, pH, pdi):
    """Unchanged from v1."""
    loading = 45 - size / 4 + 10 * (1 - pdi)
    if stabilizer in ('PEG', 'PVP'):
        loading += 10
    if morphology == 'nanocube':
        loading += 8
    loading -= abs(pH - 7) * 2
    loading = float(np.clip(loading + rng.normal(0, 2), 5, 98))

    targeting = 55 - abs(zeta / 4) - size / 6
    if stabilizer == 'PEG':
        targeting += 25
    if morphology == 'nanostar':
        targeting += 15
    targeting = float(np.clip(targeting + rng.normal(0, 2), 5, 98))

    cyto = 15 + abs(zeta / 5) + size / 12
    if stabilizer == 'CTAB':
        cyto += 35
    elif stabilizer in ('PEG', 'citrate'):
        cyto -= 12
    cyto = float(np.clip(cyto + rng.normal(0, 2), 2, 95))
    return loading, targeting, cyto


def one_record():
    method = METHODS[rng.integers(len(METHODS))]
    r = ROUTES[method]
    pH = rng.uniform(*r['pH'])
    temperature = rng.uniform(*r['temp'])
    red = reducer_effect(r['reducer'])
    stab = stabilizer_effect(r['stabilizer'], pH)

    nominal_time = r['time_base'] * red['time_factor']
    time = nominal_time * rng.uniform(0.6, 1.8)                       # v2: wider range

    zT = 2 * (temperature - r['temp'][0]) / (r['temp'][1] - r['temp'][0]) - 1
    zpH = 2 * (pH - r['pH'][0]) / (r['pH'][1] - r['pH'][0]) - 1
    zt = np.log(time / nominal_time)
    kT, kpH, kt, pT, pt = PROCESS[method]

    weights = np.ones(len(MORPHOLOGIES))
    for morph, boost in stab['morphology_boost'].items():
        weights[MORPHOLOGIES.index(morph)] += boost
    if method == 'Polyol':
        weights[MORPHOLOGIES.index('nanoplate')] += 5
    morphology = MORPHOLOGIES[rng.choice(len(MORPHOLOGIES), p=weights / weights.sum())]

    size = (r['size_base'] + red['size_base_mod'] + stab['size_add']
            + kT * zT + kpH * zpH + kt * zt                            # v2: process effects
            + rng.normal(0, 5))
    size = max(2.0, size)

    pdi = r['pdi_base'] + red['pdi_mod'] + pT * zT + pt * zt + rng.normal(0, 0.05)
    pdi = float(np.clip(pdi, 0.05, 0.5))

    if morphology == 'nanorod':
        if method == 'Seed-Mediated':                                  # v2: AR follows T and pH
            ar = 3.75 - 0.8 * zT - 0.5 * zpH + rng.normal(0, 0.35)
        else:
            ar = 3.75 - 0.4 * zT + rng.normal(0, 0.5)
        aspect_ratio = float(np.clip(ar, 2.5, 5.0))
        width = size / aspect_ratio
    else:
        aspect_ratio, width = 1.0, size

    zeta = stab['zeta_base'] + rng.normal(0, 5)
    loading, targeting, cyto = biomedical(size, zeta, r['stabilizer'], morphology, pH, pdi)

    s = targeting / 10 + loading / 10 - cyto / 15 - pdi * 10              # unchanged rule
    if size > 100:
        s -= 5
    success = int(s > 6.0)

    return ['HAuCl4', r['reducer'], r['stabilizer'], morphology, temperature, time, pH,
            size, width, aspect_ratio, pdi, zeta, loading, targeting, cyto, success]


COLUMNS = ['Precursor', 'Reducer', 'Stabilizer', 'Morphology',
           'Temperature_C', 'Time_min', 'pH',
           'Particle_Size_nm', 'Particle_Width_nm', 'Aspect_Ratio', 'PDI', 'Zeta_Potential_mV',
           'Drug_Loading_Efficiency', 'Targeting_Efficiency', 'Cytotoxicity',
           'Successful_Treatment']

if __name__ == "__main__":
    df = pd.DataFrame([one_record() for _ in range(N_SAMPLES)], columns=COLUMNS)
    df.to_csv(OUT, index=False)
    print("wrote %s: %d records, success rate %.1f%%"
          % (OUT, len(df), 100 * df.Successful_Treatment.mean()))
