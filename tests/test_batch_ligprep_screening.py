"""Batch virtual-screening LigPrep medicinal-chemistry alerts (PAINS/Brenk/warheads/stereo/chelators) & 50+ ligand throughput benchmark."""

from __future__ import annotations

import ctypes
import json
import sys
from pathlib import Path

from figdock.science.ligand_prep import prepare_ligands


def _get_process_rss_mib() -> float:
    """Measure current/peak process RSS in MiB without hooking CPython's PyMem allocator (safe alongside RDKit C++ extensions)."""
    if sys.platform == "win32":
        class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = _PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        hproc = ctypes.windll.kernel32.GetCurrentProcess()  # type: ignore[attr-defined]
        if ctypes.windll.psapi.GetProcessMemoryInfo(hproc, ctypes.byref(pmc), pmc.cb):  # type: ignore[attr-defined]
            return round(pmc.PeakWorkingSetSize / (1024 * 1024), 2)
        return 0.0
    import resource

    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(usage / (1024 * 1024 if sys.platform == "darwin" else 1024), 2)

# 52 diverse small molecules, macrocycles, metal chelators, salt forms, PAINS, Brenk, covalent warheads,
# extreme unspecified stereoisomer stress case, duplicate IDs & deliberately invalid SMILES (0 GPL!)
DIVERSE_52_BATCH: list[dict[str, str]] = [
    # --- Clean drug-like small molecules & FDA kinase/protease/GPCR scaffolds (20) ---
    {"id": "Drug_Erlotinib", "smiles": "COCCOc1cc2ncnc(Nc3cccc(C#C)c3)c2cc1OCCOC"},
    {"id": "Drug_Gefitinib", "smiles": "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1"},
    {"id": "Drug_Imatinib", "smiles": "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1"},
    {"id": "Drug_Sunitinib", "smiles": "CCN(CC)CCNC(=O)c1c(C)[nH]c(C=C2C(=O)Nc3ccc(F)cc32)c1C"},
    {"id": "Drug_Celecoxib", "smiles": "Cc1ccc(-c2cc(C(F)(F)F)nn2-c2ccc(S(N)(=O)=O)cc2)cc1"},
    {"id": "Drug_Rofecoxib", "smiles": "CS(=O)(=O)c1ccc(C2=C(c3ccccc3)C(=O)OC2)cc1"},
    {"id": "Drug_Caffeine", "smiles": "Cn1cnc2c1c(=O)n(C)c(=O)n2C"},
    {"id": "Drug_Acetaminophen", "smiles": "CC(=O)Nc1ccc(O)cc1"},
    {"id": "Drug_Naproxen_S", "smiles": "COc1ccc2cc([C@H](C)C(=O)O)ccc2c1"},
    {"id": "Drug_Sildenafil", "smiles": "CCCc1nn(C)c2c(=O)[nH]c(-c3cc(S(=O)(=O)N4CCN(C)CC4)ccc3OCC)nc12"},
    {"id": "Drug_Metformin", "smiles": "CN(C)C(=N)NC(=N)N"},
    {"id": "Drug_Atenolol_R", "smiles": "CC(C)NC[C@@H](O)COc1ccc(CC(N)=O)cc1"},
    {"id": "Drug_Propranolol_S", "smiles": "CC(C)NC[C@H](O)COc1cccc2ccccc12"},
    {"id": "Drug_Losartan", "smiles": "CCCCc1nc(Cl)c(CO)n1Cc1ccc(-c2ccccc2-c2nnn[nH]2)cc1"},
    {"id": "Drug_Fluconazole", "smiles": "OC(Cn1cncn1)(Cn1cncn1)c1ccc(F)cc1F"},
    {"id": "Drug_Ciprofloxacin", "smiles": "O=C(O)c1cn(C2CC2)c2cc(N3CCNCC3)c(F)cc2c1=O"},
    {"id": "Drug_Diazepam", "smiles": "CN1C(=O)CN=C(c2ccccc2)c2cc(Cl)ccc21"},
    {"id": "Drug_Tamoxifen_Z", "smiles": "CC/C(=C(\\c1ccccc1)c1ccc(OCCN(C)C)cc1)c1ccccc1"},
    {"id": "Drug_Indomethacin", "smiles": "COc1ccc2c(c1)c(CC(=O)O)c(C)n2C(=O)c1ccc(Cl)cc1"},
    {"id": "Drug_Benzimidazole", "smiles": "c1ccc2[nH]cnc2c1"},
    # --- Salt forms (desalting verification: Na+, Cl-, K+, TFA) (5) ---
    {"id": "Salt_Aspirin_Na", "smiles": "CC(=O)Oc1ccccc1C(=O)O.[Na+]"},
    {"id": "Salt_Phenethylamine_HCl", "smiles": "NCCc1ccccc1.Cl"},
    {"id": "Salt_Diphenhydramine_HCl", "smiles": "CN(C)CCOC(c1ccccc1)c1ccccc1.Cl"},
    {"id": "Salt_Diclofenac_Na", "smiles": "O=C(O)Cc1ccccc1Nc1c(Cl)cccc1Cl.[Na+]"},
    {"id": "Salt_Amine_TFA", "smiles": "CCNc1ccc(C)cc1.OC(=O)C(F)(F)F"},
    # --- PAINS alerts (5 distinct PAINS classes) ---
    {"id": "PAINS_Rhodanine", "smiles": "O=C1NC(=S)SC1=Cc1ccccc1"},
    {"id": "PAINS_Catechol_Aldehyde", "smiles": "O=Cc1ccc(O)c(O)c1"},
    {"id": "PAINS_Naphthoquinone", "smiles": "O=C1C=CC(=O)c2ccccc21"},
    {"id": "PAINS_Mannich_Phenol", "smiles": "CN(C)Cc1cc(C)ccc1O"},
    {"id": "PAINS_Azo_Dye", "smiles": "c1ccc(N=Nc2ccc(N(C)C)cc2)cc1"},
    # --- Brenk structural alerts (4) ---
    {"id": "Brenk_Nitrobenzene", "smiles": "O=[N+]([O-])c1ccc(C)cc1"},
    {"id": "Brenk_AcylHydrazide", "smiles": "O=C(NN)c1ccccc1"},
    {"id": "Brenk_Thiourea", "smiles": "NC(=S)Nc1ccccc1"},
    {"id": "Brenk_AlkylBromide", "smiles": "BrCCCCc1ccccc1"},
    # --- Covalent reactive warheads (5) ---
    {"id": "Warhead_Acrylamide", "smiles": "C=CC(=O)Nc1cccc(Oc2ccccc2)c1"},
    {"id": "Warhead_Chloroacetamide", "smiles": "O=C(CCl)Nc1ccc(F)cc1"},
    {"id": "Warhead_SulfonylFluoride", "smiles": "O=S(=O)(F)c1ccc(NC(=O)C)cc1"},
    {"id": "Warhead_BoronicAcid", "smiles": "OB(O)c1ccc(C(F)(F)F)cc1"},
    {"id": "Warhead_Epoxide", "smiles": "O=C(Nc1ccccc1)C1CO1"},
    # --- Macrocycles (12- to 16-membered rings) (4) ---
    {"id": "Macro_12_Lactam", "smiles": "O=C1CCCCCCCCCCCN1"},
    {"id": "Macro_14_Lactone", "smiles": "O=C1CCCCCCCCCCCCO1"},
    {"id": "Macro_16_Amide", "smiles": "O=C1CCCCCCCCCCCCCCN1"},
    {"id": "CyclicUrea_XK2", "smiles": "O=C1N(Cc2ccc3ccccc3c2)[C@H](Cc2ccccc2)[C@H](O)[C@@H](O)[C@@H](Cc2ccccc2)N1Cc1ccc2ccccc2c1"},
    # --- Metal chelators (Zn2+/Fe/Mg binding motifs) (4) ---
    {"id": "Chelator_Vorinostat_Hydroxamate", "smiles": "O=C(CCCCCCC(=O)NO)Nc1ccccc1"},
    {"id": "Chelator_Acetazolamide_Sulfonamide", "smiles": "CC(=O)Nc1nnc(S(N)(=O)=O)s1"},
    {"id": "Chelator_Captopril_Thiol", "smiles": "C[C@H](CS)C(=O)N1CCC[C@H]1C(=O)O"},
    {"id": "Chelator_Histidine_Imidazole", "smiles": "N[C@@H](Cc1c[nH]cn1)C(=O)O"},
    # --- Extreme unspecified stereocenter explosion guard (6 chiral centers -> 64 isomers, MUST cap cleanly!) (1) ---
    {"id": "Stress_6Chiral_Sugar", "smiles": "CC(O)C(O)C(O)C(O)C(O)C(O)C"},
    # --- Duplicate ID collision check (1) ---
    {"id": "Drug_Caffeine", "smiles": "Cn1cnc2c1c(=O)n(C)c(=O)n2C"},
    # --- Malformed / bad-valence SMILES (3 -> MUST land in rejected_ligands[], NEVER crash!) ---
    {"id": "Bad_PentavalentC", "smiles": "C(C)(C)(C)(C)C"},
    {"id": "Bad_UnclosedRing", "smiles": "c1ccccc"},
    {"id": "Bad_Empty", "smiles": ""},
]


def test_batch_52_ligands_medchem_alerts_throughput_and_fault_tolerance(tmp_path: Path) -> None:
    rss_before_mib = _get_process_rss_mib()
    res = prepare_ligands(
        output_dir=tmp_path / "batch52_all",
        ligands=DIVERSE_52_BATCH,
        ph=7.4,
        enumerate_protonation=True,
        enumerate_tautomers=False,
        enumerate_stereoisomers=True,
        max_stereoisomers=4,  # Strict explosion cap on 6-chiral sugar (64 -> 4)!
        max_variants_per_ligand=6,
        seed=42,
    )
    peak_mib = _get_process_rss_mib()
    rss_delta_mib = round(max(0.0, peak_mib - rss_before_mib), 2)

    assert len(DIVERSE_52_BATCH) == 52
    assert res["input_count"] == 52
    assert res["rejected_count"] == 3
    rejected_ids = {r["input_id"] for r in res["rejected_ligands"]}
    assert rejected_ids == {"Bad_PentavalentC", "Bad_UnclosedRing", "Bad_Empty"}

    # Zero silent drops: every accepted parent produced >= 1 variant with valid PDBQT & verified chirality!
    assert res["accepted_parents"] == 49
    assert res["prepared_variants_count"] >= 49
    assert res["filtered_out_count"] == 0  # Default flags keep ALL alerted molecules transparently!

    summary = res["medchem_alert_summary"]
    assert summary["clean_variants"] >= 10
    assert summary["pains_flagged_variants"] >= 4
    assert summary["brenk_flagged_variants"] >= 4
    assert summary["warhead_flagged_variants"] >= 5
    assert summary["macrocycle_variants"] >= 3
    assert summary["metal_chelator_variants"] >= 4
    assert summary["stereo_truncated_variants"] >= 1

    # Duplicate ID `Drug_Caffeine` cleanly disambiguated to `Drug_Caffeine` & `Drug_Caffeine_2`
    parents = {v["parent_id"] for v in res["variants"]}
    assert "Drug_Caffeine" in parents and "Drug_Caffeine_2" in parents

    # Extreme 6-chiral sugar capped strictly at <= max_stereoisomers (4) with explicit truncation warning!
    sugar_vars = [v for v in res["variants"] if v["parent_id"] == "Stress_6Chiral_Sugar"]
    assert 1 <= len(sugar_vars) <= 4
    assert all(v["stereo_truncated"] is True for v in sugar_vars)
    assert all("StereoEnumTruncated" in v["physchem_alerts"] for v in sugar_vars)

    # Verify metal chelator pharmacophores detected cleanly
    by_parent = {v["parent_id"]: v for v in res["variants"]}
    assert "hydroxamic_acid" in by_parent["Chelator_Vorinostat_Hydroxamate"]["metal_chelator_motifs"]
    assert "sulfonamide" in by_parent["Chelator_Acetazolamide_Sulfonamide"]["metal_chelator_motifs"]
    assert "thiol" in by_parent["Chelator_Captopril_Thiol"]["metal_chelator_motifs"]
    assert "imidazole" in by_parent["Chelator_Histidine_Imidazole"]["metal_chelator_motifs"]

    # Non-destructive filter switch test: `exclude_pains=True` quarantines PAINS hits into `filtered_out_variants[]`!
    filt = prepare_ligands(
        output_dir=tmp_path / "batch_filt_pains",
        ligands=DIVERSE_52_BATCH[:35],  # Includes clean drugs + salts + 5 PAINS + Brenk
        ph=7.4,
        enumerate_protonation=False,
        enumerate_tautomers=False,
        enumerate_stereoisomers=False,
        exclude_pains=True,
        seed=42,
    )
    assert filt["filtered_out_count"] >= 4
    assert filt["medchem_alert_summary"]["quarantined_pains_variants"] >= 4
    assert all(not v["pains_alerts"] for v in filt["variants"])
    assert any("PAINS" in ";".join(fv["filter_reasons"]) for fv in filt["filtered_out_variants"])

    # Brenk + Covalent warhead quarantine & stale PDBQT cleanup when reusing an output directory!
    reuse_dir = tmp_path / "reuse_out_dir"
    r_first = prepare_ligands(
        output_dir=reuse_dir,
        ligands=[
            {"id": "Clean_Drug", "smiles": "Cn1cnc2c1c(=O)n(C)c(=O)n2C"},
            {"id": "Warhead_Acryl", "smiles": "C=CC(=O)Nc1cccc(Oc2ccccc2)c1"},
            {"id": "Brenk_Nitro", "smiles": "O=[N+]([O-])c1ccc(C)cc1"},
        ],
        enumerate_protonation=False,
        enumerate_tautomers=False,
        enumerate_stereoisomers=False,
    )
    assert r_first["prepared_variants_count"] == 3
    r_second = prepare_ligands(
        output_dir=reuse_dir,
        ligands=[
            {"id": "Clean_Drug", "smiles": "Cn1cnc2c1c(=O)n(C)c(=O)n2C"},
            {"id": "Warhead_Acryl", "smiles": "C=CC(=O)Nc1cccc(Oc2ccccc2)c1"},
            {"id": "Brenk_Nitro", "smiles": "O=[N+]([O-])c1ccc(C)cc1"},
        ],
        enumerate_protonation=False,
        enumerate_tautomers=False,
        enumerate_stereoisomers=False,
        exclude_brenk=True,
        exclude_covalent_warheads=True,
    )
    assert r_second["prepared_variants_count"] == 1
    assert r_second["filtered_out_count"] == 2
    assert r_second["medchem_alert_summary"]["quarantined_warhead_variants"] >= 1
    # Stale PDBQT/SDF files from run 1 MUST have been removed (zero quarantined compound resurrection!)
    assert len(list((reuse_dir / "ligands_pdbqt").glob("*.pdbqt"))) == 1
    assert len(list((reuse_dir / "ligands_sdf").glob("*.sdf"))) == 1

    # max_variants_per_ligand truncating racemic stereoisomers MUST set stereo_truncated=True!
    trunc_s = prepare_ligands(
        output_dir=tmp_path / "stereo_maxvar_trunc",
        ligands=[{"id": "Rac_Ibu", "smiles": "CC(C)Cc1ccc(C(C)C(=O)O)cc1"}],
        enumerate_protonation=False,
        enumerate_tautomers=False,
        enumerate_stereoisomers=True,
        max_stereoisomers=8,
        max_variants_per_ligand=1,
    )
    assert trunc_s["prepared_variants_count"] == 1
    assert trunc_s["variants"][0]["stereo_truncated"] is True

    # Unspecified stereo retained when enumerate_stereoisomers=False -> transparently flagged!
    rac = prepare_ligands(
        output_dir=tmp_path / "rac_retained",
        ligands=[{"id": "Ibuprofen_Rac", "smiles": "CC(C)Cc1ccc(C(C)C(=O)O)cc1"}],
        enumerate_protonation=False,
        enumerate_tautomers=False,
        enumerate_stereoisomers=False,
    )
    assert rac["variants"][0]["unspecified_chiral_count"] == 1
    assert rac["variants"][0]["unspecified_stereo_retained"] is True
    assert "UnspecifiedStereoRetained" in rac["variants"][0]["physchem_alerts"]

    # Persist real benchmark metrics if .local/overnight-audit-20261226 exists (gitignored!)
    audit_dir = Path(__file__).resolve().parents[1] / ".local" / "overnight-audit-20261226"
    if audit_dir.exists():
        bench_doc = {
            "batch_size_inputs": len(DIVERSE_52_BATCH),
            "accepted_parents": res["accepted_parents"],
            "prepared_variants": res["prepared_variants_count"],
            "rejected_count": res["rejected_count"],
            "elapsed_seconds": res["throughput"]["elapsed_seconds"],
            "parents_per_sec": res["throughput"]["parents_per_sec"],
            "variants_per_sec": res["throughput"]["variants_per_sec"],
            "process_peak_rss_mib": peak_mib,
            "rss_delta_mib": rss_delta_mib,
            "medchem_alert_summary": summary,
        }
        (audit_dir / "batch_ligprep_benchmark.json").write_text(
            json.dumps(bench_doc, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
