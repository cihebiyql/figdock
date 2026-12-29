# FigDock Public Benchmark Structures Attribution

All coordinate files stored in `benchmarks/` and `src/figdock/benchmarks/` are public experimental macromolecular structures released by the **RCSB Protein Data Bank (wwPDB)** under the **CC0 1.0 Universal (Public Domain Dedication)** license (`https://www.rcsb.org/pages/usage-policy`).

| PDB ID | Target & Complex | Native Ligand / Cofactor | Role in FigDock Benchmarks |
| :--- | :--- | :--- | :--- |
| `1M17` | Human EGFR Tyrosine Kinase Domain | `AQ4` (Erlotinib, 10 rotatable bonds) | Flexible kinase receptor prep + live AutoDock Vina redocking RMSD ≤ 2.0 Å + PoseBusters PASS + Boltz-2 1-based index |
| `3HTB` | T4 Lysozyme L99A Engineered Cavity | `JZ4` (2-propylphenol) | Hydrophobic/polar cavity prep + buffer filtering (`PO4`/`BME`) + live Vina redocking RMSD ≤ 2.0 Å + PoseBusters PASS |
| `1AZM` | Human Carbonic Anhydrase II | `AZM` (Acetazolamide) + Catalytic `ZN`²⁺ | Catalytic `Zn²⁺` metalloenzyme protection + automatic Zn-HIS (`HIE`/`HID`) protonation lock + live Vina redocking |
| `1A4G` | Influenza Neuraminidase | `ZMR` (Zanamivir, zwitterion) + Catalytic `CA`²⁺ | Polar charged pocket + catalytic `CA` ion preservation + live Vina redocking |
| `1HVR` | HIV-1 Protease Homodimer | `XK2` (cyclic urea inhibitor, 46 heavy atoms) | Symmetric homodimer interface + large cyclic inhibitor prep + live Vina redocking |
| `1A3N` | Human Deoxyhemoglobin Tetramer | `HEM` (4x Heme cofactor with `FE`) | Multi-chain tetramer + explicit `HEM` aromatic `A` / `FE` preservation + proximal His metal-lock verification |

> Zero proprietary, non-commercial (`CycPeptMPDB`), or copyleft (`Unimod`) datasets are included.
