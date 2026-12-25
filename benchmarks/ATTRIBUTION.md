# FigDock Public Benchmark Structures Attribution

All coordinate files stored in `benchmarks/` are public experimental macromolecular structures released by the **RCSB Protein Data Bank (wwPDB)** under the **CC0 1.0 Universal (Public Domain Dedication)** license (`https://www.rcsb.org/pages/usage-policy`).

| PDB ID | Target & Complex | Native Ligand / Cofactor | Role in FigDock Benchmarks |
| :--- | :--- | :--- | :--- |
| `1M17` | Human EGFR Tyrosine Kinase Domain | `AQ4` (Erlotinib) | Kinase receptor prep + live AutoDock Vina redocking RMSD ≤ 2.0 Å + PoseBusters PASS |
| `3HTB` | T4 Lysozyme L99A Engineered Cavity | `JZ4` (2-propylphenol) | Classic hydrophobic cavity prep + live AutoDock Vina redocking RMSD ≤ 2.0 Å + PoseBusters PASS |
| `1A4G` | Influenza Neuraminidase | `ZMR` (Zanamivir) + `CA` metal | Polar/charged pocket & catalytic `CA` ion preservation test |
| `1HVR` | HIV-1 Protease | `XK2` (cyclic urea inhibitor) | Symmetric homodimer interface + macrocycle/cyclic ligand prep & pocket box |
| `1A3N` | Human Deoxyhemoglobin | `HEM` (Heme cofactor with `FE`) | Multi-chain tetramer + explicit `HEM` cofactor & metal preservation verification (zero silent metal/cofactor stripping!) |

> Zero proprietary, non-commercial (`CycPeptMPDB`), or copyleft (`Unimod`) datasets are included.
