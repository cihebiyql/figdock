"""Adversarial tests for FigDock's full-stack CI license/IP/binary gate, SQLite JobStore & ComputeBackend."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

from figdock.jobs.compute_backend import ComputeBackend, detect_compute_capabilities
from figdock.jobs.store import JobStore

REPO_ROOT = Path(__file__).resolve().parents[1]
GATE_SCRIPT = REPO_ROOT / "packaging" / "collect_third_party_notices.py"
POLICY_FILE = REPO_ROOT / "packaging" / "license_ci_policy.json"


def _load_gate_module() -> Any:
    spec = importlib.util.spec_from_file_location("figdock_license_gate", GATE_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load gate script at {GATE_SCRIPT}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["figdock_license_gate"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_real_figdock_python_and_source_gate_passes() -> None:
    gate = _load_gate_module()
    report, _, _ = gate.run_full_compliance_audit(root=REPO_ROOT, policy_path=POLICY_FILE, skip_npm=True)
    assert report.ok, f"Unexpected compliance violations: {[v.format() for v in report.violations]}"
    assert report.python_checked >= 15
    assert report.source_files_checked >= 3


@pytest.mark.parametrize(
    "blocked_pkg",
    [
        "molscrub",
        "openbabel",
        "openbabel-wheel",
        "gnina",
        "smina",
        "plip",
        "arpeggio",
        "primer3-py",
        "foldseek",
        "antpack",
        "riot-na",
        "abpred",
        "py50",
        "anabel",
        "moltenprot",
        "dsfworld",
        "pyrosetta",
        "foldx",
    ],
)
def test_gate_blocks_all_blacklisted_packages(blocked_pkg: str) -> None:
    gate = _load_gate_module()
    policy = gate.load_policy(POLICY_FILE)
    report = gate.AuditReport()
    gate.audit_python_dependencies(
        policy=policy,
        report=report,
        synthetic_requirements=[f"{blocked_pkg}>=0.1.0"],
        synthetic_dists=[{"name": blocked_pkg, "version": "1.0.0", "license": "MIT"}],
    )
    assert not report.ok
    assert any(v.code == "BLOCKED-PKG" for v in report.violations)


@pytest.mark.parametrize(
    "bad_req,bad_ver,pkg",
    [
        ("mdanalysis>=2.7.0", "2.7.0", "mdanalysis"),
        ("mdanalysis>2.7.99", "2.7.995", "mdanalysis"),
        ("pdb2pqr>=2.1.1", "2.1.1", "pdb2pqr"),
        ("meeko>=0.5.0", "0.5.0", "meeko"),
        ("meeko", "0.5.1", "meeko"),
    ],
)
def test_gate_enforces_exact_version_floors(bad_req: str, bad_ver: str, pkg: str) -> None:
    gate = _load_gate_module()
    policy = gate.load_policy(POLICY_FILE)
    report = gate.AuditReport()
    gate.audit_python_dependencies(
        policy=policy,
        report=report,
        synthetic_requirements=[bad_req],
        synthetic_dists=[{"name": pkg, "version": bad_ver, "license": "LGPL-2.1-only"}],
    )
    assert not report.ok
    assert any(v.code == "VERSION-FLOOR" for v in report.violations)


def test_gate_accepts_compliant_yellow_wheels() -> None:
    gate = _load_gate_module()
    policy = gate.load_policy(POLICY_FILE)
    report = gate.AuditReport()
    gate.audit_python_dependencies(
        policy=policy,
        report=report,
        synthetic_requirements=["gemmi>=0.6.6", "meeko>=0.6.0", "pdb2pqr>=3.0.0", "mdanalysis>=2.8.0"],
        synthetic_dists=[
            {"name": "gemmi", "version": "0.7.5", "license": "MPL-2.0"},
            {"name": "meeko", "version": "0.9.0", "license": "LGPL-2.1-only"},
            {"name": "pdb2pqr", "version": "3.8.0", "license": "BSD-3-Clause"},
            {"name": "mdanalysis", "version": "2.11.0", "license": "LGPL-3.0-or-later"},
        ],
    )
    assert report.ok, [v.format() for v in report.violations]


@pytest.mark.parametrize(
    "bad_license",
    [
        "GPL-3.0-only",
        "GPL-2.0-or-later",
        "AGPL-3.0-only",
        "CC-BY-NC-4.0",
        "Academic Software License",
        "NO-LICENSE",
        "",
        "MIT AND GPL-3.0-only",
    ],
)
def test_gate_blocks_disallowed_spdx_expressions(bad_license: str) -> None:
    gate = _load_gate_module()
    policy = gate.load_policy(POLICY_FILE)
    report = gate.AuditReport()
    gate.audit_python_dependencies(
        policy=policy,
        report=report,
        synthetic_requirements=["evilpkg>=1.0"],
        synthetic_dists=[{"name": "evilpkg", "version": "1.0.0", "license": bad_license}],
    )
    assert not report.ok
    assert any(v.code in ("DENIED-LICENSE", "UNAPPROVED-LICENSE") for v in report.violations)


def test_gate_blocks_npm_dev_and_types_gpl_bypass() -> None:
    gate = _load_gate_module()
    policy = gate.load_policy(POLICY_FILE)
    report = gate.AuditReport()
    synthetic_lock = {
        "packages": {
            "node_modules/good-lib": {"version": "1.0.0", "license": "MIT"},
            "node_modules/sneaky-dev": {"version": "2.0.0", "license": "GPL-3.0-only", "dev": True},
            "node_modules/@types/sneaky-agpl": {"version": "1.0.0", "license": "AGPL-3.0-only", "dev": True},
        }
    }
    gate.audit_npm_dependencies(policy=policy, report=report, synthetic_lock=synthetic_lock)
    assert not report.ok
    targets = {v.target for v in report.violations}
    assert "sneaky-dev@2.0.0" in targets
    assert "@types/sneaky-agpl@1.0.0" in targets


def test_gate_blocks_source_imports_patent_and_gpl_binary_bundling(tmp_path: Path) -> None:
    gate = _load_gate_module()
    policy = gate.load_policy(POLICY_FILE)
    src = tmp_path / "src"
    bench = tmp_path / "benchmarks"
    tests_d = tmp_path / "tests"
    dist_d = tmp_path / "dist"
    for d in (src, bench, tests_d, dist_d):
        d.mkdir()

    (src / "bad_imports.py").write_text(
        "import molscrub\nimport openbabel\nimport importlib\nimportlib.import_module('smina')\n",
        encoding="utf-8",
    )
    (src / "bad_sap.py").write_text("def compute_sap(atoms):\n    return 0.0\n", encoding="utf-8")
    (src / "bad_data.py").write_text('DB = "CycPeptMPDB_v1.2"\nMODEL = "protenix_v2"\n', encoding="utf-8")
    # Adversarial binary bypass cases (P0-6): benchmarks/obabel, tests/gnina1.12.exe, versioned libopenbabel.so.7, ELF-magic file, and wheel archive!
    (bench / "obabel").write_bytes(b"\x7fELF_FAKE_OBABEL")
    (tests_d / "gnina1.12.exe").write_bytes(b"MZ_FAKE_GNINA")
    (src / "libopenbabel.so.7").write_bytes(b"\x7fELF_FAKE_SO7")
    (bench / "obconformer.dat").write_bytes(b"\x7fELF_DISGUISED")

    import zipfile

    with zipfile.ZipFile(dist_d / "evil-0.1.0-py3-none-any.whl", "w") as zf:
        zf.writestr("figdock/obabel.exe", b"MZ_FAKE")

    report = gate.AuditReport()
    gate.audit_source_tree(src, report, policy=policy, repo_root=tmp_path, binary_scan_root=tmp_path)
    gate.audit_distribution_archives(dist_d, report)
    assert not report.ok
    codes = {v.code for v in report.violations}
    assert "BLOCKED-IMPORT" in codes
    assert "PATENT-SAP-US9922164B2" in codes
    assert "DATA-CYCPEPTMPDB-NC" in codes
    assert "WEIGHTS-PROTENIX-V2" in codes
    bin_targets = {v.target.replace("\\", "/") for v in report.violations if v.code == "BINARY-NO-GPL-BUNDLING"}
    assert "benchmarks/obabel" in bin_targets
    assert "tests/gnina1.12.exe" in bin_targets
    assert "src/libopenbabel.so.7" in bin_targets
    assert "benchmarks/obconformer.dat" in bin_targets
    assert any("evil-0.1.0-py3-none-any.whl:figdock/obabel.exe" in t for t in bin_targets)


def test_codex_p0_3_unverified_declared_dynamic_import_wasm_zip_tar_and_corrupt_archive(tmp_path: Path) -> None:
    gate = _load_gate_module()
    policy = gate.load_policy(POLICY_FILE)

    # 1. Fail closed on undeclared/unverified package absent from installed dists
    rep_decl = gate.AuditReport()
    gate.audit_python_dependencies(
        policy=policy,
        report=rep_decl,
        synthetic_requirements=["optional-evil>=1.0"],
        synthetic_dists=[],
    )
    assert not rep_decl.ok
    assert any(v.code == "UNVERIFIED-DECLARED-PKG" for v in rep_decl.violations)

    # 2. Catch JS dynamic `await import('openbabel')`, Python `__import__('molscrub')`, static_ui dynamic import,
    #    WASM magic in .tar, .zip binary, and corrupt .whl fail-closed!
    src = tmp_path / "src"
    static_ui = tmp_path / "src" / "figdock" / "static_ui"
    dist_d = tmp_path / "dist"
    for d in (src, static_ui, dist_d):
        d.mkdir(parents=True, exist_ok=True)

    (src / "dyn.ts").write_text("async function f() { return await import('openbabel'); }\n", encoding="utf-8")
    (src / "dyn.py").write_text("m = __import__('molscrub')\n", encoding="utf-8")
    (static_ui / "bundle.js").write_text("const x = import('openbabel');\n", encoding="utf-8")

    import io
    import tarfile
    import zipfile

    with zipfile.ZipFile(dist_d / "sneaky.zip", "w") as zf:
        zf.writestr("bin/obabel.exe", b"MZ_FAKE")
    with tarfile.open(dist_d / "sneaky.tar", "w") as tf:
        payload = b"\x00asm\x01\x00\x00\x00"
        ti = tarfile.TarInfo("smina.wasm")
        ti.size = len(payload)
        tf.addfile(ti, io.BytesIO(payload))
    (dist_d / "corrupt.whl").write_bytes(b"NOT_A_VALID_ZIP_ARCHIVE")

    rep_src = gate.AuditReport()
    gate.audit_source_tree(src, rep_src, policy=policy, repo_root=tmp_path, binary_scan_root=tmp_path)
    gate.audit_distribution_archives(dist_d, rep_src)
    assert not rep_src.ok
    codes = {v.code for v in rep_src.violations}
    assert "BLOCKED-IMPORT" in codes
    assert "BINARY-NO-GPL-BUNDLING" in codes
    assert "CORRUPT-ARCHIVE" in codes
    targets = {v.target.replace("\\", "/") for v in rep_src.violations}
    assert any("dyn.ts" in t for t in targets)
    assert any("dyn.py" in t for t in targets)
    assert any("bundle.js" in t for t in targets)
    assert any("sneaky.zip:bin/obabel.exe" in t for t in targets)
    assert any("sneaky.tar:smina.wasm" in t for t in targets)


def test_third_party_notices_records_approved_yellow_transitive_packages() -> None:
    notices = (REPO_ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
    for pkg in ("gemmi", "meeko", "propka", "biotraj"):
        assert f"| `{pkg}` |" in notices, f"Approved weak-copyleft wheel `{pkg}` missing from THIRD_PARTY_NOTICES.md"
    # Verify deterministic homepage URLs (no PyPI CHANGELOG.md or /releases drift)
    assert "CHANGELOG.md" not in notices
    assert "/uvicorn/releases" not in notices


def test_gate_accepts_linux_twine_keyring_transitives() -> None:
    """Common Linux twine/keyring transitive dev packages must pass policy audit without false positives."""
    gate = _load_gate_module()
    policy = gate.load_policy(POLICY_FILE)
    report = gate.AuditReport()
    gate.audit_python_dependencies(
        policy=policy,
        report=report,
        synthetic_requirements=["numpy>=1.26.0"],
        synthetic_dists=[
            {"name": "numpy", "version": "2.1.0", "license": "BSD-3-Clause"},
            {"name": "secretstorage", "version": "3.3.3", "license": "BSD-3-Clause"},
            {"name": "jeepney", "version": "0.8.0", "license": "MIT"},
            {"name": "cryptography", "version": "44.0.0", "license": "Apache-2.0 OR BSD-3-Clause"},
            {"name": "cffi", "version": "1.17.1", "license": "MIT"},
            {"name": "pycparser", "version": "2.22", "license": "BSD-3-Clause"},
            {"name": "backports-tarfile", "version": "1.2.0", "license": "MIT"},
        ],
    )
    assert report.ok, [v.format() for v in report.violations]


def test_extract_python_dist_license_handles_multiline_apache_trove_and_hidden_nc() -> None:
    """Ensure multi-line Apache-2.0 text, Trove classifiers, and hidden NonCommercial/GPL riders are classified strictly."""
    import email.message

    gate = _load_gate_module()
    policy = gate.load_policy(POLICY_FILE)

    apache_meta = email.message.Message()
    apache_meta["License"] = "\n                                 Apache License\n                           Version 2.0, January 2004\n"
    apache_lic = gate.extract_python_dist_license(apache_meta)
    assert apache_lic == "Apache-2.0"
    assert gate.evaluate_spdx_expression(apache_lic, policy)[0] == "green"

    trove_meta = email.message.Message()
    trove_meta["Classifier"] = "License :: OSI Approved :: MIT License"
    trove_lic = gate.extract_python_dist_license(trove_meta)
    assert trove_lic == "MIT"
    assert gate.evaluate_spdx_expression(trove_lic, policy)[0] == "green"

    hidden_nc = email.message.Message()
    hidden_nc["Classifier"] = "License :: OSI Approved :: MIT License"
    hidden_nc["License"] = "MIT License\n\nRestrictions: Non-Commercial / Academic Use Only.\n"
    nc_lic = gate.extract_python_dist_license(hidden_nc)
    assert gate.evaluate_spdx_expression(nc_lic, policy)[0] == "denied"

    gpl_mentions_lgpl = email.message.Message()
    gpl_mentions_lgpl["Classifier"] = "License :: OSI Approved :: MIT License"
    gpl_mentions_lgpl["License"] = "GNU General\nPublic License version 3 (not the GNU Lesser General Public License).\n"
    gpl_lic = gate.extract_python_dist_license(gpl_mentions_lgpl)
    assert gpl_lic == "GPL-3.0-only"
    assert gate.evaluate_spdx_expression(gpl_lic, policy)[0] == "denied"


def test_license_parser_hardening_lgpl3_preamble_proprietary_trove_and_spdx_trailing_tokens() -> None:
    """Adversarial parser checks: FSF LGPL-3.0 preamble, Other/Proprietary Trove, deep GPL/SSPL riders, and SPDX trailing tokens."""
    import email.message

    gate = _load_gate_module()
    policy = gate.load_policy(POLICY_FILE)

    # 1. Standard FSF LGPL-3.0 text referencing GPLv3 in its preamble MUST classify as LGPL-3.0 (yellow), NOT GPL-3.0 (denied)!
    lgpl3_meta = email.message.Message()
    lgpl3_meta["License"] = (
        "GNU LESSER GENERAL PUBLIC LICENSE\n"
        "Version 3, 29 June 2007\n\n"
        "This version of the GNU Lesser General Public License incorporates the terms and conditions "
        "of version 3 of the GNU General Public License, supplemented by the additional permissions listed below.\n"
    )
    lgpl3_lic = gate.extract_python_dist_license(lgpl3_meta)
    assert lgpl3_lic == "LGPL-3.0-or-later"
    assert gate.evaluate_spdx_expression(lgpl3_lic, policy)[0] == "yellow"

    # 2. License :: Other/Proprietary License MUST fail closed even when paired with MIT classifier or single-line License!
    prop_trove = email.message.Message()
    prop_trove["Classifier"] = "License :: Other/Proprietary License"
    prop_lic = gate.extract_python_dist_license(prop_trove)
    assert prop_lic == "Proprietary"
    assert gate.evaluate_spdx_expression(prop_lic, policy)[0] == "denied"

    prop_mixed = email.message.Message()
    prop_mixed["License"] = "MIT"
    prop_mixed["Classifier"] = "License :: OSI Approved :: MIT License"
    prop_mixed["Classifier"] = "License :: Other/Proprietary License"
    assert gate.evaluate_spdx_expression(gate.extract_python_dist_license(prop_mixed), policy)[0] == "denied"

    # 3. Deep multiline GPL / AGPL / SSPL / Proprietary rider beyond 600 chars MUST still be caught fail-closed
    deep_padding = "Copyright (c) 2026 Example Corp.\n" + ("Notice line for third-party attribution.\n" * 25)
    for rider_text, expected_tier in (
        ("Licensed under GPL-3.0.", "denied"),
        ("Subject to AGPL v3 terms.", "denied"),
        ("Distributed under SSPL 1.0.", "denied"),
        ("Proprietary commercial terms apply.", "denied"),
    ):
        m_deep = email.message.Message()
        m_deep["License"] = deep_padding + rider_text
        assert gate.evaluate_spdx_expression(gate.extract_python_dist_license(m_deep), policy)[0] == expected_tier

    # 4. SPDX trailing unconsumed tokens / unbalanced parens MUST fail closed, while valid parenthetical aliases pass!
    assert gate.evaluate_spdx_expression("Python Software Foundation License (BSD-like)", policy)[0] == "green"
    assert gate.evaluate_spdx_expression("The MIT License (MIT)", policy)[0] == "green"
    assert gate.evaluate_spdx_expression("ISC License (ISCL)", policy)[0] == "green"
    assert gate.evaluate_spdx_expression("Mozilla Public License 2.0 (MPL 2.0)", policy)[0] == "yellow"
    assert gate.evaluate_spdx_expression("MIT AND (Apache-2.0 OR BSD-3-Clause)", policy)[0] == "green"

    for bad_expr in (
        "(MIT) GPL-3.0-only",
        "(MIT) (GPL-3.0-only)",
        "(MIT) (BSD-3-Clause)",
        "MIT (GPL-3.0-only)",
        "MIT (Proprietary)",
        "(MIT",
        "MIT)",
        "MIT OR",
        "MIT AND",
        "OR MIT",
        "()",
    ):
        assert gate.evaluate_spdx_expression(bad_expr, policy)[0] == "denied", f"Expected denied for `{bad_expr}`"

    # 5. Cross-OS / PyPI metadata churn determinism: numpy License-Expression & Project-URL changes MUST NOT drift Section 2!
    rep_a = gate.AuditReport()
    rows_a = gate.audit_python_dependencies(
        policy=policy,
        report=rep_a,
        synthetic_requirements=["numpy>=1.26.0"],
        synthetic_dists=[
            {
                "name": "numpy",
                "version": "2.2.0",
                "license": "BSD-3-Clause AND 0BSD AND MIT AND Zlib",
                "url": "https://github.com/numpy/numpy",
            }
        ],
    )
    rep_b = gate.AuditReport()
    rows_b = gate.audit_python_dependencies(
        policy=policy,
        report=rep_b,
        synthetic_requirements=["numpy>=1.26.0"],
        synthetic_dists=[
            {
                "name": "numpy",
                "version": "2.2.4",
                "license": "BSD-3-Clause",
                "url": "https://numpy.org/doc/stable/release.html",
            }
        ],
    )
    assert rep_a.ok and rep_b.ok
    assert rows_a == rows_b


def test_license_parser_closes_lgpl_spoofing_and_long_document_bypasses() -> None:
    """Close all Phase B adversarial bypasses: spoofed LGPL prose, dual-clause GPL, >2000-char riders, and GCC exception."""
    import email.message

    gate = _load_gate_module()
    policy = gate.load_policy(POLICY_FILE)
    green_set = {x.upper() for x in policy.get("allowed_spdx_green", [])}
    yellow_set = {x.upper() for x in policy.get("allowed_spdx_yellow_dynamic_only", [])}
    denied_patterns = list(policy.get("denied_spdx_patterns", []))

    # Cleanup check: _classify_atomic_license("NO-LICENSE") consistently returns "denied"
    assert gate._classify_atomic_license("NO-LICENSE", green_set, yellow_set, denied_patterns) == "denied"

    # 1. All 4 reproduced adversarial LGPL-mentioning GPL-3.0 / dual-clause GPL texts MUST fail closed (denied)
    adversarial_lgpl_spoofs = [
        (
            "This package is NOT distributed under the GNU Lesser General Public License;\n"
            "it is licensed under the GNU General Public License version 3.\n"
        ),
        (
            "Rather than the GNU Lesser General Public License,\n"
            "this software uses the GNU General Public License Version 3.\n"
        ),
        (
            "Core library: GNU Lesser General Public License Version 3.\n"
            "CLI and plugins: GNU General Public License Version 3 (GPL-3.0-only).\n"
        ),
        (
            "# Unlike GNU Lesser General Public License v3, we use GPL-3.0\n"
            "GNU General Public License\n"
            "Version 3, 29 June 2007\n"
        ),
        # Clean FSF LGPL-3.0 title with appended independent GPL-3.0 dual-clause rider
        (
            "GNU LESSER GENERAL PUBLIC LICENSE\n"
            "Version 3, 29 June 2007\n\n"
            "This version of the GNU Lesser General Public License incorporates the terms and conditions "
            "of version 3 of the GNU General Public License, supplemented by the additional permissions listed below.\n\n"
            "CLI and plugins: GNU General Public License Version 3 (GPL-3.0-only).\n"
        ),
    ]
    for bad_text in adversarial_lgpl_spoofs:
        m = email.message.Message()
        m["Classifier"] = "License :: OSI Approved :: MIT License"
        m["License"] = bad_text
        lic = gate.extract_python_dist_license(m)
        assert gate.evaluate_spdx_expression(lic, policy)[0] == "denied", f"Bypassed for {bad_text!r} -> {lic}"

    # 2. All 3 reproduced >2000-char trailing-rider bypasses past MIT header MUST fail closed (denied)
    mit_long_header = (
        "MIT License\n\n"
        "Permission is hereby granted, free of charge, to any person obtaining a copy of this software.\n"
        + ("Third-party permissive notice padding line for long license header.\n" * 45)
    )
    assert len(mit_long_header) > 2500
    for deep_rider in (
        "Additional module license: GPL-3.0-only.\n",
        "Network module governed by GNU Affero General Public License v3.\n",
        "Proprietary commercial terms apply.\n",
    ):
        m_long = email.message.Message()
        m_long["Classifier"] = "License :: OSI Approved :: MIT License"
        m_long["License"] = mit_long_header + deep_rider
        lic_long = gate.extract_python_dist_license(m_long)
        assert gate.evaluate_spdx_expression(lic_long, policy)[0] == "denied", (
            f"Deep rider bypassed past 2000 chars: {deep_rider!r} -> {lic_long}"
        )

    # 3. Genuine full FSF LGPL-3.0 document (including Section 0 "GNU GPL" definition) MUST still classify as LGPL-3.0 (yellow)
    genuine_lgpl3 = email.message.Message()
    genuine_lgpl3["License"] = (
        "                   GNU LESSER GENERAL PUBLIC LICENSE\n"
        "                       Version 3, 29 June 2007\n\n"
        " Copyright (C) 2007 Free Software Foundation, Inc. <https://fsf.org/>\n"
        " Everyone is permitted to copy and distribute verbatim copies\n"
        " of this license document, but changing it is not allowed.\n\n"
        "  This version of the GNU Lesser General Public License incorporates\n"
        "the terms and conditions of version 3 of the GNU General Public\n"
        "License, supplemented by the additional permissions listed below.\n\n"
        "  0. Additional Definitions.\n\n"
        '  As used herein, "this License" refers to version 3 of the GNU Lesser\n'
        'General Public License, and the "GNU GPL" refers to version 3 of the GNU\n'
        "General Public License.\n\n"
        "  You may convey a Combined Work under terms of your choice if you\n"
        "provide a copy of the GNU GPL and this License document.\n"
    )
    lgpl3_res = gate.extract_python_dist_license(genuine_lgpl3)
    assert lgpl3_res == "LGPL-3.0-or-later"
    assert gate.evaluate_spdx_expression(lgpl3_res, policy)[0] == "yellow"

    # 4. Real live scipy metadata (with canonical FSF GCC Runtime Library Exception 3.1 + GPLv3 SHA-256) MUST pass,
    #    while W2_05 (wrapped arbitrary AGPL/Proprietary payload), W2_06 (multi-entry section swallowing),
    #    and post-GCC poisoned riders MUST ALL fail closed (denied)!
    import importlib.metadata as importlib_metadata

    scipy_meta = importlib_metadata.metadata("scipy")
    scipy_lic = gate.extract_python_dist_license(scipy_meta)
    assert gate.evaluate_spdx_expression(scipy_lic, policy)[0] == "green"

    scipy_raw_lic = scipy_meta.get("License") or ""
    assert "Name: GCC runtime library" in scipy_raw_lic
    m_scipy_poisoned = email.message.Message()
    m_scipy_poisoned["Classifier"] = "License :: OSI Approved :: BSD License"
    m_scipy_poisoned["License"] = scipy_raw_lic + "\nProprietary commercial terms apply to extra plugin.\n"
    assert gate.evaluate_spdx_expression(gate.extract_python_dist_license(m_scipy_poisoned), policy)[0] == "denied"

    # W2_05: wrapped arbitrary payload inside fake/abbreviated GCC runtime library block MUST be denied
    m_w2_05 = email.message.Message()
    m_w2_05["Classifier"] = "License :: OSI Approved :: MIT License"
    m_w2_05["License"] = (
        "MIT License\nPermission is hereby granted, free of charge.\n\n"
        "Name: GCC runtime library\n"
        "License: GPL-3.0-or-later WITH GCC-exception-3.1\n"
        "GCC RUNTIME LIBRARY EXCEPTION\n"
        "ACTUALLY THIS ENTIRE PACKAGE IS PROPRIETARY AND AGPL-3.0-ONLY!\n"
        "GNU GENERAL PUBLIC LICENSE\n"
        "Version 3, 29 June 2007\n"
        "<http://www.gnu.org/philosophy/why-not-lgpl.html>.\n"
    )
    assert gate.evaluate_spdx_expression(gate.extract_python_dist_license(m_w2_05), policy)[0] == "denied"

    # W2_06: multi-entry section swallowing (`Name: GCC runtime library` followed by `Name: evil-gpl-library`) MUST be denied
    m_w2_06 = email.message.Message()
    m_w2_06["Classifier"] = "License :: OSI Approved :: MIT License"
    m_w2_06["License"] = (
        "MIT License\nPermission is hereby granted, free of charge.\n\n"
        "Name: GCC runtime library\n"
        "License: GPL-3.0-or-later WITH GCC-exception-3.1\n"
        "GCC RUNTIME LIBRARY EXCEPTION\n"
        "Version 3.1, 31 March 2009\n\n"
        "Name: evil-gpl-library\n"
        "License: GPL-3.0-only\n"
        "GNU GENERAL PUBLIC LICENSE\n"
        "Version 3, 29 June 2007\n"
        "<http://www.gnu.org/philosophy/why-not-lgpl.html>.\n"
    )
    assert gate.evaluate_spdx_expression(gate.extract_python_dist_license(m_w2_06), policy)[0] == "denied"


def _load_canonical_fsf_lgpl3_for_test() -> str:
    """Return the exact verbatim FSF LGPL-3.0 (Version 3, 29 June 2007) text for offline unit testing."""
    import base64
    import zlib

    b64 = (
        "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"
    )
    return zlib.decompress(base64.b64decode(b64)).decode("utf-8")


def test_license_parser_mdanalysis_verbatim_lgpl3_gpl3_and_tamper_guards() -> None:
    """Verify cryptographic FSF LGPLv3+GPLv3 companion handling (mdanalysis) and strict tamper/standalone GPLv3 denial."""
    import email.message
    import importlib.metadata as importlib_metadata
    import re

    gate = _load_gate_module()
    policy = gate.load_policy(POLICY_FILE)

    # Extract genuine verbatim FSF GPLv3 text directly from installed scipy metadata (zero network dependency in unit tests!)
    scipy_raw = importlib_metadata.metadata("scipy").get("License") or ""
    gpl3_m = re.search(
        r"GNU\s+GENERAL\s+PUBLIC\s+LICENSE\s+Version\s+3,\s+29\s+June\s+2007.*?why-not-lgpl\.html>?\.",
        scipy_raw,
        flags=re.DOTALL | re.IGNORECASE,
    )
    assert gpl3_m is not None
    canonical_gpl3 = gpl3_m.group(0)
    assert "GNU Affero General Public License" in canonical_gpl3

    # Canonical FSF LGPL-3.0 verbatim text (exact FSF Version 3, 29 June 2007 body)
    canonical_lgpl3 = _load_canonical_fsf_lgpl3_for_test()
    assert gate._norm_fsf_sha256(canonical_lgpl3) == gate._FSF_LGPL_3_0_SHA256

    mda_header = (
        "==========================================================================\n"
        "Licensing of the ExampleBio library\n"
        "==========================================================================\n\n"
        "This library is packaged under the terms of the GNU Lesser\n"
        "General Public License version 3 or any later version (LGPLv3+).\n\n"
    )
    mda_full = mda_header + canonical_lgpl3 + "\n\n==========\n\n" + canonical_gpl3 + "\n"

    # 1. MDAnalysis-shaped LGPLv3+ header + canonical FSF LGPLv3 + canonical FSF GPLv3 (with Section 13 AGPL reference)
    #    MUST evaluate cleanly as LGPL-3.0-or-later (yellow)!
    m_mda_ok = email.message.Message()
    m_mda_ok["Classifier"] = "License :: OSI Approved :: GNU Lesser General Public License v3 or later (LGPLv3+)"
    m_mda_ok["License"] = mda_full
    mda_lic = gate.extract_python_dist_license(m_mda_ok)
    assert mda_lic == "LGPL-3.0-or-later"
    assert gate.evaluate_spdx_expression(mda_lic, policy)[0] == "yellow"

    # 2a. 1-word tamper inside the attached GPLv3 Section 13 MUST break SHA-256 and fail closed (denied)!
    tampered_gpl3 = canonical_gpl3.replace(
        "13. Use with the GNU Affero General Public License.",
        "13. Mandatory Use with the GNU Affero General Public License.",
        1,
    )
    assert tampered_gpl3 != canonical_gpl3
    m_tamper = email.message.Message()
    m_tamper["Classifier"] = "License :: OSI Approved :: GNU Lesser General Public License v3 or later (LGPLv3+)"
    m_tamper["License"] = mda_header + canonical_lgpl3 + "\n\n" + tampered_gpl3 + "\n"
    assert gate.evaluate_spdx_expression(gate.extract_python_dist_license(m_tamper), policy)[0] == "denied"

    # 2b. Adding an independent AGPL rider before OR after the verified FSF texts MUST fail closed (denied)!
    for poisoned_text in (
        "Also licensed under AGPL-3.0-only.\n\n" + mda_full,
        mda_full + "\nAlso licensed under AGPL-3.0-only.\n",
    ):
        m_poison = email.message.Message()
        m_poison["Classifier"] = "License :: OSI Approved :: GNU Lesser General Public License v3 or later (LGPLv3+)"
        m_poison["License"] = poisoned_text
        assert gate.evaluate_spdx_expression(gate.extract_python_dist_license(m_poison), policy)[0] == "denied"

    # 3. Standalone GPLv3 package (NO LGPLv3 companion, even with a spoofed LGPLv3+ classifier) MUST fail closed (denied)!
    m_gpl3_only = email.message.Message()
    m_gpl3_only["Classifier"] = "License :: OSI Approved :: GNU Lesser General Public License v3 or later (LGPLv3+)"
    m_gpl3_only["License"] = "MyTool is licensed under GPLv3.\n\n" + canonical_gpl3
    assert gate.evaluate_spdx_expression(gate.extract_python_dist_license(m_gpl3_only), policy)[0] == "denied"


def test_sqlite_job_store_persistence_and_cancellation(tmp_path: Path) -> None:
    db_file = tmp_path / "jobs.sqlite"
    store = JobStore(db_path=db_file, max_workers=1)
    rec = store.create_job(
        job_type="dock_vina",
        engine_name="vina",
        engine_version="1.2.7",
        backend_mode="local_cpu",
        params={"receptor": "1M17", "seed": 42},
    )
    store.update_job(rec.job_id, status="running", progress=45.0, append_log="docking ligand 1/2")
    store.cancel_job(rec.job_id)
    store.shutdown()

    # Re-open from disk to prove persistence across restarts
    reopened = JobStore(db_path=db_file, max_workers=1)
    loaded = reopened.get_job(rec.job_id)
    reopened.shutdown()
    assert loaded is not None
    assert loaded.status == "canceled"
    assert loaded.progress == 45.0
    assert "docking ligand 1/2" in loaded.log_tail
    assert len(loaded.input_sha256) == 64


def test_compute_backend_probe_and_remote_bundle_export(tmp_path: Path) -> None:
    caps = detect_compute_capabilities()
    assert caps.cpu_count >= 1
    assert "local_cpu" in caps.recommended_modes
    assert "remote_bundle" in caps.recommended_modes

    inp = tmp_path / "receptor.pdbqt"
    inp.write_text("REMARK TEST\n", encoding="utf-8")
    backend = ComputeBackend(mode="remote_bundle", slurm_partition="gpu_a100", gpus=1)
    bundle = backend.build_remote_bundle(
        out_dir=tmp_path / "bundle_out",
        engine_name="boltz2",
        job_name="egfr_series",
        input_files=[inp],
        command_lines=["boltz predict inputs/job.yaml --out_dir outputs"],
    )
    assert bundle["mode"] == "remote_bundle"
    assert Path(bundle["slurm_script"]).exists()
    assert Path(bundle["local_script"]).exists()
    assert Path(bundle["manifest_path"]).exists()
    assert "#SBATCH --gres=gpu:1" in Path(bundle["slurm_script"]).read_text(encoding="utf-8")
