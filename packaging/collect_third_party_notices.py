"""Full-stack CI license & IP compliance gate + THIRD_PARTY_NOTICES.md generator for FigDock.

Enforces `packaging/license_ci_policy.json` across:
  1. Python dependencies declared in `pyproject.toml` (runtime + all optional-dependencies)
     and installed distributions in the active Python environment (`importlib.metadata`).
  2. ALL frontend npm dependencies in `web/package-lock.json` and `web/node_modules/`
     (including `dev: true` and `@types/*` — zero GPL/AGPL/NC/NO-LICENSE bypass).
  3. Full source & web static IP/patent guards across `src/`, `web/src/`, and `packaging/`
     with blocked imports derived dynamically from `license_ci_policy.json`.
  4. Binary-bundling guard (`BINARY-NO-GPL-BUNDLING`) blocking committed/vendored `gnina`,
     `smina`, `openbabel` executables or shared libraries anywhere in the repository.
  5. Exact synchronization of `THIRD_PARTY_NOTICES.md` using deterministic specifiers for Python.
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import importlib.metadata as importlib_metadata
import json
import re
import sys
import tarfile
import tomllib
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.version import InvalidVersion, Version

ROOT = Path(__file__).resolve().parents[1]
POLICY_FILE = Path(__file__).resolve().parent / "license_ci_policy.json"
WEB_DIR = ROOT / "web"
LOCK_FILE = WEB_DIR / "package-lock.json"
NODE_MODULES = WEB_DIR / "node_modules"
OUT_FILE = ROOT / "THIRD_PARTY_NOTICES.md"
PYPROJECT_FILE = ROOT / "pyproject.toml"

# Dev-classified npm packages whose generated code/styles are emitted into static_ui/
SHIPPED_DEV_NPM_PACKAGES = {
    "tailwindcss",
}

# Exact build-time CSS compiler packages (MPL-2.0 devDependencies never bundled into runtime JS; NO prefix wildcard!)
APPROVED_DEV_BUILD_YELLOW_NPM = {
    "lightningcss",
    "lightningcss-android-arm64",
    "lightningcss-darwin-arm64",
    "lightningcss-darwin-x64",
    "lightningcss-freebsd-x64",
    "lightningcss-linux-arm-gnueabihf",
    "lightningcss-linux-arm64-gnu",
    "lightningcss-linux-arm64-musl",
    "lightningcss-linux-x64-gnu",
    "lightningcss-linux-x64-musl",
    "lightningcss-win32-arm64-msvc",
    "lightningcss-win32-x64-msvc",
}

# Standard build/dev-only Python toolchains (still checked against blocked_packages_exact & version_floors)
DEV_ONLY_PYTHON_TOOLS = {
    "pytest",
    "ruff",
    "mypy",
    "mypy-extensions",
    "librt",
    "build",
    "pyproject-hooks",
    "twine",
    "readme-renderer",
    "docutils",
    "pkginfo",
    "requests-toolbelt",
    "keyring",
    "jaraco-classes",
    "jaraco-context",
    "jaraco-functools",
    "more-itertools",
    "secretstorage",
    "jeepney",
    "cryptography",
    "cffi",
    "pycparser",
    "backports-tarfile",
    "pywin32-ctypes",
    "nh3",
    "rfc3986",
    "id",
    "iniconfig",
    "pluggy",
    "pygments",
    "pathspec",
    "pip",
    "setuptools",
    "wheel",
    "uv",
    "coverage",
}

# Permissive MIT/BSD aliases frequently seen in PyPI / npm metadata that map to allowed_spdx_green
EXTRA_GREEN_ALIASES = {
    "MIT-CMU": "MIT-CMU",
    "BLUEOAK-1.0.0": "BlueOak-1.0.0",
    "CC-BY-3.0": "CC-BY-3.0",
    "PYTHON-2.0.1": "Python-2.0",
    "APACHE-2.0-WITH-LLVM-EXCEPTION": "Apache-2.0",
    "BSD": "BSD-3-Clause",
    "BSD-LIKE": "BSD-3-Clause",
    "PSF": "PSF-2.0",
    "BIOPYTHON": "LicenseRef-Biopython-License-Agreement",
}

# Infrastructure MPL-2.0 root CA cert bundle (unmodified external wheel from requests/twine)
INFRA_YELLOW_ALLOWLIST = {"certifi"}

# Explicit rule-scoped allowlist keyed by POSIX repo-relative path (never bare filename!)
SCOPED_SOURCE_ALLOWLIST: set[tuple[str, str]] = {
    ("src/figdock/engines/chai1_engine.py", "WEIGHTS-PROTENIX-V2"),
}

LICENSE_FILENAMES = (
    "LICENSE",
    "LICENSE.md",
    "LICENSE.txt",
    "LICENSE-MIT",
    "LICENSE-MIT.txt",
    "LICENSE-APACHE",
    "LICENCE",
    "LICENCE.md",
    "LICENCE.txt",
    "COPYING",
)

TROVE_TO_SPDX = {
    "License :: OSI Approved :: MIT License": "MIT",
    "License :: OSI Approved :: BSD License": "BSD-3-Clause",
    "License :: OSI Approved :: Apache Software License": "Apache-2.0",
    "License :: OSI Approved :: ISC License (ISCL)": "ISC",
    "License :: OSI Approved :: Python Software Foundation License": "PSF-2.0",
    "License :: OSI Approved :: zlib/libpng License": "Zlib",
    "License :: OSI Approved :: Mozilla Public License 2.0 (MPL 2.0)": "MPL-2.0",
    "License :: OSI Approved :: GNU Lesser General Public License v2 (LGPLv2)": "LGPL-2.1-only",
    "License :: OSI Approved :: GNU Lesser General Public License v2 or later (LGPLv2+)": "LGPL-2.1-or-later",
    "License :: OSI Approved :: GNU Lesser General Public License v3 (LGPLv3)": "LGPL-3.0-only",
    "License :: OSI Approved :: GNU Lesser General Public License v3 or later (LGPLv3+)": "LGPL-3.0-or-later",
    "License :: OSI Approved :: GNU General Public License (GPL)": "GPL-3.0-only",
    "License :: OSI Approved :: GNU General Public License v2 (GPLv2)": "GPL-2.0-only",
    "License :: OSI Approved :: GNU General Public License v2 or later (GPLv2+)": "GPL-2.0-or-later",
    "License :: OSI Approved :: GNU General Public License v3 (GPLv3)": "GPL-3.0-only",
    "License :: OSI Approved :: GNU General Public License v3 or later (GPLv3+)": "GPL-3.0-or-later",
    "License :: OSI Approved :: GNU Affero General Public License v3": "AGPL-3.0-only",
    "License :: OSI Approved :: GNU Affero General Public License v3 or later (AGPLv3+)": "AGPL-3.0-or-later",
    "License :: Public Domain": "CC0-1.0",
    "License :: CC0 1.0 Universal (CC0 1.0) Public Domain Dedication": "CC0-1.0",
    "License :: The Unlicense (Unlicense)": "Unlicense",
    "License :: Other/Proprietary License": "Proprietary",
}


@dataclass
class Violation:
    gate: str
    code: str
    target: str
    detail: str

    def format(self) -> str:
        return f"[{self.gate}:{self.code}] {self.target}: {self.detail}"


@dataclass
class AuditReport:
    violations: list[Violation] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    python_checked: int = 0
    npm_checked: int = 0
    source_files_checked: int = 0
    yellow_packages_found: list[tuple[str, str, str]] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return len(self.violations) == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "python_checked": self.python_checked,
            "npm_checked": self.npm_checked,
            "source_files_checked": self.source_files_checked,
            "yellow_packages_found": [
                {"name": n, "version": v, "license": lic} for n, v, lic in self.yellow_packages_found
            ],
            "warnings": self.warnings,
            "violations": [
                {"gate": v.gate, "code": v.code, "target": v.target, "detail": v.detail}
                for v in self.violations
            ],
        }


def normalize_pkg_name(name: str) -> str:
    """PEP 503 canonical package name normalization (also handles npm names cleanly)."""
    return re.sub(r"[-_.]+", "-", name.strip().lower())


def load_policy(policy_path: Path | None = None) -> dict[str, Any]:
    path = policy_path or POLICY_FILE
    if not path.exists():
        raise RuntimeError(f"Missing compliance policy file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _canonicalize_single_token(token: str) -> str:
    raw = token.strip().strip("()").strip()
    if not raw:
        return "UNKNOWN"
    base = re.split(r"\s+WITH\s+", raw, maxsplit=1, flags=re.IGNORECASE)[0].strip()
    up = base.upper()
    if up in ("UNKNOWN", "NONE", "NOASSERTION", "UNLICENSED", "NO-LICENSE", "ALL RIGHTS RESERVED", "PROPRIETARY"):
        return up
    if "NON-COMMERCIAL" in up or "NONCOMMERCIAL" in up or "CC-BY-NC" in up or "CC BY-NC" in up:
        return "CC-BY-NC"
    if "ACADEMIC SOFTWARE LICEN" in up or up == "ASL":
        return "Academic-ASL"
    if "AGPL" in up or "AFFERO" in up:
        return "AGPL-3.0-only"
    if "SSPL" in up:
        return "SSPL-1.0"
    if "LGPL" in up or "LESSER GENERAL PUBLIC" in up or "LIBRARY GENERAL PUBLIC" in up:
        if "3" in up:
            return "LGPL-3.0-or-later" if ("+" in up or "LATER" in up) else "LGPL-3.0-only"
        return "LGPL-2.1-or-later" if ("+" in up or "LATER" in up) else "LGPL-2.1-only"
    if re.search(r"\bGPL\b", up) or "GNU GENERAL PUBLIC" in up or up.startswith("GPL-"):
        return "GPL-3.0-only" if "3" in up else "GPL-2.0-only"
    if "BIOPYTHON" in up:
        return "LicenseRef-Biopython-License-Agreement"
    if up in ("MIT LICENSE", "THE MIT LICENSE", "THE MIT LICENSE (MIT)", "MIT"):
        return "MIT"
    if up in ("MIT-0", "MIT NO ATTRIBUTION"):
        return "MIT-0"
    if up == "MIT-CMU" or "HPND" in up:
        return "MIT-CMU"
    if up in (
        "APACHE 2.0",
        "APACHE-2.0",
        "APACHE LICENSE 2.0",
        "APACHE LICENSE, VERSION 2.0",
        "APACHE SOFTWARE LICENSE",
        "APACHE 2",
        "APACHE 2.0 LICENSE",
    ):
        return "Apache-2.0"
    if up in (
        "BSD-3-CLAUSE",
        "BSD 3-CLAUSE",
        "3-CLAUSE BSD",
        "BSD 3-CLAUSE LICENSE",
        "NEW BSD",
        "MODIFIED BSD",
        "BSD LICENSE",
        "BSD",
    ):
        return "BSD-3-Clause"
    if up in ("BSD-2-CLAUSE", "BSD 2-CLAUSE", "2-CLAUSE BSD", "SIMPLIFIED BSD"):
        return "BSD-2-Clause"
    if up == "BSD-3-CLAUSE-CLEAR":
        return "BSD-3-Clause-Clear"
    if up in ("0BSD", "BSD-0-CLAUSE"):
        return "0BSD"
    if up in ("ISC", "ISCL", "ISC LICENSE", "ISC LICENSE (ISCL)"):
        return "ISC"
    if up in ("MPL-2.0", "MPL 2.0", "MOZILLA PUBLIC LICENSE 2.0", "MOZILLA PUBLIC LICENSE 2.0 (MPL 2.0)"):
        return "MPL-2.0"
    if up in ("PSF", "PSF-2.0", "PYTHON SOFTWARE FOUNDATION LICENSE", "PYTHON-2.0"):
        return "PSF-2.0"
    if up in ("CC0", "CC0-1.0", "CC0 1.0", "PUBLIC DOMAIN"):
        return "CC0-1.0"
    if up in ("CC-BY-4.0", "CC BY 4.0", "CC BY-4.0"):
        return "CC-BY-4.0"
    if up in ("ZLIB", "ZLIB/LIBPNG"):
        return "Zlib"
    if up in ("BSL-1.0", "BOOST SOFTWARE LICENSE 1.0"):
        return "BSL-1.0"
    if up in ("UNLICENSE", "THE UNLICENSE"):
        return "Unlicense"
    if up in EXTRA_GREEN_ALIASES:
        return EXTRA_GREEN_ALIASES[up]
    return base


def _classify_atomic_license(
    token: str,
    green_set: set[str],
    yellow_set: set[str],
    denied_patterns: list[str],
) -> str:
    norm = _canonicalize_single_token(token)
    norm_up = norm.upper()
    if norm_up in green_set or norm_up in {v.upper() for v in EXTRA_GREEN_ALIASES.values()}:
        return "green"
    if norm_up in yellow_set:
        return "yellow"
    for pat in denied_patterns:
        pu = pat.upper()
        if pu == "GPL":
            if re.search(r"(?<![LA])GPL", norm_up):
                return "denied"
        elif pu in norm_up:
            return "denied"
    if norm_up in ("UNKNOWN", "NOASSERTION", "NONE", "UNLICENSED", "NO-LICENSE"):
        return "denied"
    return "unknown"


def _tokenize_spdx(expr: str) -> list[str]:
    out: list[str] = []
    i = 0
    n = len(expr)
    while i < n:
        ch = expr[i]
        if ch.isspace():
            i += 1
            continue
        if ch in "()":
            out.append(ch)
            i += 1
            continue
        j = i
        while j < n and expr[j] not in "()":
            m = re.match(r"\s+(AND|OR)(?:\s+|$)", expr[j:], flags=re.IGNORECASE)
            if m and j > i:
                break
            j += 1
        chunk = expr[i:j].strip()
        m_op = re.match(r"^(AND|OR)\b", chunk, flags=re.IGNORECASE)
        if m_op and (len(chunk) == len(m_op.group(0)) or chunk[len(m_op.group(0))].isspace()):
            out.append(m_op.group(1).upper())
            i = i + len(m_op.group(0))
            continue
        if chunk:
            out.append(chunk)
        i = j
    return out


def evaluate_spdx_expression(expr: str, policy: dict[str, Any]) -> tuple[str, str]:
    """Evaluate a compound SPDX expression against policy (`OR` -> best branch, `AND` -> worst branch).

    Strictly validates balanced parentheses, complete binary operators, and zero trailing unconsumed tokens
    (while safely accepting parenthetical license aliases such as `Python Software Foundation License (BSD-like)`
    under worst-case `AND` semantics).
    """
    cleaned = (expr or "").strip()
    if not cleaned:
        return "denied", "NO-LICENSE"

    green_set = {x.upper() for x in policy.get("allowed_spdx_green", [])}
    yellow_set = {x.upper() for x in policy.get("allowed_spdx_yellow_dynamic_only", [])}
    denied_patterns = list(policy.get("denied_spdx_patterns", []))

    if " OR " not in cleaned.upper() and " AND " not in cleaned.upper() and "(" not in cleaned and " / " in cleaned:
        cleaned = " OR ".join(p.strip() for p in cleaned.split(" / ") if p.strip())

    tokens = _tokenize_spdx(cleaned)
    if not tokens:
        return "denied", "NO-LICENSE"

    # Pre-check balanced parentheses (reject empty `()` or unmatched parens fail-closed)
    depth = 0
    for idx, tok in enumerate(tokens):
        if tok == "(":
            depth += 1
            if idx + 1 < len(tokens) and tokens[idx + 1] == ")":
                return "denied", cleaned
        elif tok == ")":
            depth -= 1
            if depth < 0:
                return "denied", cleaned
    if depth != 0:
        return "denied", cleaned

    rank = {"green": 3, "yellow": 2, "unknown": 1, "denied": 0}
    pos = 0
    syntax_error = False

    def parse_or() -> str:
        nonlocal pos, syntax_error
        left = parse_and()
        while pos < len(tokens) and tokens[pos] == "OR":
            pos += 1
            if pos >= len(tokens):
                syntax_error = True
                return "denied"
            right = parse_and()
            left = left if rank[left] >= rank[right] else right
        return left

    def parse_and() -> str:
        nonlocal pos, syntax_error
        left = parse_atom()
        while pos < len(tokens) and tokens[pos] == "AND":
            pos += 1
            if pos >= len(tokens):
                syntax_error = True
                return "denied"
            right = parse_atom()
            left = left if rank[left] <= rank[right] else right
        return left

    def parse_atom() -> str:
        nonlocal pos, syntax_error
        if pos >= len(tokens):
            syntax_error = True
            return "denied"
        tok = tokens[pos]
        if tok in ("AND", "OR", ")"):
            syntax_error = True
            return "denied"
        if tok == "(":
            pos += 1
            val = parse_or()
            if pos < len(tokens) and tokens[pos] == ")":
                pos += 1
                return val
            syntax_error = True
            return "denied"
        pos += 1
        atom_tier = _classify_atomic_license(tok, green_set, yellow_set, denied_patterns)
        # Allow a descriptive parenthetical qualifier directly attached to a license name
        # (e.g. `Python Software Foundation License (BSD-like)`, `The MIT License (MIT)`, `ISC License (ISCL)`),
        # evaluated strictly under worst-case AND so `MIT (GPL-3.0-only)` or `MIT (Proprietary)` ALWAYS fails closed!
        if pos < len(tokens) and tokens[pos] == "(":
            pos += 1
            qual_tier = parse_or()
            if pos < len(tokens) and tokens[pos] == ")":
                pos += 1
                return atom_tier if rank[atom_tier] <= rank[qual_tier] else qual_tier
            syntax_error = True
            return "denied"
        return atom_tier

    result = parse_or()
    if syntax_error or pos != len(tokens):
        return "denied", cleaned
    return result, cleaned


_REDLINE_CLASSIFIER_PREFIXES = ("GPL", "AGPL", "SSPL", "PROPRIETARY", "NONCOMMERCIAL")


def _is_redline_spdx(spdx: str) -> bool:
    return spdx.upper().startswith(_REDLINE_CLASSIFIER_PREFIXES)


_GCC_RUNTIME_EXCEPTION_BLOCK_RE = re.compile(
    r"(?ims)^[ \t]*Name:\s*GCC\s+runtime\s+library\b[^\n]*\n"
    r"(?:[^\n]*\n){0,10}?"
    r"[ \t]*License:\s*GPL-3\.0(?:-or-later)?\s+WITH\s+GCC-exception-3\.1\b"
    r".*?GCC\s+RUNTIME\s+LIBRARY\s+EXCEPTION"
    r".*?GNU\s+GENERAL\s+PUBLIC\s+LICENSE\s+Version\s+3,\s+29\s+June\s+2007"
    r".*?why-not-lgpl\.html>?\.\s*",
)
_FSF_GCC_EXCEPTION_3_1_SHA256 = "dde32fb6079cfdd6789cbeb7b055f9ed43ce749a86041ae406e24776a894a542"
_FSF_GPL_3_0_SHA256_SET = frozenset(
    {
        # Official FSF GPLv3 verbatim text (<https://www.gnu.org/philosophy/why-not-lgpl.html>.)
        "cd83b5f465e54b1132f7000d6934b8652da0c2161fd663bdb3ac078f88355c45",
        # Official FSF GPLv3 verbatim text (<https://www.gnu.org/licenses/why-not-lgpl.html>.)
        "972a178adadacfbdddec346b16d45fd4ed9937ec5e4a5bb46d8685ba4e73a0b1",
    }
)
_FSF_LGPL_3_0_SHA256 = "690578875bea796fcc9a52eef18909104d21a3c1e0052e0dac70955d3e419899"
_FSF_LGPL_2_1_SHA256 = "749f03a5886beb4d1be889d90679193dc78b32d1530daff64b8296ab5f41e930"
_FSF_LGPL_3_0_BLOCK_RE = re.compile(
    r"GNU\s+LESSER\s+GENERAL\s+PUBLIC\s+LICENSE\s+Version\s+3,\s+29\s+June\s+2007"
    r".*?permanent\s+authorization\s+for\s+you\s+to\s+choose\s+that\s+version\s+for\s+the\s+Library\.",
    re.DOTALL | re.IGNORECASE,
)
_FSF_LGPL_2_1_BLOCK_RE = re.compile(
    r"GNU\s+LESSER\s+GENERAL\s+PUBLIC\s+LICENSE\s+Version\s+2\.1,\s+February\s+1999"
    r".*?That's\s+all\s+there\s+is\s+to\s+it!",
    re.DOTALL | re.IGNORECASE,
)
_FSF_GPL_3_0_BLOCK_RE = re.compile(
    r"GNU\s+GENERAL\s+PUBLIC\s+LICENSE\s+Version\s+3,\s+29\s+June\s+2007"
    r".*?why-not-lgpl\.html>?\.",
    re.DOTALL | re.IGNORECASE,
)
_GCC_PREAMBLE_DENIED_RE = re.compile(
    r"\b(?:AGPL|SSPL|NON-?COMMERCIAL|ACADEMIC\s+USE\s+ONLY|CC[- ]BY-NC|PROPRIETARY|GNU\s+AFFERO|GPL[-_ ]?2|GPL-3\.0-ONLY)\b",
    re.IGNORECASE,
)
_GCC_SEPARATOR_ONLY_RE = re.compile(r"^[\s\-=*_]+$")
_FSF_LGPL_TITLE_RE = re.compile(r"^\s*GNU\s+(?:LESSER|LIBRARY)\s+GENERAL\s+PUBLIC\s+LICENSE\s*$", re.IGNORECASE)
_FSF_LGPL_VERSION_RE = re.compile(r"^\s*VERSION\s+(?:(3)|(2(?:\.1)?))(?:\s*,.*)?\s*$", re.IGNORECASE)
_FSF_LGPL_CANONICAL_CLAUSES = (
    # FSF LGPL-3.0 preamble & Section 0/body cross-references to the base GPLv3 document
    re.compile(
        r"THIS VERSION OF THE GNU LESSER GENERAL PUBLIC LICENSE INCORPORATES THE TERMS AND CONDITIONS "
        r"OF VERSION 3 OF THE GNU GENERAL PUBLIC LICENSE",
        re.IGNORECASE,
    ),
    re.compile(
        r'THE\s+"GNU GPL"\s+REFERS TO VERSION 3 OF THE GNU GENERAL PUBLIC LICENSE',
        re.IGNORECASE,
    ),
    re.compile(r"\bTHE\s+GNU\s+GPL\b", re.IGNORECASE),
    # FSF LGPL-2.1 canonical preamble & Sections 3/11 cross-references
    re.compile(
        r"BY\s+CONTRAST,\s+THE\s+GNU\s+GENERAL\s+PUBLIC\s+LICENSES\s+ARE\s+INTENDED\s+TO\s+GUARANTEE\s+"
        r"YOUR\s+FREEDOM\s+TO\s+SHARE\s+AND\s+CHANGE\s+FREE\s+SOFTWARE",
        re.IGNORECASE,
    ),
    re.compile(r"\bORDINARY\s+GNU\s+GENERAL\s+PUBLIC\s+LICENSE\b", re.IGNORECASE),
    re.compile(r"\bFIRST\s+RELEASED\s+VERSION\s+OF\s+THE\s+LESSER\s+GPL\b", re.IGNORECASE),
    re.compile(
        r"LICENSE\s+RESTRICTIONS\s+OF\s+OTHER\s+PROPRIETARY\s+LIBRARIES\s+THAT\s+DO\s+NOT\s+NORMALLY\s+"
        r"ACCOMPANY\s+THE\s+OPERATING\s+SYSTEM",
        re.IGNORECASE,
    ),
)


def _norm_fsf_sha256(text: str) -> str:
    canonical = re.sub(r"https?://", "https://", text, flags=re.IGNORECASE)
    canonical = re.sub(r"\s+", " ", canonical).strip()
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _strip_verified_gcc_runtime_exception_blocks(raw_lic: str) -> str:
    """Strip ONLY cryptographically verified `GCC runtime library` (`GCC-exception-3.1`) appendices.

    Fail-closed validator guarantees:
      1. Exactly 1 `Name:` line and 1 `License:` line inside the matched block (zero cross-section swallowing).
      2. Preamble before `GCC RUNTIME LIBRARY EXCEPTION` has zero denied license terms and bounded length.
      3. Verbatim FSF GCC Runtime Library Exception 3.1 body AND verbatim FSF GPL-3.0 body BOTH match their
         canonical whitespace-normalized SHA-256 digests, with only punctuation/whitespace between them.
    """

    def _validate_and_replace(match: re.Match[str]) -> str:
        block = match.group(0)
        if len(re.findall(r"(?m)^[ \t]*Name:", block)) != 1:
            return block
        if len(re.findall(r"(?m)^[ \t]*License:", block)) != 1:
            return block

        gcc_m = re.search(
            r"GCC\s+RUNTIME\s+LIBRARY\s+EXCEPTION\s+Version\s+3\.1,\s+31\s+March\s+2009",
            block,
            flags=re.IGNORECASE,
        )
        gcc_end_m = re.search(r"requirements\s+of\s+the\s+license\s+of\s+GCC\.", block, flags=re.IGNORECASE)
        if not gcc_m or not gcc_end_m or gcc_end_m.start() <= gcc_m.start():
            return block

        preamble = block[: gcc_m.start()]
        if len(preamble) > 2500 or _GCC_PREAMBLE_DENIED_RE.search(preamble):
            return block

        gcc_body = block[gcc_m.start() : gcc_end_m.end()]
        gpl_m = re.search(
            r"GNU\s+GENERAL\s+PUBLIC\s+LICENSE\s+Version\s+3,\s+29\s+June\s+2007",
            block[gcc_end_m.end() :],
            flags=re.IGNORECASE,
        )
        if not gpl_m:
            return block

        between = block[gcc_end_m.end() : gcc_end_m.end() + gpl_m.start()]
        if not _GCC_SEPARATOR_ONLY_RE.match(between):
            return block

        gpl_body = block[gcc_end_m.end() + gpl_m.start() :]
        if _norm_fsf_sha256(gcc_body) != _FSF_GCC_EXCEPTION_3_1_SHA256:
            return block
        if _norm_fsf_sha256(gpl_body) not in _FSF_GPL_3_0_SHA256_SET:
            return block

        return "\n"

    return _GCC_RUNTIME_EXCEPTION_BLOCK_RE.sub(_validate_and_replace, raw_lic)


def _strip_verified_fsf_lgpl_appendices(
    raw_lic: str,
    *,
    has_redline_classifier: bool = False,
) -> tuple[str, str | None]:
    """Strip ONLY cryptographically verified verbatim FSF LGPL-2.1/LGPL-3.0 texts and (when LGPL-3.0 is verified)
    their legally required verbatim FSF GPL-3.0 companion text.

    Because FSF LGPL-3.0 is a set of additional permissions on top of GPL-3.0, compliant packages such as
    MDAnalysis ship both full verbatim FSF LGPL-3.0 and GPL-3.0 (which includes GPLv3 Section 13 referencing AGPL).
    Stripping strictly by exact canonical SHA-256 ensures:
      - Even a 1-word tamper inside the FSF text fails SHA-256 and is scanned fail-closed.
      - Standalone GPL-3.0 packages (lacking a verified FSF LGPL-3.0 body) NEVER have GPL-3.0 stripped.
      - Any independent AGPL/GPL/SSPL/Proprietary clause before or after the FSF texts remains intact and is caught.
    """
    found_versions: set[str] = set()

    def _strip_if_hash(expected: frozenset[str], version_tag: str | None = None):
        def _cb(match: re.Match[str]) -> str:
            txt = match.group(0)
            if _norm_fsf_sha256(txt) in expected:
                if version_tag is not None:
                    found_versions.add(version_tag)
                return "\n"
            return txt

        return _cb

    out = _FSF_LGPL_3_0_BLOCK_RE.sub(_strip_if_hash(frozenset({_FSF_LGPL_3_0_SHA256}), "3.0"), raw_lic)
    out = _FSF_LGPL_2_1_BLOCK_RE.sub(_strip_if_hash(frozenset({_FSF_LGPL_2_1_SHA256}), "2.1"), out)

    # ONLY strip an accompanying verbatim FSF GPL-3.0 text when a genuine verified FSF LGPL-3.0 text is present
    # and no Trove classifier flags a red-line license (GPL/AGPL/Proprietary).
    if "3.0" in found_versions and not has_redline_classifier:
        out = _FSF_GPL_3_0_BLOCK_RE.sub(_strip_if_hash(_FSF_GPL_3_0_SHA256_SET), out, count=1)

    verified_spdx: str | None = None
    if "3.0" in found_versions:
        verified_spdx = "LGPL-3.0-or-later"
    elif "2.1" in found_versions:
        verified_spdx = "LGPL-2.1-or-later"
    return out, verified_spdx


def _detect_and_strip_fsf_lgpl_boilerplate(raw_lic: str) -> tuple[bool, str | None, str]:
    """Return `(is_fsf_lgpl_doc, lgpl_spdx, scan_text)` for strict full-document license auditing.

    Only treats `raw_lic` as a genuine FSF LGPL document when its leading non-blank lines are a clean
    FSF LGPL title + version header (rejecting prose/negation/dual-clause headers), and strips ONLY
    canonical FSF LGPL cross-reference sentences while keeping the rest of the document scanned.
    """
    non_blank = [ln.strip() for ln in raw_lic.splitlines() if ln.strip()]
    is_fsf_lgpl = False
    lgpl_spdx: str | None = None
    if len(non_blank) >= 2 and _FSF_LGPL_TITLE_RE.match(non_blank[0]):
        ver_m = _FSF_LGPL_VERSION_RE.match(non_blank[1])
        if ver_m:
            is_fsf_lgpl = True
            lgpl_spdx = "LGPL-3.0-or-later" if ver_m.group(1) else "LGPL-2.1-or-later"

    norm_scan = re.sub(r"\s+", " ", raw_lic).upper()
    if is_fsf_lgpl:
        for clause_re in _FSF_LGPL_CANONICAL_CLAUSES:
            norm_scan = clause_re.sub(" ", norm_scan)
        norm_scan = re.sub(r"\s+", " ", norm_scan).strip()
    return is_fsf_lgpl, lgpl_spdx, norm_scan


def extract_python_dist_license(meta: Any) -> str:
    """Extract normalized SPDX license string from a Python distribution's metadata (fail-closed on GPL/Proprietary)."""
    lexpr = (meta.get("License-Expression") or "").strip()
    if lexpr:
        return lexpr

    classifiers = [c for c in (meta.get_all("Classifier") or []) if c.startswith("License ::")]
    mapped_cls: list[str] = []
    for c in classifiers:
        if c in TROVE_TO_SPDX:
            spdx = TROVE_TO_SPDX[c]
            if spdx not in mapped_cls:
                mapped_cls.append(spdx)

    raw_lic = (meta.get("License") or "").strip()
    first_line = raw_lic.splitlines()[0].strip() if raw_lic else ""
    is_single_line = "\n" not in raw_lic

    if is_single_line and first_line and len(first_line) <= 64 and not first_line.lower().startswith("copyright"):
        cand = _canonicalize_single_token(first_line)
        if cand != "UNKNOWN":
            if mapped_cls and any(_is_redline_spdx(x) for x in mapped_cls):
                return " AND ".join(dict.fromkeys([cand, *mapped_cls]))
            return first_line

    # Scan the ENTIRE multiline license text (zero arbitrary character truncation cap!).
    # Strip ONLY cryptographically verified `GCC runtime library` (`GCC-exception-3.1`) blocks (e.g. scipy/libgfortran),
    # cryptographically verified verbatim FSF LGPL-2.1/LGPL-3.0 (+ LGPLv3-accompanied GPL-3.0) texts (e.g. mdanalysis),
    # and canonical FSF LGPL cross-reference sentences on strictly titled FSF LGPL documents.
    has_redline_cls = any(_is_redline_spdx(x) for x in mapped_cls)
    cleaned_lic = _strip_verified_gcc_runtime_exception_blocks(raw_lic) if raw_lic else ""
    verified_lgpl_spdx: str | None = None
    if cleaned_lic:
        cleaned_lic, verified_lgpl_spdx = _strip_verified_fsf_lgpl_appendices(
            cleaned_lic,
            has_redline_classifier=has_redline_cls,
        )
    is_fsf_lgpl, fsf_lgpl_spdx, norm_scan = _detect_and_strip_fsf_lgpl_boilerplate(cleaned_lic) if cleaned_lic else (False, None, "")

    if norm_scan:
        if "GNU AFFERO GENERAL PUBLIC LICENSE" in norm_scan or re.search(r"\bAGPL(?:[-_ ]?V?3)?\b", norm_scan):
            return "AGPL-3.0-only"
        if "SERVER SIDE PUBLIC LICENSE" in norm_scan or re.search(r"\bSSPL(?:[-_ ]?V?1)?\b", norm_scan):
            return "SSPL-1.0"
        if (
            "NON-COMMERCIAL" in norm_scan
            or "NONCOMMERCIAL" in norm_scan
            or "ACADEMIC USE ONLY" in norm_scan
            or "CC-BY-NC" in norm_scan
            or "CC BY-NC" in norm_scan
        ):
            return "NonCommercial"
        if re.search(r"\bPROPRIETARY\b", norm_scan):
            return "Proprietary"
        if "GNU GENERAL PUBLIC LICENSE" in norm_scan or re.search(r"(?<![LA])\bGPL(?:[-_ ]?V?[23])?\b", norm_scan):
            return (
                "GPL-3.0-only"
                if ("VERSION 3" in norm_scan or re.search(r"(?<![LA])\bGPL[-_ ]?V?3\b", norm_scan))
                else "GPL-2.0-only"
            )

        if is_fsf_lgpl and fsf_lgpl_spdx:
            if mapped_cls and has_redline_cls:
                return " AND ".join(dict.fromkeys([fsf_lgpl_spdx, *mapped_cls]))
            return fsf_lgpl_spdx

    if mapped_cls:
        if has_redline_cls:
            return " AND ".join(mapped_cls)
        return " OR ".join(mapped_cls)

    if verified_lgpl_spdx:
        return verified_lgpl_spdx

    if norm_scan:
        if "GNU LESSER GENERAL PUBLIC LICENSE" in norm_scan or "GNU LIBRARY GENERAL PUBLIC LICENSE" in norm_scan:
            return "LGPL-3.0-or-later" if "VERSION 3" in norm_scan else "LGPL-2.1-or-later"
        if "PERMISSION IS HEREBY GRANTED, FREE OF CHARGE" in norm_scan:
            return "MIT"
        if "REDISTRIBUTION AND USE IN SOURCE AND BINARY FORMS" in norm_scan:
            return "BSD-3-Clause"
        if "APACHE LICENSE" in norm_scan and "2.0" in norm_scan:
            return "Apache-2.0"
        if "MOZILLA PUBLIC LICENSE" in norm_scan and "2.0" in norm_scan:
            return "MPL-2.0"
        if first_line and len(first_line) <= 64 and not first_line.lower().startswith("copyright"):
            cand = _canonicalize_single_token(first_line)
            if cand != "UNKNOWN" and cand != first_line:
                return first_line

    return "NO-LICENSE"


def _check_specifier_floor(spec_str: str, floor_spec: str) -> bool:
    """Mathematically exact check that `spec_str` CANNOT accept any version strictly below `floor_spec` (e.g. >=2.8.0)."""
    floor_m = re.match(r"^>=\s*([0-9][0-9A-Za-z._-]*)$", floor_spec.strip())
    if not floor_m:
        return True
    floor_ver = Version(floor_m.group(1))
    if not spec_str.strip():
        return False

    ss = SpecifierSet(spec_str)
    has_valid_lower_bound = False

    for sp in ss:
        op = sp.operator
        raw_v = sp.version.rstrip(".*")
        try:
            v = Version(raw_v)
        except InvalidVersion:
            return False

        if op in ("==", "==="):
            if v < floor_ver:
                return False
            has_valid_lower_bound = True
        elif op == ">=" or op == ">" or op == "~=":
            if v >= floor_ver:
                has_valid_lower_bound = True
            else:
                return False
        elif op in ("<", "<=") and (v < floor_ver or (op == "<" and v == floor_ver)):
            return False

    return has_valid_lower_bound


def _find_license_text(pkg_dir: Path) -> str | None:
    entries = {p.name: p for p in pkg_dir.iterdir() if p.is_file()}
    for fname in LICENSE_FILENAMES:
        p = entries.get(fname)
        if p is not None:
            return p.read_text(encoding="utf-8", errors="replace").strip()
    lower_entries = {name.lower(): p for name, p in sorted(entries.items())}
    for fname in LICENSE_FILENAMES:
        p = lower_entries.get(fname.lower())
        if p is not None:
            return p.read_text(encoding="utf-8", errors="replace").strip()
    for p in sorted(entries.values(), key=lambda x: (x.name.lower(), x.name)):
        if p.name.lower().startswith(("license", "licence", "copying")):
            return p.read_text(encoding="utf-8", errors="replace").strip()
    return None


def _find_notice_text(pkg_dir: Path) -> str | None:
    for p in sorted((x for x in pkg_dir.iterdir() if x.is_file()), key=lambda x: (x.name.lower(), x.name)):
        if p.name.lower().startswith("notice"):
            txt = p.read_text(encoding="utf-8", errors="replace").strip()
            if txt:
                return txt
    return None


def _package_name_from_rel(rel_path: str) -> str:
    return rel_path.split("node_modules/")[-1]


def _parse_pyproject(pyproject_path: Path) -> tuple[str, list[Requirement], dict[str, list[Requirement]]]:
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    proj = data.get("project", {})
    proj_name = str(proj.get("name") or ROOT.name)
    runtime_reqs = [Requirement(r) for r in proj.get("dependencies", [])]
    opt_reqs: dict[str, list[Requirement]] = {}
    for group, items in (proj.get("optional-dependencies") or {}).items():
        opt_reqs[group] = [Requirement(r) for r in items]
    return proj_name, runtime_reqs, opt_reqs


def audit_python_dependencies(
    policy: dict[str, Any],
    report: AuditReport,
    pyproject_path: Path = PYPROJECT_FILE,
    synthetic_dists: list[dict[str, str]] | None = None,
    synthetic_requirements: list[str] | None = None,
) -> list[tuple[str, str, str, str]]:
    """Audit pyproject.toml + installed venv distributions against policy."""
    blocked = {normalize_pkg_name(k): v for k, v in (policy.get("blocked_packages_exact") or {}).items()}
    yellow_policy = policy.get("yellow_dynamic_policy") or {}
    approved_yellow = {normalize_pkg_name(k) for k in (yellow_policy.get("approved_yellow_packages") or {})}
    version_floors = {normalize_pkg_name(k): v for k, v in (yellow_policy.get("version_floors") or {}).items()}

    proj_name = ROOT.name
    runtime_reqs: list[Requirement] = []
    opt_reqs: dict[str, list[Requirement]] = {}

    if synthetic_requirements is not None:
        runtime_reqs = [Requirement(r) for r in synthetic_requirements]
    elif pyproject_path.exists():
        proj_name, runtime_reqs, opt_reqs = _parse_pyproject(pyproject_path)

    all_declared: list[tuple[str, Requirement]] = [("runtime", r) for r in runtime_reqs]
    for grp, reqs in opt_reqs.items():
        all_declared.extend((f"optional:{grp}", r) for r in reqs)

    for scope, req in all_declared:
        norm = normalize_pkg_name(req.name)
        if norm in blocked:
            report.violations.append(
                Violation("PYTHON-DECL", "BLOCKED-PKG", f"{req.name} ({scope})", blocked[norm])
            )
        if norm in version_floors:
            floor = version_floors[norm]
            if not _check_specifier_floor(str(req.specifier), floor):
                report.violations.append(
                    Violation(
                        "PYTHON-DECL",
                        "VERSION-FLOOR",
                        f"{req.name}{req.specifier} ({scope})",
                        f"Must enforce version floor `{norm}{floor}` per license_ci_policy.json.",
                    )
                )

    dist_records: list[dict[str, Any]] = []
    if synthetic_dists is not None:
        for item in synthetic_dists:
            dist_records.append(
                {
                    "name": item["name"],
                    "norm": normalize_pkg_name(item["name"]),
                    "version": item.get("version", "0.0.0"),
                    "license": item.get("license", "NO-LICENSE"),
                    "url": item.get("url", ""),
                    "requires": item.get("requires", []),
                }
            )
    else:
        seen_norms: set[str] = set()
        for dist in importlib_metadata.distributions():
            meta: Any = dist.metadata
            raw_name = str(meta.get("Name") or "").strip()
            if not raw_name:
                continue
            norm = normalize_pkg_name(raw_name)
            if norm in seen_norms:
                continue
            seen_norms.add(norm)
            url = str(meta.get("Home-page") or "").strip()
            if not url:
                for pu in meta.get_all("Project-URL") or []:
                    if "," in pu:
                        _, candidate = pu.split(",", 1)
                        url = candidate.strip()
                        if "github.com" in url.lower() or "http" in url.lower():
                            break
            dist_records.append(
                {
                    "name": raw_name,
                    "norm": norm,
                    "version": dist.version or "0.0.0",
                    "license": extract_python_dist_license(meta),
                    "url": url or f"https://pypi.org/project/{norm}/",
                    "requires": dist.requires or [],
                }
            )

    # 1b. Fail-closed check: any declared package NOT installed AND NOT in verified policy/static registry MUST NOT silently pass!
    static_known_green_or_yellow = {
        "boltz", "chai-lab", "vina", "openmm", "mdanalysis", "openfe", "gufe", "kartograf",
        "hydride", "pdb2pqr", "propka", "biotraj", "gemmi", "meeko", "rdkit", "dimorphite-dl",
        "posebusters", "numpy", "scipy", "pandas", "networkx", "pydantic", "pyyaml",
        "fastapi", "uvicorn", "python-multipart", "typer", "rich", "mcp", "httpx",
        "pytest", "ruff", "mypy", "build", "twine",
    }
    by_norm = {d["norm"]: d for d in dist_records}
    for scope, req in all_declared:
        norm = normalize_pkg_name(req.name)
        if norm in blocked:
            continue
        if norm not in by_norm and norm not in static_known_green_or_yellow and norm not in approved_yellow:
            report.violations.append(
                Violation(
                    "PYTHON-DECL",
                    "UNVERIFIED-DECLARED-PKG",
                    f"{req.name} ({scope})",
                    "Declared package is neither installed for metadata inspection nor in verified OSI compliance registry (fail-closed).",
                )
            )

    runtime_closure: set[str] = set()
    queue = [normalize_pkg_name(r.name) for r in runtime_reqs]
    for grp, reqs in opt_reqs.items():
        if grp != "dev":
            queue.extend(normalize_pkg_name(r.name) for r in reqs)
    while queue:
        cur = queue.pop(0)
        if cur in runtime_closure:
            continue
        runtime_closure.add(cur)
        d = by_norm.get(cur)
        if not d:
            continue
        for req_s in d.get("requires") or []:
            if "extra ==" in req_s or "extra==" in req_s:
                continue
            try:
                child = normalize_pkg_name(Requirement(req_s).name)
                if child not in runtime_closure:
                    queue.append(child)
            except Exception:
                continue

    proj_norm = normalize_pkg_name(proj_name)
    for d in sorted(dist_records, key=lambda x: x["norm"]):
        norm = d["norm"]
        if norm == proj_norm:
            continue
        report.python_checked += 1

        if norm in blocked:
            report.violations.append(
                Violation("PYTHON-ENV", "BLOCKED-PKG", f"{d['name']}=={d['version']}", blocked[norm])
            )
            continue

        if norm in version_floors:
            floor = version_floors[norm]
            try:
                if not SpecifierSet(floor).contains(Version(d["version"]), prereleases=True):
                    report.violations.append(
                        Violation(
                            "PYTHON-ENV",
                            "VERSION-FLOOR",
                            f"{d['name']}=={d['version']}",
                            f"Installed version violates minimum compliant floor `{norm}{floor}`.",
                        )
                    )
            except InvalidVersion:
                report.violations.append(
                    Violation("PYTHON-ENV", "INVALID-VERSION", f"{d['name']}=={d['version']}", "Cannot verify version floor.")
                )

        is_dev_only = (norm in DEV_ONLY_PYTHON_TOOLS) and (norm not in runtime_closure)
        tier, norm_lic = evaluate_spdx_expression(d["license"], policy)
        d["tier"] = tier
        d["norm_license"] = norm_lic
        if tier == "denied":
            if not is_dev_only:
                report.violations.append(
                    Violation(
                        "PYTHON-ENV",
                        "DENIED-LICENSE",
                        f"{d['name']}=={d['version']}",
                        f"Disallowed or missing license `{norm_lic}`.",
                    )
                )
        elif tier == "unknown":
            if not is_dev_only:
                report.violations.append(
                    Violation(
                        "PYTHON-ENV",
                        "UNAPPROVED-LICENSE",
                        f"{d['name']}=={d['version']}",
                        f"Unrecognized license `{norm_lic}` is not in allowed green/yellow SPDX lists.",
                    )
                )
        elif tier == "yellow":
            report.yellow_packages_found.append((d["name"], d["version"], norm_lic))
            if not is_dev_only and norm not in approved_yellow and norm not in INFRA_YELLOW_ALLOWLIST:
                report.violations.append(
                    Violation(
                        "PYTHON-ENV",
                        "UNAPPROVED-YELLOW",
                        f"{d['name']}=={d['version']}",
                        f"Weak-copyleft `{norm_lic}` package is not listed in `yellow_dynamic_policy.approved_yellow_packages`.",
                    )
                )

    # Environment-independent, deterministic Python notices table (zero cross-OS/PyPI metadata drift in CI --check!)
    # Note: ALL installed packages in the active venv are STILL strictly SPDX-audited above!
    static_licenses: dict[str, tuple[str, str]] = {
        # Core runtime dependencies
        "dimorphite-dl": ("Apache-2.0", "https://durrantlab.github.io/dimorphite_dl/"),
        "fastapi": ("MIT", "https://github.com/fastapi/fastapi"),
        "gemmi": ("MPL-2.0 (unmodified external wheel dependency)", "https://github.com/project-gemmi/gemmi"),
        "httpx": ("BSD-3-Clause", "https://github.com/encode/httpx"),
        "mcp": ("MIT", "https://modelcontextprotocol.io/"),
        "meeko": ("LGPL-2.1 (unmodified external wheel dependency)", "https://github.com/forlilab/meeko"),
        "networkx": ("BSD-3-Clause", "https://networkx.org/"),
        "numpy": ("BSD-3-Clause", "https://numpy.org/"),
        "pandas": ("BSD-3-Clause", "https://pandas.pydata.org/"),
        "posebusters": ("BSD-3-Clause", "https://github.com/maabuu/posebusters"),
        "pydantic": ("MIT", "https://github.com/pydantic/pydantic"),
        "python-multipart": ("Apache-2.0", "https://github.com/Kludex/python-multipart"),
        "pyyaml": ("MIT", "https://pyyaml.org/"),
        "rdkit": ("BSD-3-Clause", "https://www.rdkit.org/"),
        "rich": ("MIT", "https://github.com/Textualize/rich"),
        "scipy": ("BSD-3-Clause", "https://scipy.org/"),
        "typer": ("MIT", "https://github.com/fastapi/typer"),
        "uvicorn": ("BSD-3-Clause", "https://github.com/Kludex/uvicorn"),
        # Optional extras & policy-approved transitive weak-copyleft wheels
        "boltz": ("MIT", "https://github.com/jwohlwend/boltz"),
        "chai-lab": ("Apache-2.0 (code; review upstream model weight terms)", "https://github.com/chaidiscovery/chai-lab"),
        "vina": ("Apache-2.0", "https://github.com/ccsb-scripps/AutoDock-Vina"),
        "openmm": ("MIT / LGPL (unmodified external wheel dependency)", "https://openmm.org/"),
        "mdanalysis": ("LGPL-3.0-or-later (unmodified external wheel dependency)", "https://www.mdanalysis.org/"),
        "openfe": ("MIT", "https://openfree.energy/"),
        "gufe": ("MIT", "https://github.com/OpenFreeEnergy/gufe"),
        "kartograf": ("MIT", "https://github.com/OpenFreeEnergy/kartograf"),
        "hydride": ("BSD-3-Clause", "https://hydride.biotite-python.org/"),
        "pdb2pqr": ("BSD-3-Clause", "https://github.com/Electrostatics/pdb2pqr"),
        "propka": ("LGPL-2.1-only (unmodified external wheel dependency)", "https://github.com/jensengroup/propka"),
        "biotraj": ("LGPL-2.1-or-later (unmodified external wheel dependency)", "https://github.com/biotite-dev/biotraj"),
    }

    req_scope: dict[str, tuple[str, str]] = {}
    for r in runtime_reqs:
        req_scope[normalize_pkg_name(r.name)] = (str(r.specifier) or "any", "runtime")
    for grp, reqs in opt_reqs.items():
        if grp == "dev":
            continue
        for r in reqs:
            nm = normalize_pkg_name(r.name)
            if nm not in req_scope:
                req_scope[nm] = (str(r.specifier) or "any", f"optional:{grp}")

    # Always record policy-approved weak-copyleft transitive packages deterministically (zero env drift!)
    for y_pkg in ("propka", "biotraj"):
        if y_pkg in approved_yellow and y_pkg not in req_scope:
            req_scope[y_pkg] = ("transitive", "transitive:prep")

    approved_yellow_desc = {
        normalize_pkg_name(k): str(v).strip()
        for k, v in (yellow_policy.get("approved_yellow_packages") or {}).items()
    }
    runtime_summary: list[tuple[str, str, str, str]] = []
    for norm in sorted(req_scope.keys()):
        spec_str, scope = req_scope[norm]
        if norm in static_licenses:
            lic, url = static_licenses[norm]
            runtime_summary.append((norm, f"{spec_str} [{scope}]", lic, url))
        else:
            canonical_url = f"https://pypi.org/project/{norm}/"
            d = by_norm.get(norm)
            if d is None:
                lic = "see PyPI"
            elif d.get("tier") in ("denied", "unknown"):
                lic = f"Non-compliant ({d.get('norm_license') or d['license']})"
            elif norm in approved_yellow_desc:
                lic = approved_yellow_desc[norm]
            elif d.get("tier") == "yellow":
                lic = f"{d.get('norm_license') or d['license']} (unmodified external wheel dependency)"
            else:
                lic = "Permissive (OSI-approved; CI-verified)"
            runtime_summary.append((norm, f"{spec_str} [{scope}]", lic, canonical_url))
    return runtime_summary


def audit_npm_dependencies(
    policy: dict[str, Any],
    report: AuditReport,
    lock_file: Path = LOCK_FILE,
    node_modules: Path = NODE_MODULES,
    synthetic_lock: dict[str, Any] | None = None,
) -> list[tuple[str, str, str, Path | None]]:
    """Audit ALL npm dependencies (runtime, dev, and @types) against policy and collect shipped packages."""
    blocked = {normalize_pkg_name(k): v for k, v in (policy.get("blocked_packages_exact") or {}).items()}
    yellow_policy = policy.get("yellow_dynamic_policy") or {}
    approved_yellow = {normalize_pkg_name(k) for k in (yellow_policy.get("approved_yellow_packages") or {})}

    if synthetic_lock is not None:
        lock = synthetic_lock
        check_disk = False
    else:
        if not lock_file.exists():
            report.violations.append(
                Violation("NPM-LOCK", "MISSING-LOCKFILE", str(lock_file), "Frontend package-lock.json is missing.")
            )
            return []
        if not node_modules.exists():
            raise RuntimeError(
                f"Missing {node_modules}. Run `npm ci` inside web/ before generating THIRD_PARTY_NOTICES.md."
            )
        lock = json.loads(lock_file.read_text(encoding="utf-8"))
        check_disk = True

    packages: dict[str, dict[str, Any]] = lock.get("packages", {})
    collected: list[tuple[str, str, str, Path | None]] = []
    seen: set[tuple[str, str]] = set()
    missing_required: list[str] = []
    found_shipped_dev: set[str] = set()

    for rel_path, meta in sorted(packages.items()):
        if not rel_path or not rel_path.startswith("node_modules/"):
            continue
        inferred_name = _package_name_from_rel(rel_path)
        norm = normalize_pkg_name(inferred_name)
        report.npm_checked += 1

        if norm in blocked:
            report.violations.append(
                Violation("NPM-LOCK", "BLOCKED-PKG", f"{inferred_name} ({rel_path})", blocked[norm])
            )
            continue

        is_dev = meta.get("dev") is True
        is_shipped_dev = inferred_name in SHIPPED_DEV_NPM_PACKAGES
        is_types = inferred_name.startswith("@types/")

        pkg_dir: Path | None = None
        if check_disk and (not is_dev or is_shipped_dev) and not is_types:
            pkg_dir = node_modules.parent / rel_path
            if not pkg_dir.exists():
                if meta.get("optional") is True and not is_shipped_dev:
                    continue
                missing_required.append(rel_path)
                continue
            pkg_json = pkg_dir / "package.json"
            if not pkg_json.exists():
                missing_required.append(f"{rel_path}/package.json")
                continue
            pj = json.loads(pkg_json.read_text(encoding="utf-8"))
            name = str(pj.get("name") or inferred_name)
            ver = str(pj.get("version") or meta.get("version") or "")
            raw_lic = pj.get("license") or meta.get("license") or ""
            if isinstance(raw_lic, dict):
                raw_lic = raw_lic.get("type") or ""
            lic = str(raw_lic).strip() or "NO-LICENSE"
        else:
            name = str(meta.get("name") or inferred_name)
            ver = str(meta.get("version") or "")
            raw_lic = meta.get("license") or ""
            if isinstance(raw_lic, dict):
                raw_lic = raw_lic.get("type") or ""
            lic = str(raw_lic).strip() or "NO-LICENSE"

        tier, norm_lic = evaluate_spdx_expression(lic, policy)
        if tier in ("denied", "unknown"):
            resolved_fallback = False
            if pkg_dir is not None and lic.upper().startswith("SEE LICENSE"):
                ltxt = _find_license_text(pkg_dir) or ""
                if "PERMISSION IS HEREBY GRANTED, FREE OF CHARGE" in ltxt.upper():
                    tier, norm_lic = "green", "MIT"
                    resolved_fallback = True
            if not resolved_fallback:
                gate_tag = "NPM-DEV" if (is_dev and not is_shipped_dev) else "NPM-RUNTIME"
                report.violations.append(
                    Violation(
                        gate_tag,
                        "DENIED-LICENSE" if tier == "denied" else "UNAPPROVED-LICENSE",
                        f"{name}@{ver}",
                        f"Frontend package has non-compliant or missing license `{norm_lic}`.",
                    )
                )
        elif tier == "yellow":
            report.yellow_packages_found.append((name, ver, norm_lic))
            is_approved_build_yellow = is_dev and (not is_shipped_dev) and (norm in APPROVED_DEV_BUILD_YELLOW_NPM)
            if not is_approved_build_yellow and norm not in approved_yellow:
                report.violations.append(
                    Violation(
                        "NPM-RUNTIME" if (not is_dev or is_shipped_dev) else "NPM-DEV",
                        "UNAPPROVED-YELLOW",
                        f"{name}@{ver}",
                        f"Weak-copyleft `{norm_lic}` npm package cannot be bundled or used without policy approval.",
                    )
                )

        if (is_dev and not is_shipped_dev) or is_types:
            continue

        if is_shipped_dev:
            found_shipped_dev.add(name)
        if (name, ver) in seen:
            continue
        seen.add((name, ver))
        collected.append((name, ver, lic, pkg_dir))

    if missing_required:
        preview = ", ".join(missing_required[:10])
        raise RuntimeError(
            f"Incomplete web/node_modules: {len(missing_required)} required frontend package(s) missing ({preview}). "
            "Run `npm ci` inside web/ before building a release."
        )

    if check_disk and SHIPPED_DEV_NPM_PACKAGES:
        missing_dev = sorted(SHIPPED_DEV_NPM_PACKAGES - found_shipped_dev)
        if missing_dev:
            raise RuntimeError(
                f"Expected shipped CSS/build package(s) missing from web/node_modules: {', '.join(missing_dev)}."
            )

    return collected


def _build_blocked_import_regex(policy: dict[str, Any]) -> re.Pattern[str]:
    """Dynamically derive forbidden Python & JS/TS import names directly from policy['blocked_packages_exact']."""
    tokens: set[str] = set()
    for pkg in (policy.get("blocked_packages_exact") or {}):
        raw = pkg.strip().lower()
        tokens.add(raw)
        tokens.add(raw.replace("-", "_"))
        for suf in ("-py", "-wheel", "_py", "_wheel"):
            if raw.endswith(suf):
                stem = raw[: -len(suf)]
                tokens.add(stem)
                tokens.add(stem.replace("-", "_"))
    escaped = "|".join(re.escape(t) for t in sorted(tokens, key=len, reverse=True) if t)
    return re.compile(
        rf"(?:^\s*(?:import|from)\s+({escaped})(?:[_\w]*)\b"
        rf"|from\s+['\"]({escaped})(?:[-_/\w]*)['\"]"
        rf"|(?:require|import|__import__)\(\s*['\"]({escaped})(?:[-_/\w]*)['\"]\s*\)"
        rf"|(?:import_module|find_spec)\(\s*['\"]({escaped})(?:[._\w]*)['\"])",
        flags=re.MULTILINE | re.IGNORECASE,
    )


_CYCPEPT_RE = re.compile(r"CycPeptMPDB_v1\.2|CycPeptMPDB_Peptide_All\.csv", flags=re.IGNORECASE)
_UNIMOD_BUNDLE_RE = re.compile(r"CREATE\s+TABLE\s+.*unimod_crossref|unimod\.xml", flags=re.IGNORECASE)
_PROTENIX_V2_RE = re.compile(r"protenix[-_]?v2", flags=re.IGNORECASE)
_SAP_PATENT_RE = re.compile(r"def\s+(?:compute_sap|spatial_aggregation_propensity|sap_mutation_recommend)\b")
_FORBIDDEN_BINARY_NAME_RE = re.compile(
    r"(?:^|[-_/\\])(gnina|smina|openbabel|libopenbabel|obabel|babel|obconformer|obprop|obchiral)(?:[\d._-]|$)",
    flags=re.IGNORECASE,
)
_BINARY_EXTS = {".exe", ".dll", ".so", ".dylib", ".bin", ".appimage", ".wasm", ".a", ".lib"}
_VERSIONED_SO_RE = re.compile(r"\.so(?:\.\d+)+$", flags=re.IGNORECASE)
_EXEC_MAGIC_PREFIXES = (
    b"MZ",
    b"\x7fELF",
    b"\x00asm",          # WebAssembly binary
    b"\xca\xfe\xba\xbe",  # Mach-O universal / Java class
    b"\xfe\xed\xfa\xce",  # Mach-O 32-bit BE
    b"\xce\xfa\xed\xfe",  # Mach-O 32-bit LE
    b"\xfe\xed\xfa\xcf",  # Mach-O 64-bit BE
    b"\xcf\xfa\xed\xfe",  # Mach-O 64-bit LE
)
_TEXT_SAFE_EXTS = {".py", ".ts", ".tsx", ".js", ".jsx", ".json", ".yaml", ".yml", ".sql", ".md", ".txt", ".toml", ".cfg", ".cif", ".pdb", ".sdf", ".csv", ".tsv", ".svg", ".html", ".css"}


def _looks_like_binary_file(fpath: Path) -> bool:
    suf = fpath.suffix.lower()
    if suf in _BINARY_EXTS or _VERSIONED_SO_RE.search(fpath.name):
        return True
    if suf in _TEXT_SAFE_EXTS:
        # Still inspect magic bytes so a binary disguised as .txt or .dat is caught!
        try:
            head = fpath.read_bytes()[:4]
            return any(head.startswith(m) for m in _EXEC_MAGIC_PREFIXES)
        except Exception:
            return False
    if suf == "":
        return True
    try:
        head = fpath.read_bytes()[:4]
        return any(head.startswith(m) for m in _EXEC_MAGIC_PREFIXES)
    except Exception:
        return False


def _strip_scoped_allowed_lines(text: str, rel_posix: str, rule_id: str) -> str:
    """Only strip lines carrying `# compliance-allow: <RULE_ID>` if `(rel_posix, rule_id)` is explicitly allowlisted."""
    if (rel_posix, rule_id) not in SCOPED_SOURCE_ALLOWLIST:
        return text
    marker = f"compliance-allow: {rule_id}"
    return "\n".join(ln for ln in text.splitlines() if marker not in ln)


_ARCHIVE_SUFFIXES = (".whl", ".zip", ".tar.gz", ".tgz", ".tar", ".tar.bz2", ".tar.xz")


def audit_distribution_archives(dist_dir: Path, report: AuditReport) -> None:
    """Inspect archives (.whl/.zip/.tar*) for bundled GPL binaries (name + magic bytes); FAIL CLOSED on corrupt archives."""
    if not dist_dir.exists():
        return
    for arc in sorted(dist_dir.iterdir()):
        if not arc.is_file():
            continue
        low_name = arc.name.lower()
        if not any(low_name.endswith(s) for s in _ARCHIVE_SUFFIXES):
            continue
        entries: list[tuple[str, bytes]] = []
        try:
            if low_name.endswith((".whl", ".zip")):
                with zipfile.ZipFile(arc) as zf:
                    for info in zf.infolist():
                        if info.is_dir():
                            continue
                        head = zf.open(info, "r").read(4)
                        entries.append((info.filename, head))
            else:
                with tarfile.open(arc, "r:*") as tf:
                    for ti in tf.getmembers():
                        if not ti.isfile():
                            continue
                        fh = tf.extractfile(ti)
                        head = fh.read(4) if fh is not None else b""
                        entries.append((ti.name, head))
        except Exception as exc:
            report.violations.append(
                Violation(
                    "BINARY-IP",
                    "CORRUPT-ARCHIVE",
                    arc.name,
                    f"Archive could not be opened/audited (fail-closed): {exc}",
                )
            )
            continue
        for member, head in entries:
            base = Path(member).name
            if not base:
                continue
            suf = Path(base).suffix.lower()
            has_magic = any(head.startswith(m) for m in _EXEC_MAGIC_PREFIXES)
            is_bin_name = suf in _BINARY_EXTS or bool(_VERSIONED_SO_RE.search(base)) or (suf == "" and "/" not in base)
            if _FORBIDDEN_BINARY_NAME_RE.search(base) and (has_magic or is_bin_name or suf not in _TEXT_SAFE_EXTS):
                report.violations.append(
                    Violation(
                        "BINARY-IP",
                        "BINARY-NO-GPL-BUNDLING",
                        f"{arc.name}:{member}",
                        f"Built archive `{arc.name}` bundles forbidden GPL-linked binary `{base}`.",
                    )
                )


def audit_source_tree(
    scan_dirs: Path | list[Path],
    report: AuditReport,
    policy: dict[str, Any] | None = None,
    repo_root: Path | None = None,
    binary_scan_root: Path | None = None,
) -> None:
    """Scan source files for forbidden imports/IP AND walk the ENTIRE repo root (including static_ui!) for GPL binaries."""
    pol = policy or load_policy()
    import_re = _build_blocked_import_regex(pol)
    dirs = [scan_dirs] if isinstance(scan_dirs, Path) else list(scan_dirs)
    exts = {".py", ".ts", ".tsx", ".js", ".jsx", ".json", ".yaml", ".yml", ".sql"}
    source_skip_parts = {"static_ui", "node_modules", "__pycache__", ".venv", "venv", ".git", "dist", "build", ".pytest_cache", ".mypy_cache", ".ruff_cache"}
    # Do NOT skip `static_ui` during binary scan so bundled binaries dropped in static_ui/ are always caught!
    binary_skip_parts = {"node_modules", "__pycache__", ".venv", "venv", ".git", "dist", "build", ".pytest_cache", ".mypy_cache", ".ruff_cache"}

    bin_roots = [binary_scan_root] if binary_scan_root is not None else dirs
    seen_bins: set[Path] = set()
    for b_root in bin_roots:
        if not b_root.exists():
            continue
        for fpath in sorted(b_root.rglob("*")):
            if not fpath.is_file() or fpath in seen_bins:
                continue
            if any(part in binary_skip_parts for part in fpath.parts):
                continue
            seen_bins.add(fpath)
            rel_base = repo_root or (b_root if binary_scan_root is not None else b_root.parent)
            rel = str(fpath.relative_to(rel_base)) if rel_base in fpath.parents else str(fpath)
            if _FORBIDDEN_BINARY_NAME_RE.search(fpath.name) and _looks_like_binary_file(fpath):
                report.violations.append(
                    Violation(
                        "BINARY-IP",
                        "BINARY-NO-GPL-BUNDLING",
                        rel,
                        f"Forbidden GPL-linked binary `{fpath.name}` must never be bundled anywhere in repository/wheel.",
                    )
                )

    # 0b. Scan static_ui JS bundles for forbidden dynamic import() / require() of blocked packages
    static_ui_dir = (repo_root or Path(".")) / "src" / "figdock" / "static_ui"
    if static_ui_dir.exists():
        for js_file in sorted(static_ui_dir.rglob("*.js")):
            txt = js_file.read_text(encoding="utf-8", errors="replace")
            for m in import_re.finditer(txt):
                pkg_hit = next((g for g in m.groups() if g), "unknown")
                rel_js = str(js_file.relative_to(repo_root)) if repo_root and repo_root in js_file.parents else str(js_file)
                report.violations.append(
                    Violation("SOURCE-IP", "BLOCKED-IMPORT", rel_js, f"Forbidden import of blocked package `{pkg_hit}` in built static_ui.")
                )

    for root_dir in dirs:
        if not root_dir.exists():
            continue
        for fpath in sorted(root_dir.rglob("*")):
            if not fpath.is_file():
                continue
            if any(part in source_skip_parts for part in fpath.parts):
                continue
            if fpath.suffix.lower() not in exts:
                continue
            if fpath.name in ("collect_third_party_notices.py", "license_ci_policy.json", "package-lock.json"):
                continue

            rel_base = repo_root or root_dir.parent
            rel = str(fpath.relative_to(rel_base)) if rel_base in fpath.parents else str(fpath)
            rel_posix = Path(rel).as_posix()
            report.source_files_checked += 1
            text = fpath.read_text(encoding="utf-8", errors="replace")

            # 1. Blocked package imports (NO allowlist escape ever!)
            for m in import_re.finditer(text):
                pkg_hit = next((g for g in m.groups() if g), "unknown")
                report.violations.append(
                    Violation("SOURCE-IP", "BLOCKED-IMPORT", rel, f"Forbidden import of blocked package `{pkg_hit}`.")
                )
            # 2. Scoped rule checks (keyed by exact repo-relative POSIX path!)
            if _CYCPEPT_RE.search(_strip_scoped_allowed_lines(text, rel_posix, "DATA-CYCPEPTMPDB-NC")):
                report.violations.append(
                    Violation("SOURCE-IP", "DATA-CYCPEPTMPDB-NC", rel, "References non-commercial CycPeptMPDB dataset.")
                )
            if _UNIMOD_BUNDLE_RE.search(text):
                report.violations.append(
                    Violation("SOURCE-IP", "DATA-UNIMOD-COPYLEFT", rel, "Bundles copyleft Unimod table/XML into MIT core.")
                )
            if _PROTENIX_V2_RE.search(_strip_scoped_allowed_lines(text, rel_posix, "WEIGHTS-PROTENIX-V2")):
                report.violations.append(
                    Violation("SOURCE-IP", "WEIGHTS-PROTENIX-V2", rel, "References proprietary Protenix-v2 weights.")
                )
            if _SAP_PATENT_RE.search(text):
                report.violations.append(
                    Violation(
                        "SOURCE-IP",
                        "PATENT-SAP-US9922164B2",
                        rel,
                        "Implements MIT/Novartis SAP formula (US9922164B2 active until 2029-06-19).",
                    )
                )


def run_full_compliance_audit(
    root: Path = ROOT,
    policy_path: Path | None = None,
    skip_npm: bool = False,
    skip_source: bool = False,
    synthetic_dists: list[dict[str, str]] | None = None,
    synthetic_requirements: list[str] | None = None,
    synthetic_lock: dict[str, Any] | None = None,
) -> tuple[AuditReport, list[tuple[str, str, str, Path | None]], list[tuple[str, str, str, str]]]:
    """Run all compliance gates and return (report, npm_packages, python_packages)."""
    policy = load_policy(policy_path or (root / "packaging" / "license_ci_policy.json"))
    report = AuditReport()

    py_pkgs = audit_python_dependencies(
        policy=policy,
        report=report,
        pyproject_path=root / "pyproject.toml",
        synthetic_dists=synthetic_dists,
        synthetic_requirements=synthetic_requirements,
    )

    npm_pkgs: list[tuple[str, str, str, Path | None]] = []
    if not skip_npm:
        lock_file = root / "web" / "package-lock.json"
        if synthetic_lock is not None or (root / "web").exists():
            npm_pkgs = audit_npm_dependencies(
                policy=policy,
                report=report,
                lock_file=lock_file,
                node_modules=root / "web" / "node_modules",
                synthetic_lock=synthetic_lock,
            )

    if not skip_source:
        audit_source_tree(
            [root / "src", root / "web" / "src", root / "packaging"],
            report,
            policy=policy,
            repo_root=root,
            binary_scan_root=root,
        )
        audit_distribution_archives(root / "dist", report)

    return report, npm_pkgs, py_pkgs


def build_notices_text(root: Path = ROOT, policy_path: Path | None = None) -> tuple[str, int, AuditReport]:
    """Run full compliance audit and render deterministic THIRD_PARTY_NOTICES.md."""
    report, collected, py_pkgs = run_full_compliance_audit(root=root, policy_path=policy_path)
    policy = load_policy(policy_path or (root / "packaging" / "license_ci_policy.json"))

    proj_name = root.name
    if (root / "pyproject.toml").exists():
        proj_name, _, _ = _parse_pyproject(root / "pyproject.toml")
    display_map = {"figmol": "FigMOL Studio", "seqclone": "SeqClone", "figdock": "FigDock"}
    display_name = display_map.get(proj_name, proj_name)

    lines: list[str] = [
        "# Third-Party Licenses & Notices",
        "",
        f"{display_name} is licensed under the MIT License (see [LICENSE](./LICENSE)).",
        "This file is auto-generated and CI-enforced via `packaging/collect_third_party_notices.py --check` against `packaging/license_ci_policy.json` (schema "
        f"`{policy.get('schema_version', '1.1.0')}`, audit date `{policy.get('audit_date', '2026-12-25')}`).",
        "",
        "> Zero GPL / AGPL / Academic-NonCommercial / Proprietary dependencies or GPL-linked binaries (e.g. `molscrub`, `openbabel`, `smina`, bundled `gnina`) are permitted anywhere in Python runtime, npm lockfiles, or repository assets. Any violation fails CI immediately.",
        "",
        "---",
        "",
        "## 1. Frontend Runtime & Emitted CSS Dependencies (Full Verbatim Notices)",
        "",
        "| Package | Version | License |",
        "| :--- | :--- | :--- |",
    ]
    for name, ver, lic, _ in collected:
        lines.append(f"| `{name}` | `{ver}` | {lic} |")
    lines.append("")

    for name, ver, lic, pkg_dir in collected:
        lic_txt = _find_license_text(pkg_dir) if pkg_dir is not None else None
        notice_txt = _find_notice_text(pkg_dir) if pkg_dir is not None else None
        lines.append(f"### {name} ({ver}) - {lic}")
        lines.append("")
        if lic_txt:
            lines.append("```text")
            lines.append(lic_txt)
            lines.append("```")
        else:
            lines.append(
                f"Declared license in package.json: `{lic}` (no separate LICENSE file shipped by upstream package)."
            )
        if notice_txt:
            lines.append("")
            lines.append("Upstream `NOTICE`:")
            lines.append("")
            lines.append("```text")
            lines.append(notice_txt)
            lines.append("```")
        lines.append("")

    lines.extend(
        [
            "---",
            "",
            "## 2. Python Runtime Dependencies (Installed Separately via PyPI)",
            "",
            "| Package | Specifier | License | Project URL |",
            "| :--- | :--- | :--- | :--- |",
        ]
    )
    for name, spec_str, lic, url in py_pkgs:
        lines.append(f"| `{name}` | `{spec_str}` | {lic} | {url} |")

    lines.extend(
        [
            "",
            "> **License & IP Compatibility Note**: All bundled frontend assets and Python dependencies use permissive OSI-approved licenses (MIT, BSD, Apache-2.0, ISC, 0BSD, MIT-CMU, PSF-2.0, CC0-1.0, CC-BY-4.0) or policy-approved unmodified weak-copyleft wheels (`gemmi` MPL-2.0; `meeko>=0.6.0` LGPL-2.1; optional `propka` LGPL-2.1, `mdanalysis>=2.8.0` LGPL-3.0+, `mdtraj` LGPL-2.1+, `openmm` MIT/LGPL). No GPL/AGPL/non-commercial dependencies are required or permitted.",
            "",
            "## 3. Compliance Policy & Patent/Data/Binary Guards",
            "",
            "- Automated CI policy: [`packaging/license_ci_policy.json`](./packaging/license_ci_policy.json)",
            "- Enforced guards: `PATENT-SAP-US9922164B2` (no MIT/Novartis SAP formula before 2029-06-19), `DATA-CYCPEPTMPDB-NC`, `DATA-UNIMOD-COPYLEFT`, `WEIGHTS-PROTENIX-V2`, `BINARY-NO-GPL-BUNDLING` (never bundle `gnina`/`smina`/`openbabel`).",
            "",
        ]
    )
    return "\n".join(lines), len(collected), report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Full-stack CI license/IP compliance gate & THIRD_PARTY_NOTICES.md generator."
    )
    parser.add_argument("--check", action="store_true", help="Run full gate and verify THIRD_PARTY_NOTICES.md is up to date.")
    parser.add_argument("--policy-only", action="store_true", help="Run full gate without checking THIRD_PARTY_NOTICES.md drift.")
    parser.add_argument("--skip-npm", action="store_true", help="Skip frontend npm audit (Python-only CI job).")
    parser.add_argument("--policy", type=Path, default=POLICY_FILE, help="Path to license_ci_policy.json.")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON audit report.")
    args = parser.parse_args()

    if args.policy_only:
        report, _, _ = run_full_compliance_audit(root=ROOT, policy_path=args.policy, skip_npm=args.skip_npm)
        if args.json:
            print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        elif not report.ok:
            print(f"ERROR: Compliance gate FAILED with {len(report.violations)} violation(s):", file=sys.stderr)
            for v in report.violations:
                print(f"  - {v.format()}", file=sys.stderr)
            return 1
        else:
            print(
                f"OK: License & IP gate PASSED ({report.python_checked} Python pkgs, "
                f"{report.npm_checked} npm pkgs, {report.source_files_checked} source files)."
            )
        return 0 if report.ok else 1

    rendered, count, report = build_notices_text(root=ROOT, policy_path=args.policy)
    if not report.ok:
        if args.json:
            print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        else:
            print(f"ERROR: Compliance gate FAILED with {len(report.violations)} violation(s):", file=sys.stderr)
            for v in report.violations:
                print(f"  - {v.format()}", file=sys.stderr)
        return 1

    if args.check:
        if not OUT_FILE.exists():
            print(f"ERROR: {OUT_FILE.name} does not exist.", file=sys.stderr)
            return 1
        current = OUT_FILE.read_text(encoding="utf-8").replace("\r\n", "\n")
        if current != rendered:
            print(
                f"ERROR: {OUT_FILE.name} is out of date. Run `python packaging/collect_third_party_notices.py`.",
                file=sys.stderr,
            )
            diff_lines = list(
                difflib.unified_diff(
                    current.splitlines(),
                    rendered.splitlines(),
                    fromfile=f"{OUT_FILE.name} (committed)",
                    tofile=f"{OUT_FILE.name} (rendered)",
                    n=2,
                    lineterm="",
                )
            )
            for dl in diff_lines[:60]:
                print(dl, file=sys.stderr)
            return 1
        if args.json:
            print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        else:
            print(
                f"OK: Full-stack compliance gate PASSED & {OUT_FILE.name} is up to date "
                f"({report.python_checked} Python pkgs, {count} shipped npm pkgs / {report.npm_checked} lock entries, "
                f"{report.source_files_checked} source files)."
            )
        return 0

    OUT_FILE.write_text(rendered, encoding="utf-8", newline="\n")
    print(
        f"Generated {OUT_FILE.name}: {count} frontend packages, {report.python_checked} Python packages audited, "
        f"{OUT_FILE.stat().st_size // 1024} KB"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
