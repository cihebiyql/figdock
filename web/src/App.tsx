import React, { useCallback, useEffect, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  Box,
  CheckCircle2,
  Cpu,
  FlaskConical,
  GitBranch,
  Layers,
  Play,
  RefreshCw,
  Send,
  ShieldCheck,
  XCircle,
} from 'lucide-react';
import { apiFetch } from './api';
import { PocketCanvas3D, PreviewData } from './components/PocketCanvas3D';

type StepTab = 'prep' | 'pocket' | 'dock' | 'validate' | 'handoff';

interface EngineInfo {
  name: string;
  display_name: string;
  category: string;
  license: string;
  available: boolean;
  version: string | null;
  score_unit: string;
  notes: string;
}

interface EnginesResponse {
  version: string;
  offline_mode: boolean;
  compute: {
    os_name: string;
    cpu_count: number;
    nvidia_gpu_detected: boolean;
    gpu_name: string | null;
    gpu_vram_mb: number | null;
    wsl_available: boolean;
    recommended_modes: string[];
  };
  engines: Record<string, EngineInfo>;
  benchmarks: Record<string, { name: string; native_ligand: string; sample_smiles: string; available_locally: boolean }>;
}

const DEFAULT_SMILES =
  'CCCc1ccccc1O JZ4_native\nCCCCc1ccccc1O JZ4_butyl\nCCCc1ccc(F)cc1O JZ4_4F\nCCCc1ccc(C[NH3+])cc1O JZ4_charged';

export default function App() {
  const [tab, setTab] = useState<StepTab>('prep');
  const [envInfo, setEnvInfo] = useState<EnginesResponse | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  // Step 1: Prep state
  const [benchmarkId, setBenchmarkId] = useState('3HTB');
  const [ph, setPh] = useState(7.4);
  const [keepMetals, setKeepMetals] = useState(true);
  const [keepCofactors, setKeepCofactors] = useState(true);
  const [keepWaters, setKeepWaters] = useState(false);
  const [receptorRes, setReceptorRes] = useState<Record<string, unknown> | null>(null);
  const [smilesText, setSmilesText] = useState(DEFAULT_SMILES);
  const [ligandRes, setLigandRes] = useState<Record<string, unknown> | null>(null);

  // Step 2: Pocket state
  const [boxCenter, setBoxCenter] = useState<[number, number, number]>([0, 0, 0]);
  const [boxSize, setBoxSize] = useState<[number, number, number]>([20, 20, 20]);
  const [residueSel, setResidueSel] = useState('A:99,A:102,A:111');
  const [pocketRes, setPocketRes] = useState<Record<string, unknown> | null>(null);
  const [previewData, setPreviewData] = useState<PreviewData | null>(null);

  // Step 3: Docking & Async Job Ledger state
  const [selectedEngine, setSelectedEngine] = useState<'vina' | 'unidock' | 'boltz2' | 'chai1' | 'gnina_ext_cli'>('vina');
  const [backendMode, setBackendMode] = useState<'auto' | 'local' | 'remote_bundle'>('auto');
  const [scoring, setScoring] = useState<'vina' | 'vinardo'>('vina');
  const [exhaustiveness, setExhaustiveness] = useState(8);
  const [jobs, setJobs] = useState<Array<Record<string, unknown>>>([]);

  // Step 4: PoseBusters & SAR Ranking state
  const [hardPbGate, setHardPbGate] = useState(true);
  const [rankingRes, setRankingRes] = useState<Record<string, unknown> | null>(null);

  // Step 5: OpenFE & FigMOL Handoff state
  const [openfeTopology, setOpenfeTopology] = useState<'mst' | 'star' | 'lomap'>('mst');
  const [openfeRes, setOpenfeRes] = useState<Record<string, unknown> | null>(null);
  const [handoffRes, setHandoffRes] = useState<Record<string, unknown> | null>(null);

  const loadEnv = useCallback(async () => {
    try {
      const data = await apiFetch<EnginesResponse>('/api/engines');
      setEnvInfo(data);
    } catch (e) {
      setErrorMsg(e instanceof Error ? e.message : String(e));
    }
  }, []);

  const refreshJobs = useCallback(async () => {
    try {
      const data = await apiFetch<{ jobs: Array<Record<string, unknown>> }>('/api/jobs');
      setJobs(data.jobs || []);
    } catch {
      /* ignore transient poll error */
    }
  }, []);

  const refreshPreview = useCallback(async () => {
    try {
      const data = await apiFetch<PreviewData>('/api/preview/coords');
      setPreviewData(data);
      if (data.pocket_box?.center?.length === 3 && data.pocket_box?.size?.length === 3) {
        setBoxCenter(data.pocket_box.center as [number, number, number]);
        setBoxSize(data.pocket_box.size as [number, number, number]);
      }
    } catch {
      /* ignore */
    }
  }, []);

  useEffect(() => {
    void loadEnv();
    void refreshJobs();
  }, [loadEnv, refreshJobs]);

  const hasActiveJob = jobs.some((j) => j.status === 'queued' || j.status === 'running');
  useEffect(() => {
    if (!hasActiveJob) return;
    const t = setInterval(() => {
      void refreshJobs();
    }, 1500);
    return () => clearInterval(t);
  }, [hasActiveJob, refreshJobs]);

  const handleCancelJob = (jobId: string) =>
    runAction(`Canceling job ${jobId}...`, async () => {
      await apiFetch(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, { method: 'POST' });
      await refreshJobs();
    });

  const runAction = async (label: string, fn: () => Promise<void>) => {
    setErrorMsg(null);
    setBusy(label);
    try {
      await fn();
    } catch (e) {
      setErrorMsg(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(null);
    }
  };

  const handleBenchmarkChange = (id: string) => {
    setBenchmarkId(id);
    const sample = envInfo?.benchmarks?.[id]?.sample_smiles;
    if (sample) setSmilesText(sample);
  };

  const handlePrepReceptor = () =>
    runAction('Preparing receptor (Gemmi + PDB2PQR/PROPKA + Meeko)...', async () => {
      const res = await apiFetch<Record<string, unknown>>('/api/prep/receptor', {
        body: {
          benchmark_id: benchmarkId,
          ph,
          keep_metals: keepMetals,
          keep_cofactors: keepCofactors,
          keep_bridge_waters: keepWaters,
        },
      });
      setReceptorRes(res);
      const ab = res.auto_pocket_box as { center?: number[]; size?: number[] } | null;
      if (ab?.center?.length === 3 && ab?.size?.length === 3) {
        setBoxCenter(ab.center as [number, number, number]);
        setBoxSize(ab.size as [number, number, number]);
        setPocketRes(ab);
      }
      await refreshPreview();
    });

  const handleUploadReceptor = (file: File) =>
    runAction(`Preparing uploaded receptor ${file.name}...`, async () => {
      const fd = new FormData();
      fd.append('file', file);
      fd.append('ph', String(ph));
      fd.append('keep_metals', String(keepMetals));
      fd.append('keep_cofactors', String(keepCofactors));
      const res = await apiFetch<Record<string, unknown>>('/api/prep/receptor-upload', { formData: fd });
      setReceptorRes(res);
      await refreshPreview();
    });

  const handlePrepLigands = () =>
    runAction('Preparing ligands (RDKit MolStandardize + Dimorphite-DL + ETKDGv3 + Meeko)...', async () => {
      const res = await apiFetch<Record<string, unknown>>('/api/prep/ligands', {
        body: { smiles_text: smilesText, ph, ph_window: 0.5 },
      });
      setLigandRes(res);
    });

  const handleDefinePocket = (mode: 'reference_ligand' | 'residue_selection' | 'manual' | 'blind') =>
    runAction(`Computing pocket (${mode})...`, async () => {
      const res = await apiFetch<Record<string, unknown>>('/api/pocket/define', {
        body: {
          mode,
          residue_selectors: mode === 'residue_selection' ? residueSel : undefined,
          center: mode === 'manual' ? boxCenter : undefined,
          size: mode === 'manual' ? boxSize : undefined,
        },
      });
      setPocketRes(res);
      const b = (mode === 'blind' ? ((res.pockets as Array<Record<string, unknown>>)?.[0] ?? null) : res) as {
        center?: number[];
        size?: number[];
      } | null;
      if (b?.center?.length === 3 && b?.size?.length === 3) {
        setBoxCenter(b.center as [number, number, number]);
        setBoxSize(b.size as [number, number, number]);
      }
      await refreshPreview();
    });

  const handleSubmitDock = () =>
    runAction(`Submitting ${selectedEngine} job...`, async () => {
      await apiFetch('/api/jobs/dock', {
        body: {
          engine: selectedEngine,
          backend_mode: backendMode,
          scoring,
          exhaustiveness,
          num_modes: 5,
          seed: 42,
          run_sync: false,
        },
      });
      await refreshJobs();
    });

  const handleValidateRank = () =>
    runAction('Running PoseBusters v0.6.5 hard gate & consensus ranking...', async () => {
      const res = await apiFetch<Record<string, unknown>>('/api/validate/rank', {
        body: { hard_pb_gate: hardPbGate, max_poses_to_bust: 20 },
      });
      setRankingRes(res);
      await refreshPreview();
    });

  const handleOpenFE = () =>
    runAction('Building OpenFE RBFE perturbation network & charge pre-flight audit...', async () => {
      const res = await apiFetch<Record<string, unknown>>('/api/openfe/export', {
        body: { topology: openfeTopology },
      });
      setOpenfeRes(res);
    });

  const handleHandoff = () =>
    runAction('Exporting standard FigMOL Studio triage bundle...', async () => {
      const res = await apiFetch<Record<string, unknown>>('/api/handoff/figmol', {
        body: { top_n: 20 },
      });
      setHandoffRes(res);
    });

  const steps: { id: StepTab; label: string; icon: React.ReactNode }[] = [
    { id: 'prep', label: '1. PrepWizard & LigPrep', icon: <FlaskConical className="w-4 h-4" /> },
    { id: 'pocket', label: '2. Pocket & 3D Box', icon: <Box className="w-4 h-4" /> },
    { id: 'dock', label: '3. Engines & Jobs', icon: <Cpu className="w-4 h-4" /> },
    { id: 'validate', label: '4. PoseBusters & SAR', icon: <ShieldCheck className="w-4 h-4" /> },
    { id: 'handoff', label: '5. OpenFE & FigMOL', icon: <GitBranch className="w-4 h-4" /> },
  ];

  const rejectedLigands = ((ligandRes?.rejected_ligands as Array<{ input_id: string; raw_input: string; reason: string }>) || []);
  const preparedVariants = ((ligandRes?.variants as Array<Record<string, unknown>>) || []);
  const rankedPoses = ((rankingRes?.ranked_poses as Array<Record<string, unknown>>) || []);

  return (
    <div className="min-h-screen flex flex-col bg-slate-50 text-slate-900">
      <header className="bg-slate-900 text-white border-b border-slate-800 px-6 py-3.5 flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-3">
          <div className="w-9 h-9 rounded-lg bg-teal-500/20 border border-teal-400/40 flex items-center justify-center text-teal-300">
            <Layers className="w-5 h-5" />
          </div>
          <div>
            <h1 className="text-base font-bold tracking-tight flex items-center gap-2">
              FigDock Studio
              <span className="text-xs font-mono px-2 py-0.5 rounded bg-teal-500/20 text-teal-200">
                v{envInfo?.version || '0.1.0'} · MIT · Zero GPL
              </span>
            </h1>
            <p className="text-xs text-slate-400">
              Local-First AI Molecular Docking, Virtual Screening &amp; CADD Affinity Funnel (127.0.0.1 Sandbox)
            </p>
          </div>
        </div>
        <div className="flex items-center gap-3 text-xs text-slate-300">
          {envInfo?.compute && (
            <span className="px-2.5 py-1 rounded-md bg-slate-800 border border-slate-700 font-mono">
              {envInfo.compute.cpu_count} CPU
              {envInfo.compute.nvidia_gpu_detected ? ` · ${envInfo.compute.gpu_name}` : ''}
            </span>
          )}
          <span
            className={`px-2.5 py-1 rounded-md font-medium ${
              envInfo?.offline_mode ? 'bg-amber-500/20 text-amber-200 border border-amber-500/40' : 'bg-emerald-500/20 text-emerald-200 border border-emerald-500/40'
            }`}
          >
            {envInfo?.offline_mode ? 'Air-Gap Offline' : 'Local-First Private'}
          </span>
        </div>
      </header>

      <nav className="bg-white border-b border-slate-200 px-6 py-2 flex flex-wrap gap-2">
        {steps.map((s) => (
          <button
            key={s.id}
            type="button"
            onClick={() => setTab(s.id)}
            className={`inline-flex items-center gap-2 px-3.5 py-2 rounded-lg text-sm font-medium transition ${
              tab === s.id
                ? 'bg-teal-700 text-white shadow-sm'
                : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900'
            }`}
          >
            {s.icon}
            {s.label}
          </button>
        ))}
      </nav>

      {busy && (
        <div className="mx-6 mt-4 px-4 py-2.5 rounded-lg bg-teal-50 border border-teal-200 text-teal-900 text-sm flex items-center gap-2">
          <RefreshCw className="w-4 h-4 animate-spin" />
          <span>{busy}</span>
        </div>
      )}

      {errorMsg && (
        <div className="mx-6 mt-4 px-4 py-2.5 rounded-lg bg-red-50 border border-red-200 text-red-800 text-sm flex items-center gap-2">
          <AlertTriangle className="w-4 h-4 shrink-0" />
          <span>{errorMsg}</span>
        </div>
      )}

      <main className="flex-1 p-6 max-w-7xl w-full mx-auto space-y-6">
        {tab === 'prep' && (
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <section className="bg-white rounded-xl border border-slate-200 p-5 shadow-xs space-y-4">
              <h2 className="text-base font-bold text-slate-900">Receptor Preparation (PrepWizard Equivalent)</h2>
              <div className="grid grid-cols-2 gap-3 text-sm">
                <label className="col-span-2 block">
                  <span className="text-xs font-semibold text-slate-600">CC0 Benchmark Complex</span>
                  <select
                    value={benchmarkId}
                    onChange={(e) => handleBenchmarkChange(e.target.value)}
                    className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm bg-white"
                  >
                    {Object.entries(envInfo?.benchmarks || {}).map(([id, b]) => (
                      <option key={id} value={id}>
                        {b.name}
                      </option>
                    ))}
                  </select>
                </label>
                <label className="block">
                  <span className="text-xs font-semibold text-slate-600">Target pH</span>
                  <input
                    type="number"
                    step="0.1"
                    min="2"
                    max="12"
                    value={ph}
                    onChange={(e) => setPh(Number(e.target.value))}
                    className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-1.5 text-sm"
                  />
                </label>
                <label className="block">
                  <span className="text-xs font-semibold text-slate-600">Or Upload Local CIF / PDB</span>
                  <input
                    type="file"
                    accept=".cif,.mmcif,.pdb"
                    onChange={(e) => {
                      const f = e.target.files?.[0];
                      if (f) void handleUploadReceptor(f);
                    }}
                    className="mt-1 w-full text-xs text-slate-600"
                  />
                </label>
              </div>
              <div className="flex flex-wrap gap-4 text-xs text-slate-700">
                <label className="inline-flex items-center gap-1.5">
                  <input type="checkbox" checked={keepMetals} onChange={(e) => setKeepMetals(e.target.checked)} />
                  Protect Catalytic Metals (ZN/MG/CA/FE)
                </label>
                <label className="inline-flex items-center gap-1.5">
                  <input type="checkbox" checked={keepCofactors} onChange={(e) => setKeepCofactors(e.target.checked)} />
                  Protect Cofactors (HEM/FAD/NAD/ATP)
                </label>
                <label className="inline-flex items-center gap-1.5">
                  <input type="checkbox" checked={keepWaters} onChange={(e) => setKeepWaters(e.target.checked)} />
                  Keep Pocket Bridge Waters
                </label>
              </div>
              <button
                type="button"
                onClick={handlePrepReceptor}
                disabled={Boolean(busy) || (envInfo?.benchmarks?.[benchmarkId]?.available_locally === false)}
                className="w-full py-2.5 rounded-lg bg-teal-700 hover:bg-teal-800 text-white font-semibold text-sm disabled:opacity-50"
              >
                Clean, Protonate (pH {ph}) &amp; Compile Meeko PDBQT
              </button>

              {receptorRes && (
                <div className="rounded-lg bg-slate-50 border border-slate-200 p-3 text-xs space-y-1.5">
                  <div className="font-semibold text-slate-800 flex items-center gap-1.5">
                    <CheckCircle2 className="w-4 h-4 text-emerald-600" />
                    Receptor Ready: {String(receptorRes.pdb_name)} ({String(receptorRes.protonation_method_used)})
                  </div>
                  <div className="text-slate-600">
                    Valid Meeko monomers: <b>{String(receptorRes.meeko_valid_monomers)}</b> · Protected metals:{' '}
                    <b>{((receptorRes.kept as { metals?: unknown[] })?.metals || []).length}</b> · Protected cofactors:{' '}
                    <b>{((receptorRes.kept as { cofactors?: unknown[] })?.cofactors || []).length}</b> · Extracted ligands:{' '}
                    <b>{((receptorRes.extracted_ligands as unknown[]) || []).length}</b>
                  </div>
                </div>
              )}
            </section>

            <section className="bg-white rounded-xl border border-slate-200 p-5 shadow-xs space-y-4">
              <h2 className="text-base font-bold text-slate-900">Ligand Preparation (LigPrep + Dimorphite-DL)</h2>
              <textarea
                rows={6}
                value={smilesText}
                onChange={(e) => setSmilesText(e.target.value)}
                placeholder="SMILES ID (one per line) or CSV with smiles,id header"
                className="w-full rounded-lg border border-slate-300 p-3 font-mono text-xs"
              />
              <button
                type="button"
                onClick={handlePrepLigands}
                disabled={Boolean(busy)}
                className="w-full py-2.5 rounded-lg bg-slate-900 hover:bg-slate-800 text-white font-semibold text-sm disabled:opacity-50"
              >
                Desalt + Dimorphite-DL pH {ph} + ETKDGv3 3D + Meeko PDBQT
              </button>

              {rejectedLigands.length > 0 && (
                <div className="rounded-lg bg-red-50 border border-red-200 p-3 text-xs space-y-1">
                  <div className="font-bold text-red-800 flex items-center gap-1.5">
                    <XCircle className="w-4 h-4" />
                    Rejected Ligands ({rejectedLigands.length} — zero silent drops)
                  </div>
                  {rejectedLigands.map((r, i) => (
                    <div key={i} className="text-red-700 font-mono">
                      {r.input_id}: {r.reason}
                    </div>
                  ))}
                </div>
              )}

              {preparedVariants.length > 0 && (
                <div className="max-h-56 overflow-auto rounded-lg border border-slate-200">
                  <table className="w-full text-xs">
                    <thead className="bg-slate-100 text-slate-600 sticky top-0">
                      <tr>
                        <th className="text-left p-2">Variant</th>
                        <th className="p-2">Q</th>
                        <th className="p-2">MW</th>
                        <th className="p-2">LogP</th>
                        <th className="p-2">Flags</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {preparedVariants.map((v) => (
                        <tr key={String(v.variant_id)}>
                          <td className="p-2 font-mono font-medium">{String(v.variant_id)}</td>
                          <td className="p-2 text-center">{Number(v.formal_charge) >= 0 ? `+${v.formal_charge}` : String(v.formal_charge)}</td>
                          <td className="p-2 text-center">{String(v.mw)}</td>
                          <td className="p-2 text-center">{String(v.logp)}</td>
                          <td className="p-2 text-center">
                            {Boolean(v.desalted) && <span className="px-1.5 py-0.5 rounded bg-blue-100 text-blue-800 mr-1">Desalted</span>}
                            {Boolean(v.is_macrocycle) && <span className="px-1.5 py-0.5 rounded bg-purple-100 text-purple-800 mr-1">Macro</span>}
                            {((v.pains_alerts as string[]) || []).length > 0 && (
                              <span className="px-1.5 py-0.5 rounded bg-amber-100 text-amber-800">PAINS</span>
                            )}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </section>
          </div>
        )}

        {tab === 'pocket' && (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
            <div className="lg:col-span-7 bg-white rounded-xl border border-slate-200 p-5 shadow-xs space-y-3">
              <h2 className="text-base font-bold text-slate-900">Interactive 3D Pocket &amp; Docking Box Preview</h2>
              <PocketCanvas3D data={previewData} boxCenter={boxCenter} boxSize={boxSize} />
              <div className="flex flex-wrap gap-2">
                <button
                  type="button"
                  onClick={() => handleDefinePocket('reference_ligand')}
                  className="px-3 py-1.5 rounded-lg bg-teal-700 text-white text-xs font-semibold"
                >
                  Auto Reference Ligand Box
                </button>
                <button
                  type="button"
                  onClick={() => handleDefinePocket('blind')}
                  className="px-3 py-1.5 rounded-lg bg-indigo-700 text-white text-xs font-semibold"
                >
                  Blind Cavity Detection
                </button>
                <button
                  type="button"
                  onClick={() => handleDefinePocket('manual')}
                  className="px-3 py-1.5 rounded-lg bg-slate-800 text-white text-xs font-semibold"
                >
                  Apply Manual Box
                </button>
              </div>
            </div>

            <div className="lg:col-span-5 bg-white rounded-xl border border-slate-200 p-5 shadow-xs space-y-4">
              <h2 className="text-base font-bold text-slate-900">Box Center &amp; Size (Angstrom)</h2>
              {(['X', 'Y', 'Z'] as const).map((axis, idx) => (
                <div key={axis} className="grid grid-cols-2 gap-3 text-xs">
                  <label>
                    <span className="font-semibold text-slate-600">Center {axis}: {boxCenter[idx].toFixed(1)} A</span>
                    <input
                      type="number"
                      step="0.5"
                      value={boxCenter[idx]}
                      onChange={(e) => {
                        const next: [number, number, number] = [...boxCenter];
                        next[idx] = Number(e.target.value);
                        setBoxCenter(next);
                      }}
                      className="mt-1 w-full rounded border border-slate-300 px-2.5 py-1 font-mono"
                    />
                  </label>
                  <label>
                    <span className="font-semibold text-slate-600">Size {axis}: {boxSize[idx].toFixed(0)} A</span>
                    <input
                      type="range"
                      min="12"
                      max="36"
                      step="1"
                      value={boxSize[idx]}
                      onChange={(e) => {
                        const next: [number, number, number] = [...boxSize];
                        next[idx] = Number(e.target.value);
                        setBoxSize(next);
                      }}
                      className="mt-2 w-full accent-teal-700"
                    />
                  </label>
                </div>
              ))}
              {Array.isArray(pocketRes?.pocket_residues) && (pocketRes.pocket_residues as Array<{ res_id: string; resname: string }>).length > 0 && (
                <div className="pt-2 border-t border-slate-200 space-y-1.5">
                  <div className="text-[11px] font-semibold text-slate-600">
                    Box-Enclosed Pocket Residues ({(pocketRes.pocket_residues as unknown[]).length})
                  </div>
                  <div className="flex flex-wrap gap-1 max-h-24 overflow-auto">
                    {(pocketRes.pocket_residues as Array<{ res_id: string; resname: string }>).slice(0, 32).map((r) => (
                      <span key={r.res_id} className="px-1.5 py-0.5 rounded bg-teal-50 border border-teal-200 text-teal-900 font-mono text-[10px]">
                        {r.resname} {r.res_id}
                      </span>
                    ))}
                  </div>
                </div>
              )}
              <div className="pt-2 border-t border-slate-200 space-y-2">
                <label className="block text-xs">
                  <span className="font-semibold text-slate-600">Residue Selection Mode (chain:seq)</span>
                  <div className="mt-1 flex gap-2">
                    <input
                      type="text"
                      value={residueSel}
                      onChange={(e) => setResidueSel(e.target.value)}
                      className="flex-1 rounded border border-slate-300 px-2.5 py-1.5 font-mono text-xs"
                    />
                    <button
                      type="button"
                      onClick={() => handleDefinePocket('residue_selection')}
                      className="px-3 py-1.5 rounded bg-slate-200 hover:bg-slate-300 text-xs font-semibold"
                    >
                      Wrap
                    </button>
                  </div>
                </label>
                {pocketRes && (
                  <div className="text-xs text-slate-600 bg-slate-50 rounded p-2.5 border border-slate-200">
                    Method: <b>{String(pocketRes.method || pocketRes.backend)}</b> · Volume:{' '}
                    <b>{String(pocketRes.volume_a3 ?? ((pocketRes.pockets as Array<{ volume_a3?: number }>)?.[0]?.volume_a3 ?? '-'))} A³</b>
                  </div>
                )}
              </div>
            </div>
          </div>
        )}

        {tab === 'dock' && (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
            <div className="lg:col-span-5 bg-white rounded-xl border border-slate-200 p-5 shadow-xs space-y-4">
              <h2 className="text-base font-bold text-slate-900">Dual-Paradigm Engine Selector</h2>
              <div className="space-y-2">
                {Object.values(envInfo?.engines || {}).map((eng) => (
                  <button
                    key={eng.name}
                    type="button"
                    onClick={() => setSelectedEngine(eng.name as typeof selectedEngine)}
                    className={`w-full text-left p-3 rounded-lg border transition ${
                      selectedEngine === eng.name ? 'border-teal-600 bg-teal-50/70' : 'border-slate-200 hover:bg-slate-50'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-sm font-bold text-slate-900">{eng.display_name}</span>
                      <span
                        className={`text-[11px] font-semibold px-2 py-0.5 rounded-full ${
                          eng.available ? 'bg-emerald-100 text-emerald-800' : 'bg-amber-100 text-amber-800'
                        }`}
                      >
                        {eng.available ? 'Local Ready' : 'Remote Bundle Only'}
                      </span>
                    </div>
                    <div className="text-[11px] text-slate-500 mt-1">{eng.license}</div>
                  </button>
                ))}
              </div>
              <div className="grid grid-cols-3 gap-2 text-xs">
                <label>
                  <span className="font-semibold text-slate-600">Backend</span>
                  <select
                    value={backendMode}
                    onChange={(e) => setBackendMode(e.target.value as typeof backendMode)}
                    className="mt-1 w-full rounded border border-slate-300 px-2 py-1.5 bg-white"
                  >
                    <option value="auto">Auto</option>
                    <option value="local">Local</option>
                    <option value="remote_bundle">Remote Slurm</option>
                  </select>
                </label>
                <label>
                  <span className="font-semibold text-slate-600">Scoring</span>
                  <select
                    value={scoring}
                    onChange={(e) => setScoring(e.target.value as typeof scoring)}
                    className="mt-1 w-full rounded border border-slate-300 px-2 py-1.5 bg-white"
                  >
                    <option value="vina">Vina</option>
                    <option value="vinardo">Vinardo</option>
                  </select>
                </label>
                <label>
                  <span className="font-semibold text-slate-600">Exhaust.</span>
                  <input
                    type="number"
                    min="1"
                    max="32"
                    value={exhaustiveness}
                    onChange={(e) => setExhaustiveness(Number(e.target.value))}
                    className="mt-1 w-full rounded border border-slate-300 px-2 py-1.5"
                  />
                </label>
              </div>
              <button
                type="button"
                onClick={handleSubmitDock}
                disabled={Boolean(busy)}
                className="w-full py-2.5 rounded-lg bg-teal-700 hover:bg-teal-800 text-white font-semibold text-sm inline-flex items-center justify-center gap-2"
              >
                <Play className="w-4 h-4" />
                Launch Persistent Job ({selectedEngine})
              </button>
            </div>

            <div className="lg:col-span-7 bg-white rounded-xl border border-slate-200 p-5 shadow-xs space-y-3">
              <div className="flex items-center justify-between">
                <h2 className="text-base font-bold text-slate-900 flex items-center gap-2">
                  <Activity className="w-4 h-4 text-teal-700" />
                  SQLite Persistent Job Ledger ({jobs.length})
                </h2>
                <button
                  type="button"
                  onClick={() => void refreshJobs()}
                  className="text-xs px-2.5 py-1 rounded border border-slate-300 hover:bg-slate-50"
                >
                  Refresh
                </button>
              </div>
              {jobs.length === 0 ? (
                <p className="text-xs text-slate-500 py-8 text-center">No jobs submitted yet in this session.</p>
              ) : (
                <div className="space-y-2.5 max-h-96 overflow-auto">
                  {jobs.map((j) => (
                    <div key={String(j.job_id)} className="rounded-lg border border-slate-200 p-3 text-xs space-y-1.5">
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-mono font-bold text-slate-800">
                          {String(j.job_id)} · {String(j.engine_name)} ({String(j.backend_mode)})
                        </span>
                        <div className="flex items-center gap-2">
                          {(j.status === 'queued' || j.status === 'running') && (
                            <button
                              type="button"
                              onClick={() => void handleCancelJob(String(j.job_id))}
                              className="px-2 py-0.5 rounded bg-red-100 hover:bg-red-200 text-red-800 font-semibold"
                            >
                              Cancel
                            </button>
                          )}
                          <span
                            className={`px-2 py-0.5 rounded-full font-semibold ${
                              j.status === 'done' || j.status === 'exported_remote'
                                ? 'bg-emerald-100 text-emerald-800'
                                : j.status === 'failed' || j.status === 'canceled'
                                ? 'bg-red-100 text-red-800'
                                : 'bg-blue-100 text-blue-800'
                            }`}
                          >
                            {String(j.status)} · {Number(j.progress || 0).toFixed(0)}%
                          </span>
                        </div>
                      </div>
                      <div className="w-full h-1.5 bg-slate-100 rounded overflow-hidden">
                        <div className="h-full bg-teal-600" style={{ width: `${Math.min(100, Number(j.progress || 0))}%` }} />
                      </div>
                      {Boolean(j.error_message) && <div className="text-red-700 font-mono">{String(j.error_message)}</div>}
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        )}

        {tab === 'validate' && (
          <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-xs space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="text-base font-bold text-slate-900">PoseBusters v0.6.5 Hard Gate &amp; Scale-Separated Ranking</h2>
                <p className="text-xs text-slate-500">
                  Units are never blended into fake kcal/mol: Vina (kcal/mol) and Boltz-2 (log10 IC50 uM proxy) stay strictly separated.
                </p>
              </div>
              <div className="flex items-center gap-3">
                <label className="text-xs inline-flex items-center gap-1.5">
                  <input type="checkbox" checked={hardPbGate} onChange={(e) => setHardPbGate(e.target.checked)} />
                  Hard PoseBusters Gate
                </label>
                <button
                  type="button"
                  onClick={handleValidateRank}
                  disabled={Boolean(busy)}
                  className="px-4 py-2 rounded-lg bg-teal-700 hover:bg-teal-800 text-white text-xs font-semibold"
                >
                  Run PoseBusters &amp; Rank
                </button>
              </div>
            </div>

            {rankedPoses.length > 0 && (
              <div className="overflow-auto rounded-lg border border-slate-200">
                <table className="w-full text-xs">
                  <thead className="bg-slate-100 text-slate-600">
                    <tr>
                      <th className="p-2 text-left">Rank</th>
                      <th className="p-2 text-left">Ligand</th>
                      <th className="p-2">Engine</th>
                      <th className="p-2">PoseBusters</th>
                      <th className="p-2">Vina (kcal/mol)</th>
                      <th className="p-2">Ref RMSD (A)</th>
                      <th className="p-2">H-Bonds</th>
                      <th className="p-2">Pareto</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {rankedPoses.map((r) => (
                      <tr key={`${r.ligand_id}-${r.pose_rank}`}>
                        <td className="p-2 font-bold">#{String(r.consensus_rank)}</td>
                        <td className="p-2 font-mono">{String(r.ligand_id)}</td>
                        <td className="p-2 text-center">{String(r.engine)}</td>
                        <td className="p-2 text-center">
                          {r.pb_valid === true ? (
                            <span className="px-2 py-0.5 rounded-full bg-emerald-100 text-emerald-800 font-semibold">PASS</span>
                          ) : r.pb_valid === false ? (
                            <span className="px-2 py-0.5 rounded-full bg-red-100 text-red-800 font-semibold">
                              FAIL ({((r.pb_failed_checks as string[]) || []).join(', ')})
                            </span>
                          ) : (
                            <span className="px-2 py-0.5 rounded-full bg-slate-100 text-slate-700 font-semibold">NOT_EVALUATED</span>
                          )}
                        </td>
                        <td className="p-2 text-center font-mono">
                          {r.vina_kcal_mol !== null && r.vina_kcal_mol !== undefined ? Number(r.vina_kcal_mol).toFixed(2) : '-'}
                        </td>
                        <td className="p-2 text-center font-mono">
                          {r.ref_rmsd_a !== null && r.ref_rmsd_a !== undefined ? Number(r.ref_rmsd_a).toFixed(2) : '-'}
                        </td>
                        <td className="p-2 text-center">{String(r.interface_hbonds ?? 0)}</td>
                        <td className="p-2 text-center">
                          {r.is_pareto_front ? (
                            <span className="px-2 py-0.5 rounded bg-blue-100 text-blue-800 font-semibold">Pareto</span>
                          ) : (
                            '-'
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        )}

        {tab === 'handoff' && (
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <section className="bg-white rounded-xl border border-slate-200 p-5 shadow-xs space-y-4">
              <div className="flex items-center justify-between">
                <h2 className="text-base font-bold text-slate-900">OpenFE (MIT) RBFE Perturbation Network</h2>
                <select
                  value={openfeTopology}
                  onChange={(e) => setOpenfeTopology(e.target.value as 'mst' | 'star' | 'lomap')}
                  className="rounded border border-slate-300 px-2.5 py-1 text-xs bg-white"
                >
                  <option value="mst">MST Topology</option>
                  <option value="star">Star Topology</option>
                  <option value="lomap">LOMAP Cycle-Closure</option>
                </select>
              </div>
              <button
                type="button"
                onClick={handleOpenFE}
                disabled={Boolean(busy)}
                className="w-full py-2.5 rounded-lg bg-indigo-700 hover:bg-indigo-800 text-white font-semibold text-sm"
              >
                Build OpenFE Network &amp; Charge/Macrocycle Pre-Flight
              </button>

              {openfeRes && (
                <div className="space-y-3">
                  {Boolean(openfeRes.has_red_light_alerts) && (
                    <div className="rounded-lg bg-red-50 border border-red-200 p-3 text-xs text-red-800 space-y-1">
                      <div className="font-bold flex items-center gap-1.5">
                        <AlertTriangle className="w-4 h-4" />
                        RED-LIGHT FEP ALERTS ({String(openfeRes.red_alert_count)})
                      </div>
                      {((openfeRes.red_alerts as Array<{ edge_id: string; message: string }>) || []).map((a, i) => (
                        <div key={i}>
                          <b>{a.edge_id}:</b> {a.message}
                        </div>
                      ))}
                    </div>
                  )}
                  {typeof openfeRes.network_svg === 'string' && (
                    <img
                      alt="OpenFE RBFE Perturbation Network"
                      src={`data:image/svg+xml;charset=utf-8,${encodeURIComponent(openfeRes.network_svg)}`}
                      className="w-full rounded-lg border border-slate-200"
                    />
                  )}
                </div>
              )}
            </section>

            <section className="bg-white rounded-xl border border-slate-200 p-5 shadow-xs space-y-4">
              <h2 className="text-base font-bold text-slate-900">One-Click Handoff to FigMOL Studio</h2>
              <p className="text-xs text-slate-600">
                Packages Top-20 poses as clean complex mmCIFs + original SDFs + sidecar metrics + formula-safe CSV + SAR SVG +
                reproducible <code>docking_recipe.yaml</code> &amp; <code>methods.txt</code> for <code>figmol triage</code>.
              </p>
              <button
                type="button"
                onClick={handleHandoff}
                disabled={Boolean(busy)}
                className="w-full py-2.5 rounded-lg bg-teal-700 hover:bg-teal-800 text-white font-semibold text-sm inline-flex items-center justify-center gap-2"
              >
                <Send className="w-4 h-4" />
                Export Standard FigMOL Studio Triage Bundle
              </button>

              {handoffRes && (
                <div className="space-y-3">
                  <div className="rounded-lg bg-emerald-50 border border-emerald-200 p-3 text-xs text-emerald-900 space-y-1">
                    <div className="font-bold">Exported {String(handoffRes.exported_count)} complexes!</div>
                    <div className="font-mono break-all">{String(handoffRes.figmol_handoff_command)}</div>
                  </div>
                  {typeof handoffRes.sar_svg === 'string' && (
                    <img
                      alt="FigDock SAR Scatter"
                      src={`data:image/svg+xml;charset=utf-8,${encodeURIComponent(handoffRes.sar_svg)}`}
                      className="w-full rounded-lg border border-slate-200"
                    />
                  )}
                </div>
              )}
            </section>
          </div>
        )}
      </main>
    </div>
  );
}
