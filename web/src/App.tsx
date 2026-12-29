import React, { useCallback, useEffect, useRef, useState } from 'react';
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
  'CCCc1ccccc1O JZ4_native\nCCCCc1ccccc1O JZ4_butyl\nCCCc1ccc(F)cc1O JZ4_4F\nCCCc1ccc(C[NH3+])cc1O JZ4_charged_amine';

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
  const [highFlexMode, setHighFlexMode] = useState(false);
  const [numConformers, setNumConformers] = useState(1);
  const [excludePains, setExcludePains] = useState(false);
  const [excludeBrenk, setExcludeBrenk] = useState(false);
  const [excludeWarheads, setExcludeWarheads] = useState(false);
  const [medchemViewFilter, setMedchemViewFilter] = useState<'all' | 'clean' | 'hide_pains' | 'hide_brenk' | 'hide_warheads' | 'alerts_only'>('all');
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
  const [gpuProfile, setGpuProfile] = useState<'rtx4090' | 'rtx3080' | 'a100' | 'cpu'>('rtx4090');
  const [scoring, setScoring] = useState<'vina' | 'vinardo'>('vina');
  const [exhaustiveness, setExhaustiveness] = useState(8);
  const [numStarts, setNumStarts] = useState(1);
  const [jobs, setJobs] = useState<Array<Record<string, unknown>>>([]);

  // Step 4: PoseBusters, SAR Ranking & AssayLink Dry-Wet Calibration state
  const [hardPbGate, setHardPbGate] = useState(true);
  const [rankingRes, setRankingRes] = useState<Record<string, unknown> | null>(null);
  const [bundleDirInput, setBundleDirInput] = useState('');
  const [bundleCollectRes, setBundleCollectRes] = useState<Record<string, unknown> | null>(null);
  const [assayInputText, setAssayInputText] = useState('');
  const [assayModality, setAssayModality] = useState<'auto' | 'kd' | 'xc50'>('auto');
  const [sarScoreMetric, setSarScoreMetric] = useState<'vina_kcal_mol' | 'vinardo_kcal_mol' | 'boltz2_affinity_pred'>('vina_kcal_mol');
  const [activeThresholdText, setActiveThresholdText] = useState('1000');
  const [allowEmbeddedFallback, setAllowEmbeddedFallback] = useState(false);
  const [sarCalRes, setSarCalRes] = useState<Record<string, unknown> | null>(null);

  // Step 5: OpenFE & FigMOL Handoff state
  const [openfeTopology, setOpenfeTopology] = useState<'mst' | 'star' | 'mst_cycle_closure'>('mst_cycle_closure');
  const [partitionByCharge, setPartitionByCharge] = useState(false);
  const [openfeRes, setOpenfeRes] = useState<Record<string, unknown> | null>(null);
  const [handoffRes, setHandoffRes] = useState<Record<string, unknown> | null>(null);
  const actionSeqRef = useRef(0);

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

  const runAction = async (label: string, fn: (seq: number) => Promise<void>) => {
    const seq = ++actionSeqRef.current;
    setErrorMsg(null);
    setBusy(label);
    try {
      await fn(seq);
    } catch (e) {
      if (seq === actionSeqRef.current) {
        setErrorMsg(e instanceof Error ? e.message : String(e));
      }
    } finally {
      if (seq === actionSeqRef.current) {
        setBusy(null);
      }
    }
  };

  const handleBenchmarkChange = (id: string) => {
    setBenchmarkId(id);
    const sample = envInfo?.benchmarks?.[id]?.sample_smiles;
    if (sample) setSmilesText(sample);
  };

  const handlePrepReceptor = () =>
    runAction('Preparing receptor (Gemmi + PDB2PQR/PROPKA + Meeko)...', async (seq) => {
      const res = await apiFetch<Record<string, unknown>>('/api/prep/receptor', {
        body: {
          benchmark_id: benchmarkId,
          ph,
          keep_metals: keepMetals,
          keep_cofactors: keepCofactors,
          keep_bridge_waters: keepWaters,
        },
      });
      if (seq !== actionSeqRef.current) return;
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
    runAction(`Preparing uploaded receptor ${file.name}...`, async (seq) => {
      const fd = new FormData();
      fd.append('file', file);
      fd.append('ph', String(ph));
      fd.append('keep_metals', String(keepMetals));
      fd.append('keep_cofactors', String(keepCofactors));
      const res = await apiFetch<Record<string, unknown>>('/api/prep/receptor-upload', { formData: fd });
      if (seq !== actionSeqRef.current) return;
      setReceptorRes(res);
      await refreshPreview();
    });

  const handlePrepLigands = () =>
    runAction('Preparing ligands (RDKit MolStandardize + Dimorphite-DL + PAINS/Brenk + ETKDGv3 + Meeko)...', async (seq) => {
      const res = await apiFetch<Record<string, unknown>>('/api/prep/ligands', {
        body: {
          smiles_text: smilesText,
          ph,
          ph_window: 0.5,
          num_conformers: numConformers,
          high_flex_mode: highFlexMode,
          exclude_pains: excludePains,
          exclude_brenk: excludeBrenk,
          exclude_covalent_warheads: excludeWarheads,
        },
      });
      if (seq !== actionSeqRef.current) return;
      setLigandRes(res);
    });

  const handleDefinePocket = (mode: 'reference_ligand' | 'residue_selection' | 'manual' | 'blind') =>
    runAction(`Computing pocket (${mode})...`, async (seq) => {
      const res = await apiFetch<Record<string, unknown>>('/api/pocket/define', {
        body: {
          mode,
          residue_selectors: mode === 'residue_selection' ? residueSel : undefined,
          center: mode === 'manual' ? boxCenter : undefined,
          size: mode === 'manual' ? boxSize : undefined,
        },
      });
      if (seq !== actionSeqRef.current) return;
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
          gpu_profile: gpuProfile,
          scoring,
          exhaustiveness,
          num_modes: 5,
          num_starts: numStarts,
          seed: 42,
          run_sync: false,
        },
      });
      if (selectedEngine === 'boltz2') {
        setSarScoreMetric('boltz2_affinity_pred');
      } else if (scoring === 'vinardo') {
        setSarScoreMetric('vinardo_kcal_mol');
      } else {
        setSarScoreMetric('vina_kcal_mol');
      }
      await refreshJobs();
    });

  const handleCollectBundle = () =>
    runAction('Verifying SHA-256 checksum integrity & ingesting remote poses...', async (seq) => {
      setBundleCollectRes(null);
      setRankingRes(null);
      const res = await apiFetch<Record<string, unknown>>('/api/bundles/collect', {
        body: {
          bundle_dir: bundleDirInput.trim(),
          require_output_seal: true,
          merge_into_session: true,
        },
      });
      if (seq !== actionSeqRef.current) return;
      setBundleCollectRes(res);
    });

  const handleValidateRank = () =>
    runAction('Running PoseBusters v0.6.5 hard gate & consensus ranking...', async (seq) => {
      const res = await apiFetch<Record<string, unknown>>('/api/validate/rank', {
        body: { hard_pb_gate: hardPbGate, max_poses_to_bust: 20 },
      });
      if (seq !== actionSeqRef.current) return;
      setRankingRes(res);
      await refreshPreview();
    });

  const handleCalibrateSar = () =>
    runAction('Calibrating FigDock scores against AssayLink wet-lab affinities...', async (seq) => {
      const parsedThr = Number(activeThresholdText);
      const thrNm = Number.isFinite(parsedThr) && parsedThr > 0 ? parsedThr : 1000;
      const res = await apiFetch<Record<string, unknown>>('/api/sar/calibrate', {
        body: {
          assay_text: assayInputText,
          modality: assayModality,
          score_metric: sarScoreMetric,
          active_threshold_nm: thrNm,
          respect_qc_gates: true,
          allow_embedded_fallback: allowEmbeddedFallback,
        },
      });
      if (seq !== actionSeqRef.current) return;
      setSarCalRes(res);
    });

  const handleLoadSampleAssayLink = () => {
    const sample = {
      schema: 'assaylink.figmol_wetlab_overlay.v1',
      constructs: [
        { construct_id: 'JZ4_native', well: 'A1', plate: 'P1', overall_qc: 'PASS', kd_nm: 120.0, k_off_identifiable: true, vina_kcal_mol: -7.2 },
        { construct_id: 'JZ4_butyl', well: 'A2', plate: 'P1', overall_qc: 'PASS', kd_nm: 65.0, k_off_identifiable: true, vina_kcal_mol: -7.8 },
        { construct_id: 'JZ4_4F', well: 'A3', plate: 'P1', overall_qc: 'PASS', kd_nm: 420.0, k_off_identifiable: true, vina_kcal_mol: -6.5 },
        { construct_id: 'JZ4_charged_amine', well: 'A4', plate: 'P1', overall_qc: 'PASS', kd_nm: 3800.0, k_off_identifiable: true, vina_kcal_mol: -5.2 },
        { construct_id: 'JZ4_censored_ctrl', well: 'A5', plate: 'P1', overall_qc: 'WARN', kd_nm: 5.0, kd_nm_upper_bound: 50.0, k_off_identifiable: false, vina_kcal_mol: -6.1 },
      ],
    };
    setAssayInputText(JSON.stringify(sample, null, 2));
  };

  const handleOpenFE = () =>
    runAction('Building OpenFE RBFE perturbation network, cycle-closure & charge pre-flight audit...', async (seq) => {
      const res = await apiFetch<Record<string, unknown>>('/api/openfe/export', {
        body: { topology: openfeTopology, partition_by_charge: partitionByCharge },
      });
      if (seq !== actionSeqRef.current) return;
      setOpenfeRes(res);
    });

  const handleHandoff = () =>
    runAction('Exporting standard FigMOL Studio triage bundle...', async (seq) => {
      const res = await apiFetch<Record<string, unknown>>('/api/handoff/figmol', {
        body: { top_n: 20 },
      });
      if (seq !== actionSeqRef.current) return;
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
  const filteredOutVariants = ((ligandRes?.filtered_out_variants as Array<{ variant_id: string; filter_reasons: string[] }>) || []);
  const preparedVariants = ((ligandRes?.variants as Array<Record<string, unknown>>) || []);
  const visibleVariants = preparedVariants.filter((v) => {
    const pains = ((v.pains_alerts as string[]) || []).length > 0;
    const brenk = ((v.brenk_alerts as string[]) || []).length > 0;
    const warheads = ((v.covalent_warheads as unknown[]) || []).length > 0;
    const status = String(v.medchem_status || 'CLEAN');
    if (medchemViewFilter === 'clean') return status === 'CLEAN';
    if (medchemViewFilter === 'hide_pains') return !pains;
    if (medchemViewFilter === 'hide_brenk') return !brenk;
    if (medchemViewFilter === 'hide_warheads') return !warheads;
    if (medchemViewFilter === 'alerts_only') return status !== 'CLEAN';
    return true;
  });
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
                    disabled={Boolean(busy)}
                    onChange={(e) => {
                      const f = e.target.files?.[0];
                      if (f) void handleUploadReceptor(f);
                    }}
                    className="mt-1 w-full text-xs text-slate-600 disabled:opacity-50"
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
                <div className="rounded-lg bg-slate-50 border border-slate-200 p-3 text-xs space-y-2">
                  <div className="font-semibold text-slate-800 flex items-center gap-1.5">
                    <CheckCircle2 className="w-4 h-4 text-emerald-600" />
                    Receptor Ready: {String(receptorRes.pdb_name)} ({String(receptorRes.protonation_method_used)})
                  </div>
                  <div className="text-slate-600">
                    Valid Meeko monomers: <b>{String(receptorRes.meeko_valid_monomers)}</b> · Protected metals:{' '}
                    <b>{((receptorRes.kept as { metals?: unknown[] })?.metals || []).length}</b> · Metal-coord locks:{' '}
                    <b>{((receptorRes.metal_coordinated_locks as unknown[]) || []).length}</b> · Protected cofactors:{' '}
                    <b>{((receptorRes.kept as { cofactors?: unknown[] })?.cofactors || []).length}</b> · Extracted ligands:{' '}
                    <b>{((receptorRes.extracted_ligands as unknown[]) || []).length}</b>
                  </div>
                  {(() => {
                    const audit = receptorRes.metal_coordination_audit as
                      | { metal_center_count?: number; red_alert_count?: number; amber_alert_count?: number; centers?: Array<Record<string, unknown>> }
                      | undefined;
                    if (!audit || !audit.metal_center_count) return null;
                    return (
                      <div className="pt-2 border-t border-slate-200 space-y-1.5">
                        <div className="font-semibold text-slate-700 flex items-center justify-between">
                          <span>Metalloenzyme Coordination Geometry QC ({audit.metal_center_count} center{audit.metal_center_count > 1 ? 's' : ''})</span>
                          <span
                            className={`px-2 py-0.5 rounded-full text-[10px] font-bold ${
                              (audit.red_alert_count || 0) > 0
                                ? 'bg-red-100 text-red-800'
                                : (audit.amber_alert_count || 0) > 0
                                ? 'bg-amber-100 text-amber-800'
                                : 'bg-emerald-100 text-emerald-800'
                            }`}
                          >
                            {(audit.red_alert_count || 0) > 0
                              ? `${audit.red_alert_count} RED`
                              : (audit.amber_alert_count || 0) > 0
                              ? `${audit.amber_alert_count} AMBER`
                              : 'GEOMETRY OK'}
                          </span>
                        </div>
                        <div className="max-h-36 overflow-auto rounded border border-slate-200 bg-white">
                          <table className="w-full text-[11px]">
                            <thead className="bg-slate-100 text-slate-600">
                              <tr>
                                <th className="p-1.5 text-left">Metal</th>
                                <th className="p-1.5">CN</th>
                                <th className="p-1.5 text-left">Geometry</th>
                                <th className="p-1.5">Mean d (Å)</th>
                                <th className="p-1.5">QC</th>
                              </tr>
                            </thead>
                            <tbody className="divide-y divide-slate-100">
                              {(audit.centers || []).map((c, cIdx) => (
                                <tr key={`${String(c.metal_id)}-${cIdx}`}>
                                  <td className="p-1.5 font-mono font-semibold">{String(c.metal_id)}</td>
                                  <td className="p-1.5 text-center">{String(c.coordination_number)}</td>
                                  <td className="p-1.5">{String(c.geometry)}</td>
                                  <td className="p-1.5 text-center font-mono">
                                    {c.mean_distance_a !== null && c.mean_distance_a !== undefined ? Number(c.mean_distance_a).toFixed(2) : '-'}
                                  </td>
                                  <td className="p-1.5 text-center">
                                    <span
                                      className={`px-1.5 py-0.5 rounded font-semibold ${
                                        c.status === 'RED'
                                          ? 'bg-red-100 text-red-800'
                                          : c.status === 'AMBER'
                                          ? 'bg-amber-100 text-amber-800'
                                          : 'bg-emerald-100 text-emerald-800'
                                      }`}
                                    >
                                      {String(c.status)}
                                    </span>
                                  </td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                        {(() => {
                          const metalAlerts = (audit.centers || []).flatMap((c) =>
                            ((c.alerts as Array<{ severity?: string; message?: string }>) || []).map((a) => ({
                              metal_id: String(c.metal_id),
                              severity: String(a.severity || 'AMBER'),
                              message: String(a.message || ''),
                            }))
                          );
                          if (!metalAlerts.length) return null;
                          return (
                            <div className="space-y-1">
                              {metalAlerts.map((al, idx) => (
                                <div
                                  key={idx}
                                  className={`px-2 py-1 rounded text-[11px] ${
                                    al.severity === 'RED'
                                      ? 'bg-red-50 border border-red-200 text-red-800'
                                      : 'bg-amber-50 border border-amber-200 text-amber-800'
                                  }`}
                                >
                                  <b>[{al.severity}]</b> {al.message}
                                </div>
                              ))}
                            </div>
                          );
                        })()}
                      </div>
                    );
                  })()}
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
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-700">
                <label className="inline-flex items-center gap-1.5">
                  <input type="checkbox" checked={highFlexMode} onChange={(e) => setHighFlexMode(e.target.checked)} />
                  High-Flex / Macrocycle Multi-Conformer Mode (ETKDGv3 cluster)
                </label>
                <label className="inline-flex items-center gap-1.5">
                  <span className="font-semibold text-slate-600">Conformers</span>
                  <input
                    type="number"
                    min="1"
                    max="16"
                    value={numConformers}
                    onChange={(e) => setNumConformers(Math.max(1, Math.min(16, Number(e.target.value) || 1)))}
                    className="w-14 rounded border border-slate-300 px-2 py-0.5 text-center font-mono"
                  />
                </label>
              </div>
              <div className="flex flex-wrap items-center gap-4 text-xs text-slate-600">
                <label className="inline-flex items-center gap-1.5">
                  <input type="checkbox" checked={excludePains} onChange={(e) => setExcludePains(e.target.checked)} />
                  Quarantine PAINS (non-destructive)
                </label>
                <label className="inline-flex items-center gap-1.5">
                  <input type="checkbox" checked={excludeBrenk} onChange={(e) => setExcludeBrenk(e.target.checked)} />
                  Quarantine Brenk (non-destructive)
                </label>
                <label className="inline-flex items-center gap-1.5">
                  <input type="checkbox" checked={excludeWarheads} onChange={(e) => setExcludeWarheads(e.target.checked)} />
                  Quarantine Warheads (non-destructive)
                </label>
              </div>
              <button
                type="button"
                onClick={handlePrepLigands}
                disabled={Boolean(busy)}
                className="w-full py-2.5 rounded-lg bg-slate-900 hover:bg-slate-800 text-white font-semibold text-sm disabled:opacity-50"
              >
                Desalt + Dimorphite-DL pH {ph} + PAINS/Brenk + ETKDGv3 3D + Meeko PDBQT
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

              {filteredOutVariants.length > 0 && (
                <div className="rounded-lg bg-amber-50 border border-amber-200 p-2.5 text-xs space-y-1">
                  <div className="font-bold text-amber-900">
                    Quarantined by MedChem Filter ({filteredOutVariants.length} — transparent ledger)
                  </div>
                  {filteredOutVariants.slice(0, 5).map((fv, i) => (
                    <div key={i} className="text-amber-800 font-mono text-[11px]">
                      {fv.variant_id}: {(fv.filter_reasons || []).join(' | ')}
                    </div>
                  ))}
                </div>
              )}

              {(preparedVariants.length > 0 || filteredOutVariants.length > 0) && (
                <div className="space-y-2.5">
                  {(() => {
                    const ms = (ligandRes?.medchem_alert_summary as Record<string, number>) || {};
                    const tp = (ligandRes?.throughput as Record<string, number>) || {};
                    return (
                      <div className="rounded-lg bg-slate-50 border border-slate-200 p-2.5 text-[11px] space-y-2">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div className="flex flex-wrap items-center gap-1.5">
                            <span className="px-2 py-0.5 rounded-full bg-emerald-100 text-emerald-800 font-semibold">
                              Clean: {ms.clean_variants ?? 0}
                            </span>
                            <span className="px-2 py-0.5 rounded-full bg-amber-100 text-amber-800 font-semibold">
                              Warn: {ms.warn_variants ?? 0}
                            </span>
                            <span className="px-2 py-0.5 rounded-full bg-red-100 text-red-800 font-semibold">
                              Alert: {ms.alert_variants ?? 0}
                            </span>
                            <span className="text-slate-600 ml-1">
                              PAINS: <b>{ms.pains_flagged_variants ?? 0}</b>
                              {(ms.quarantined_pains_variants ?? 0) > 0 ? ` (+${ms.quarantined_pains_variants} Q)` : ''} · Brenk:{' '}
                              <b>{ms.brenk_flagged_variants ?? 0}</b>
                              {(ms.quarantined_brenk_variants ?? 0) > 0 ? ` (+${ms.quarantined_brenk_variants} Q)` : ''} · Warhead:{' '}
                              <b>{ms.warhead_flagged_variants ?? 0}</b>
                              {(ms.quarantined_warhead_variants ?? 0) > 0 ? ` (+${ms.quarantined_warhead_variants} Q)` : ''} · Stereo?:{' '}
                              <b>{ms.unspecified_stereo_variants ?? 0}</b> · Donor Motif: <b>{ms.metal_chelator_variants ?? 0}</b>
                            </span>
                          </div>
                          {tp.variants_per_sec !== undefined && (
                            <span className="font-mono text-slate-500">
                              {tp.elapsed_seconds}s ({tp.variants_per_sec} var/s)
                            </span>
                          )}
                        </div>
                        {preparedVariants.length > 0 && (
                          <div className="flex flex-wrap items-center gap-1.5">
                            {(
                              [
                                ['all', `All (${preparedVariants.length})`],
                                ['clean', 'Clean Only'],
                                ['hide_pains', 'Hide PAINS'],
                                ['hide_brenk', 'Hide Brenk'],
                                ['hide_warheads', 'Hide Warheads'],
                                ['alerts_only', 'Alerts / Warns'],
                              ] as const
                            ).map(([key, label]) => (
                              <button
                                key={key}
                                type="button"
                                onClick={() => setMedchemViewFilter(key)}
                                className={`px-2 py-0.5 rounded border text-[11px] font-medium transition ${
                                  medchemViewFilter === key
                                    ? 'bg-slate-900 text-white border-slate-900'
                                    : 'bg-white text-slate-700 border-slate-300 hover:bg-slate-100'
                                }`}
                              >
                                {label}
                              </button>
                            ))}
                          </div>
                        )}
                      </div>
                    );
                  })()}
                  {preparedVariants.length > 0 && (
                  <div className="max-h-64 overflow-auto rounded-lg border border-slate-200">
                    <table className="w-full text-xs">
                      <thead className="bg-slate-100 text-slate-600 sticky top-0">
                        <tr>
                          <th className="text-left p-2">Variant</th>
                          <th className="p-2">Q</th>
                          <th className="p-2">MW / RotB</th>
                          <th className="p-2">LogP</th>
                          <th className="text-left p-2">MedChem Alerts &amp; Stereo</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100">
                        {visibleVariants.map((v) => {
                          const pains = (v.pains_alerts as string[]) || [];
                          const brenk = (v.brenk_alerts as string[]) || [];
                          const warheads = (v.covalent_warheads as Array<{ warhead: string }>) || [];
                          const physchem = (v.physchem_alerts as string[]) || [];
                          const chelators = (v.metal_chelator_motifs as string[]) || [];
                          const unspecStereo = Number(v.unspecified_chiral_count || 0) + Number(v.unspecified_ez_count || 0);
                          const status = String(v.medchem_status || 'CLEAN');
                          return (
                            <tr key={String(v.variant_id)}>
                              <td className="p-2 font-mono font-medium">{String(v.variant_id)}</td>
                              <td className="p-2 text-center">
                                {Number(v.formal_charge) >= 0 ? `+${v.formal_charge}` : String(v.formal_charge)}
                              </td>
                              <td className="p-2 text-center font-mono">
                                {String(v.mw)} / {String(v.rotatable_bonds ?? 0)}
                              </td>
                              <td className="p-2 text-center font-mono">{String(v.logp)}</td>
                              <td className="p-2">
                                <div className="flex flex-wrap gap-1">
                                  {status === 'CLEAN' && (
                                    <span className="px-1.5 py-0.5 rounded bg-emerald-100 text-emerald-800 font-semibold text-[10px]">
                                      CLEAN
                                    </span>
                                  )}
                                  {pains.length > 0 && (
                                    <span
                                      title={pains.join('; ')}
                                      className="px-1.5 py-0.5 rounded bg-red-100 text-red-800 font-semibold text-[10px]"
                                    >
                                      PAINS ({pains.length})
                                    </span>
                                  )}
                                  {brenk.length > 0 && (
                                    <span
                                      title={brenk.join('; ')}
                                      className="px-1.5 py-0.5 rounded bg-amber-100 text-amber-800 font-semibold text-[10px]"
                                    >
                                      BRENK ({brenk.length})
                                    </span>
                                  )}
                                  {warheads.length > 0 && (
                                    <span
                                      title={warheads.map((w) => w.warhead).join(', ')}
                                      className="px-1.5 py-0.5 rounded bg-rose-100 text-rose-800 font-semibold text-[10px]"
                                    >
                                      Warhead:{warheads[0].warhead}
                                    </span>
                                  )}
                                  {unspecStereo > 0 && (
                                    <span className="px-1.5 py-0.5 rounded bg-orange-100 text-orange-800 font-semibold text-[10px]">
                                      {Boolean(v.stereo_truncated) ? `StereoTrunc(${unspecStereo})` : `Stereo?(${unspecStereo})`}
                                    </span>
                                  )}
                                  {Boolean(v.desalted) && (
                                    <span className="px-1.5 py-0.5 rounded bg-blue-100 text-blue-800 text-[10px]">Desalted</span>
                                  )}
                                  {Boolean(v.is_macrocycle) && (
                                    <span className="px-1.5 py-0.5 rounded bg-purple-100 text-purple-800 text-[10px]">Macro</span>
                                  )}
                                  {chelators.length > 0 && (
                                    <span
                                      title={chelators.join(', ')}
                                      className="px-1.5 py-0.5 rounded bg-teal-100 text-teal-800 text-[10px]"
                                    >
                                      Chelator:{chelators[0]}
                                    </span>
                                  )}
                                  {physchem
                                    .filter((a) => !a.startsWith('Macrocycle') && !a.startsWith('Stereo'))
                                    .slice(0, 2)
                                    .map((al) => (
                                      <span key={al} className="px-1.5 py-0.5 rounded bg-slate-200 text-slate-700 text-[10px]">
                                        {al}
                                      </span>
                                    ))}
                                </div>
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                  )}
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
                  disabled={Boolean(busy)}
                  onClick={() => handleDefinePocket('reference_ligand')}
                  className="px-3 py-1.5 rounded-lg bg-teal-700 hover:bg-teal-800 text-white text-xs font-semibold disabled:opacity-50"
                >
                  Auto Reference Ligand Box
                </button>
                <button
                  type="button"
                  disabled={Boolean(busy)}
                  onClick={() => handleDefinePocket('blind')}
                  className="px-3 py-1.5 rounded-lg bg-indigo-700 hover:bg-indigo-800 text-white text-xs font-semibold disabled:opacity-50"
                >
                  Blind Cavity Detection
                </button>
                <button
                  type="button"
                  disabled={Boolean(busy)}
                  onClick={() => handleDefinePocket('manual')}
                  className="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-900 text-white text-xs font-semibold disabled:opacity-50"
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
                      disabled={Boolean(busy)}
                      onClick={() => handleDefinePocket('residue_selection')}
                      className="px-3 py-1.5 rounded bg-slate-200 hover:bg-slate-300 text-xs font-semibold disabled:opacity-50"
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
              <div className="grid grid-cols-2 gap-2.5 text-xs">
                <label>
                  <span className="font-semibold text-slate-600">Backend Mode</span>
                  <select
                    value={backendMode}
                    onChange={(e) => setBackendMode(e.target.value as typeof backendMode)}
                    className="mt-1 w-full rounded border border-slate-300 px-2.5 py-1.5 bg-white"
                  >
                    <option value="auto">Auto</option>
                    <option value="local">Local</option>
                    <option value="remote_bundle">Remote Slurm</option>
                  </select>
                </label>
                <label>
                  <span className="font-semibold text-slate-600">Target GPU Profile</span>
                  <select
                    value={gpuProfile}
                    onChange={(e) => setGpuProfile(e.target.value as typeof gpuProfile)}
                    className="mt-1 w-full rounded border border-slate-300 px-2.5 py-1.5 bg-white"
                  >
                    <option value="rtx4090">RTX 4090 (24 GB)</option>
                    <option value="rtx3080">RTX 3080 (10 GB)</option>
                    <option value="a100">A100 (80 GB)</option>
                    <option value="cpu">CPU Only</option>
                  </select>
                </label>
                <label>
                  <span className="font-semibold text-slate-600">Scoring Function</span>
                  <select
                    value={scoring}
                    onChange={(e) => setScoring(e.target.value as typeof scoring)}
                    className="mt-1 w-full rounded border border-slate-300 px-2.5 py-1.5 bg-white"
                  >
                    <option value="vina">Vina</option>
                    <option value="vinardo">Vinardo</option>
                  </select>
                </label>
                <label>
                  <span className="font-semibold text-slate-600">Exhaustiveness</span>
                  <input
                    type="number"
                    min="1"
                    max="32"
                    value={exhaustiveness}
                    onChange={(e) => setExhaustiveness(Number(e.target.value))}
                    className="mt-1 w-full rounded border border-slate-300 px-2.5 py-1.5"
                  />
                </label>
                <label className="col-span-2">
                  <span className="font-semibold text-slate-600">Multi-Start Vina Seeds (1–8, RMSD-deduped)</span>
                  <input
                    type="number"
                    min="1"
                    max="8"
                    value={numStarts}
                    onChange={(e) => setNumStarts(Math.max(1, Math.min(8, Number(e.target.value) || 1)))}
                    className="mt-1 w-full rounded border border-slate-300 px-2.5 py-1.5"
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
                      {(() => {
                        const resObj = j.result as { bundle_rel_dir?: string; bundle_dir?: string } | undefined;
                        const relDir = resObj?.bundle_rel_dir || resObj?.bundle_dir;
                        if (!relDir) return null;
                        return (
                          <div className="flex flex-wrap items-center justify-between gap-2 pt-1 text-[11px] text-slate-600">
                            <span className="font-mono truncate max-w-md" title={relDir}>
                              Bundle: {relDir}
                            </span>
                            <button
                              type="button"
                              onClick={() => {
                                setBundleDirInput(relDir);
                                setTab('validate');
                              }}
                              className="px-2 py-0.5 rounded bg-indigo-50 hover:bg-indigo-100 border border-indigo-200 text-indigo-800 font-semibold"
                            >
                              Load into Step 4 Ingest
                            </button>
                          </div>
                        );
                      })()}
                      {Boolean(j.error_message) && <div className="text-red-700 font-mono">{String(j.error_message)}</div>}
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        )}

        {tab === 'validate' && (
          <div className="space-y-6">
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

            <div className="rounded-lg bg-slate-50 border border-slate-200 p-3 flex flex-wrap items-center gap-2 text-xs">
              <span className="font-semibold text-slate-700">Ingest Verified Remote Bundle (SHA-256 Checksum Seal):</span>
              <input
                type="text"
                value={bundleDirInput}
                onChange={(e) => setBundleDirInput(e.target.value)}
                placeholder="Session-relative bundle folder (e.g. run_boltz2_42/job_xxx; verifies outputs/outputs.sha256)"
                className="flex-1 min-w-56 rounded border border-slate-300 px-2.5 py-1 font-mono text-xs bg-white"
              />
              <button
                type="button"
                onClick={handleCollectBundle}
                disabled={Boolean(busy) || !bundleDirInput.trim()}
                className="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-900 text-white font-semibold disabled:opacity-50"
              >
                Verify Checksums &amp; Merge
              </button>
              {bundleCollectRes && (
                <span
                  className={`px-2 py-0.5 rounded-full font-semibold ${
                    bundleCollectRes.output_seal_verified
                      ? 'bg-emerald-100 text-emerald-800'
                      : 'bg-amber-100 text-amber-800'
                  }`}
                >
                  {bundleCollectRes.output_seal_verified ? 'SHA-256 Verified' : 'Unsealed Bundle'} · +
                  {String(bundleCollectRes.added_pose_count ?? bundleCollectRes.ingested_pose_count ?? 0)}{' '}
                  {String(bundleCollectRes.engine || '')} poses
                </span>
              )}
            </div>

            {rankingRes && Boolean(rankingRes.metric_weights) && (
              <div className="flex flex-wrap items-center gap-2 text-[11px] text-slate-600 bg-teal-50/60 border border-teal-200/70 rounded-lg px-3 py-2">
                <span className="font-semibold text-teal-900">Scale-Separated Balanced Weights:</span>
                {Object.entries((rankingRes.metric_weights as Record<string, number>) || {}).map(([m, w]) => (
                  <span key={m} className="px-1.5 py-0.5 rounded bg-white border border-teal-200 font-mono text-teal-900">
                    {m}={w}
                  </span>
                ))}
              </div>
            )}

            {rankedPoses.length > 0 && (
              <div className="overflow-auto rounded-lg border border-slate-200">
                <table className="w-full text-xs">
                  <thead className="bg-slate-100 text-slate-600">
                    <tr>
                      <th className="p-2 text-left">Rank</th>
                      <th className="p-2 text-left">Ligand</th>
                      <th className="p-2">Engine</th>
                      <th className="p-2">PoseBusters</th>
                      <th className="p-2">Native Score</th>
                      <th className="p-2">ΔSASA (Å²)</th>
                      <th className="p-2">Ref RMSD (Å)</th>
                      <th className="p-2">Dual Consensus</th>
                      <th className="p-2">H-Bonds / Metal</th>
                      <th className="p-2">Pareto</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {rankedPoses.map((r) => (
                      <tr key={`${r.consensus_rank}-${r.engine}-${r.ligand_id}-${r.pose_rank}`}>
                        <td className="p-2 font-bold">#{String(r.consensus_rank)}</td>
                        <td className="p-2 font-mono">{String(r.ligand_id)}</td>
                        <td className="p-2 text-center">
                          <span
                            className={`px-1.5 py-0.5 rounded font-mono text-[10px] font-semibold ${
                              r.engine === 'boltz2' ? 'bg-indigo-100 text-indigo-800' : 'bg-slate-100 text-slate-700'
                            }`}
                          >
                            {String(r.engine)}
                          </span>
                        </td>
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
                        <td
                          className="p-2 text-center font-mono"
                          title={envInfo?.engines?.[String(r.engine || '')]?.score_unit || 'Native engine score'}
                        >
                          {r.gnina_cnn_score !== null && r.gnina_cnn_score !== undefined
                            ? `CNN ${Number(r.gnina_cnn_score).toFixed(2)} [0-1]${
                                r.gnina_cnn_affinity !== null && r.gnina_cnn_affinity !== undefined
                                  ? ` · aff=${Number(r.gnina_cnn_affinity).toFixed(2)}`
                                  : ''
                              }`
                            : r.vina_kcal_mol !== null && r.vina_kcal_mol !== undefined
                            ? `${Number(r.vina_kcal_mol).toFixed(2)} kcal/mol`
                            : r.vinardo_kcal_mol !== null && r.vinardo_kcal_mol !== undefined
                            ? `${Number(r.vinardo_kcal_mol).toFixed(2)} kcal/mol (Vinardo)`
                            : r.boltz2_affinity_pred !== null && r.boltz2_affinity_pred !== undefined
                            ? `${Number(r.boltz2_affinity_pred).toFixed(2)} log10(IC50 uM) proxy${
                                r.boltz2_affinity_prob !== null && r.boltz2_affinity_prob !== undefined
                                  ? ` · P=${Number(r.boltz2_affinity_prob).toFixed(2)}`
                                  : ''
                              }`
                            : r.chai1_aggregate_score !== null && r.chai1_aggregate_score !== undefined
                            ? `Chai-1 agg ${Number(r.chai1_aggregate_score).toFixed(2)} [0-1]${
                                r.chai1_iptm !== null && r.chai1_iptm !== undefined
                                  ? ` · ipTM=${Number(r.chai1_iptm).toFixed(2)}`
                                  : ''
                              }`
                            : '-'}
                        </td>
                        <td className="p-2 text-center font-mono">
                          {r.buried_dsasa_a2 !== null && r.buried_dsasa_a2 !== undefined ? Number(r.buried_dsasa_a2).toFixed(1) : '-'}
                        </td>
                        <td className="p-2 text-center font-mono">
                          {r.ref_rmsd_a !== null && r.ref_rmsd_a !== undefined ? Number(r.ref_rmsd_a).toFixed(2) : '-'}
                        </td>
                        <td className="p-2 text-center">
                          {r.cross_engine_rmsd_a !== null && r.cross_engine_rmsd_a !== undefined ? (
                            <span
                              className={`px-1.5 py-0.5 rounded font-mono text-[10px] font-semibold ${
                                r.dual_paradigm_consensus
                                  ? 'bg-emerald-100 text-emerald-800'
                                  : 'bg-amber-100 text-amber-800'
                              }`}
                            >
                              {r.dual_paradigm_consensus ? '✓ ' : ''}
                              {Number(r.cross_engine_rmsd_a).toFixed(2)}Å
                              {r.cross_engine_aligned ? ' (Cα)' : ''}
                            </span>
                          ) : (
                            '-'
                          )}
                        </td>
                        <td className="p-2 text-center">
                          {String(r.interface_hbonds ?? 0)}
                          {Number(r.metal_chelation_count || 0) > 0 && (
                            <span className="ml-1.5 px-1.5 py-0.5 rounded text-[10px] font-semibold bg-purple-100 text-purple-800">
                              M:{r.min_metal_dist_a !== null && r.min_metal_dist_a !== undefined ? `${Number(r.min_metal_dist_a).toFixed(2)}Å` : '?'}
                            </span>
                          )}
                          {Boolean(r.metal_clash_detected) && (
                            <span className="ml-1.5 px-1.5 py-0.5 rounded text-[10px] font-semibold bg-red-100 text-red-800">
                              M-CLASH
                              {Array.isArray(r.metal_clashes) && (r.metal_clashes as Array<{ distance_a?: number }>)[0]?.distance_a !== undefined
                                ? `:${Number((r.metal_clashes as Array<{ distance_a?: number }>)[0].distance_a).toFixed(2)}Å`
                                : ''}
                            </span>
                          )}
                        </td>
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

          <section className="bg-white rounded-xl border border-slate-200 p-5 shadow-xs space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="text-base font-bold text-slate-900">AssayLink Dry-Wet SAR Calibration (Read-Only Closed Loop)</h2>
                <p className="text-xs text-slate-500">
                  Import <code>assaylink.figmol_wetlab_overlay.v1</code> JSON, <code>assaylink_summary.csv</code>, or generic{' '}
                  <code>ligand_id,kd_nm</code> CSV to correlate Vina kcal/mol vs ΔG_exp (RT·ln Kd) and compute ROC-AUC &amp; EF@10%/20%.
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-2 text-xs">
                <button
                  type="button"
                  onClick={handleLoadSampleAssayLink}
                  className="px-3 py-1.5 rounded-lg border border-slate-300 hover:bg-slate-50 font-semibold text-slate-700"
                >
                  Load AssayLink Sample
                </button>
                <select
                  value={assayModality}
                  onChange={(e) => setAssayModality(e.target.value as 'auto' | 'kd' | 'xc50')}
                  className="rounded border border-slate-300 px-2 py-1.5 bg-white"
                >
                  <option value="auto">Modality: Auto</option>
                  <option value="kd">Kd (ΔG_exp)</option>
                  <option value="xc50">IC50/EC50 (ΔG_app)</option>
                </select>
                <select
                  value={sarScoreMetric}
                  onChange={(e) => setSarScoreMetric(e.target.value as 'vina_kcal_mol' | 'vinardo_kcal_mol' | 'boltz2_affinity_pred')}
                  className="rounded border border-slate-300 px-2 py-1.5 bg-white"
                >
                  <option value="vina_kcal_mol">Score: Vina</option>
                  <option value="vinardo_kcal_mol">Score: Vinardo</option>
                  <option value="boltz2_affinity_pred">Score: Boltz-2</option>
                </select>
                <label className="inline-flex items-center gap-1">
                  <span className="text-slate-600">Active ≤</span>
                  <input
                    type="number"
                    min="0.001"
                    step="any"
                    value={activeThresholdText}
                    onChange={(e) => setActiveThresholdText(e.target.value)}
                    className="w-20 rounded border border-slate-300 px-2 py-1 font-mono"
                  />
                  <span className="text-slate-600">nM</span>
                </label>
                <label className="inline-flex items-center gap-1 text-slate-600">
                  <input
                    type="checkbox"
                    checked={allowEmbeddedFallback}
                    onChange={(e) => setAllowEmbeddedFallback(e.target.checked)}
                  />
                  Allow File Fallback
                </label>
                <button
                  type="button"
                  onClick={handleCalibrateSar}
                  disabled={Boolean(busy) || !assayInputText.trim()}
                  className="px-4 py-1.5 rounded-lg bg-indigo-700 hover:bg-indigo-800 text-white font-semibold disabled:opacity-50"
                >
                  Calibrate Dry-Wet SAR
                </button>
              </div>
            </div>

            <textarea
              rows={5}
              value={assayInputText}
              onChange={(e) => setAssayInputText(e.target.value)}
              placeholder='Paste AssayLink overlay JSON (schema: "assaylink.figmol_wetlab_overlay.v1") or CSV (ligand_id,kd_nm)...'
              className="w-full rounded-lg border border-slate-300 p-3 font-mono text-xs"
            />

            {sarCalRes && (
              <div className="space-y-4">
                <div className="flex flex-wrap items-center gap-2 text-xs">
                  <span
                    className={`px-2 py-0.5 rounded-full font-semibold ${
                      sarCalRes.calibration_source === 'live_figdock_poses'
                        ? 'bg-emerald-100 text-emerald-800'
                        : 'bg-amber-100 text-amber-800'
                    }`}
                  >
                    Provenance: {String(sarCalRes.calibration_source || 'unknown')}
                  </span>
                  <span className="text-slate-500">
                    Live poses: <b>{String(sarCalRes.live_matched_count ?? 0)}</b> · File fallback:{' '}
                    <b>{String(sarCalRes.embedded_matched_count ?? 0)}</b> · Unmatched:{' '}
                    <b>{((sarCalRes.unmatched_wetlab_ids as string[]) || []).length}</b>
                  </span>
                </div>
                {Array.isArray(sarCalRes.warnings) && (sarCalRes.warnings as string[]).length > 0 && (
                  <div className="rounded-lg bg-amber-50 border border-amber-200 p-2.5 text-xs text-amber-900 space-y-1">
                    {(sarCalRes.warnings as string[]).map((w, idx) => (
                      <div key={idx}>• {w}</div>
                    ))}
                  </div>
                )}
                {(() => {
                  const st = (sarCalRes.statistics as Record<string, unknown>) || {};
                  const en = (sarCalRes.enrichment as Record<string, unknown>) || {};
                  return (
                    <div className="grid grid-cols-2 sm:grid-cols-6 gap-2.5 text-xs">
                      <div className="rounded-lg bg-slate-50 border border-slate-200 p-2.5">
                        <div className="text-slate-500">Matched</div>
                        <div className="text-base font-bold font-mono text-slate-900">{String(sarCalRes.matched_count ?? 0)}</div>
                      </div>
                      <div className="rounded-lg bg-teal-50 border border-teal-200 p-2.5">
                        <div className="text-teal-700">Spearman ρ</div>
                        <div className="text-base font-bold font-mono text-teal-900">
                          {st.spearman_rho !== null && st.spearman_rho !== undefined ? Number(st.spearman_rho).toFixed(3) : 'N/A'}
                        </div>
                      </div>
                      <div className="rounded-lg bg-indigo-50 border border-indigo-200 p-2.5">
                        <div className="text-indigo-700">Pearson r</div>
                        <div className="text-base font-bold font-mono text-indigo-900">
                          {st.pearson_r !== null && st.pearson_r !== undefined ? Number(st.pearson_r).toFixed(3) : 'N/A'}
                        </div>
                      </div>
                      <div className="rounded-lg bg-slate-50 border border-slate-200 p-2.5">
                        <div className="text-slate-500">RMSE (kcal/mol)</div>
                        <div className="text-base font-bold font-mono text-slate-900">
                          {st.rmse_kcal_mol !== null && st.rmse_kcal_mol !== undefined ? Number(st.rmse_kcal_mol).toFixed(2) : 'N/A'}
                        </div>
                      </div>
                      <div className="rounded-lg bg-emerald-50 border border-emerald-200 p-2.5">
                        <div className="text-emerald-700">ROC-AUC</div>
                        <div className="text-base font-bold font-mono text-emerald-900">
                          {en.roc_auc !== null && en.roc_auc !== undefined ? Number(en.roc_auc).toFixed(3) : 'N/A'}
                        </div>
                      </div>
                      <div className="rounded-lg bg-amber-50 border border-amber-200 p-2.5">
                        <div className="text-amber-700">QC Excluded</div>
                        <div className="text-base font-bold font-mono text-amber-900">{String(sarCalRes.excluded_count ?? 0)}</div>
                      </div>
                    </div>
                  );
                })()}
                {typeof sarCalRes.calibration_svg === 'string' && (
                  <img
                    alt="FigDock x AssayLink Dry-Wet SAR Calibration"
                    src={`data:image/svg+xml;charset=utf-8,${encodeURIComponent(sarCalRes.calibration_svg)}`}
                    className="w-full rounded-lg border border-slate-200 bg-white"
                  />
                )}
                {Array.isArray(sarCalRes.excluded_records) && (sarCalRes.excluded_records as Array<Record<string, unknown>>).length > 0 && (
                  <div className="rounded-lg bg-slate-50 border border-slate-200 p-2.5 text-[11px] text-slate-700 space-y-1">
                    <div className="font-semibold text-slate-800">QC-Excluded Records (Zero Silent Drops):</div>
                    {(sarCalRes.excluded_records as Array<Record<string, unknown>>).slice(0, 20).map((ex, idx) => (
                      <div key={idx} className="font-mono">
                        {String(ex.construct_id)}: {String(ex.reason)}
                      </div>
                    ))}
                    {(sarCalRes.excluded_records as Array<Record<string, unknown>>).length > 20 && (
                      <div className="text-slate-500 italic">
                        +{(sarCalRes.excluded_records as Array<Record<string, unknown>>).length - 20} more excluded record(s)
                      </div>
                    )}
                  </div>
                )}
              </div>
            )}
          </section>
          </div>
        )}

        {tab === 'handoff' && (
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <section className="bg-white rounded-xl border border-slate-200 p-5 shadow-xs space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h2 className="text-base font-bold text-slate-900">OpenFE (MIT) RBFE Perturbation Network</h2>
                <div className="flex items-center gap-2">
                  <label className="text-xs inline-flex items-center gap-1 text-slate-700">
                    <input
                      type="checkbox"
                      checked={partitionByCharge}
                      onChange={(e) => setPartitionByCharge(e.target.checked)}
                    />
                    Iso-Charge Split
                  </label>
                  <select
                    value={openfeTopology}
                    onChange={(e) => setOpenfeTopology(e.target.value as 'mst' | 'star' | 'mst_cycle_closure')}
                    className="rounded border border-slate-300 px-2.5 py-1 text-xs bg-white"
                  >
                    <option value="mst">MST Topology</option>
                    <option value="star">Star Topology</option>
                    <option value="mst_cycle_closure">MST + Cycle Closure</option>
                  </select>
                </div>
              </div>
              <button
                type="button"
                onClick={handleOpenFE}
                disabled={Boolean(busy)}
                className="w-full py-2.5 rounded-lg bg-indigo-700 hover:bg-indigo-800 text-white font-semibold text-sm"
              >
                Build OpenFE Network &amp; Cycle/Charge Pre-Flight
              </button>

              {openfeRes && (
                <div className="space-y-3">
                  {(() => {
                    const cca = openfeRes.cycle_closure_audit as
                      | { cycle_count?: number; redundant_edges?: number; nodes_in_cycles_ratio?: number; is_connected?: boolean }
                      | undefined;
                    const singletons = (openfeRes.isolated_singletons as Array<{ ligand_id: string; formal_charge: number }>) || [];
                    const subnets = (openfeRes.iso_charge_subnetworks as Array<{ formal_charge: number; ligand_ids: string[]; edge_count: number }>) || [];
                    if (!cca) return null;
                    return (
                      <div className="rounded-lg bg-slate-50 border border-slate-200 p-2.5 text-xs text-slate-700 space-y-1.5">
                        <div className="flex flex-wrap gap-3">
                          <span>
                            Thermodynamic cycles: <b>{String(cca.cycle_count ?? 0)}</b>
                          </span>
                          <span>
                            Redundant edges: <b>{String(cca.redundant_edges ?? 0)}</b>
                          </span>
                          <span>
                            Cycle coverage: <b>{((Number(cca.nodes_in_cycles_ratio || 0)) * 100).toFixed(0)}%</b>
                          </span>
                        </div>
                        {subnets.length > 0 && (
                          <div className="text-teal-800">
                            Iso-charge sub-networks:{' '}
                            <b>
                              {subnets
                                .map((s) => `Q=${s.formal_charge >= 0 ? '+' : ''}${s.formal_charge} (${s.ligand_ids.length} lig / ${s.edge_count} edges)`)
                                .join(' · ')}
                            </b>
                          </div>
                        )}
                        {singletons.length > 0 && (
                          <div className="text-amber-800">
                            Isolated singletons: <b>{singletons.map((s) => `${s.ligand_id}(Q=${s.formal_charge >= 0 ? '+' : ''}${s.formal_charge})`).join(', ')}</b>
                          </div>
                        )}
                      </div>
                    );
                  })()}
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
