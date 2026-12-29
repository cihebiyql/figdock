import React, { useEffect, useRef, useState } from 'react';

export interface PreviewData {
  has_receptor: boolean;
  pdb_name?: string;
  ca_trace?: number[][];
  cofactors_metals?: { el: string; res: string; xyz: number[] }[];
  top_pose_atoms?: { el: string; xyz: number[] }[];
  pocket_box?: { center: number[]; size: number[] } | null;
}

interface Props {
  data: PreviewData | null;
  boxCenter: [number, number, number];
  boxSize: [number, number, number];
}

const MAX_CA_POINTS = 2000;
const MAX_HET_POINTS = 800;
const MAX_POSE_POINTS = 400;

export const PocketCanvas3D: React.FC<Props> = ({ data, boxCenter, boxSize }) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [rot, setRot] = useState({ rx: 0.35, ry: 0.55 });
  const dragRef = useRef<{ active: boolean; x: number; y: number }>({ active: false, x: 0, y: 0 });

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = '#0F172A';
    ctx.fillRect(0, 0, w, h);

    if (!data?.has_receptor || !data.ca_trace || data.ca_trace.length === 0) {
      ctx.fillStyle = '#94A3B8';
      ctx.font = '13px Inter, system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('Prepare a receptor to preview 3D CA backbone, protected metals & docking box', w / 2, h / 2);
      return;
    }

    // Stride-sample giant multimers so canvas stays 60fps on any complex
    const rawPts = data.ca_trace;
    const stride = Math.max(1, Math.ceil(rawPts.length / MAX_CA_POINTS));
    const pts = stride === 1 ? rawPts : rawPts.filter((_, i) => i % stride === 0);

    let cx = 0;
    let cy = 0;
    let cz = 0;
    for (const p of pts) {
      cx += p[0];
      cy += p[1];
      cz += p[2];
    }
    cx /= pts.length;
    cy /= pts.length;
    cz /= pts.length;

    let maxR = 12;
    for (const p of pts) {
      const r = Math.hypot(p[0] - cx, p[1] - cy, p[2] - cz);
      if (r > maxR) maxR = r;
    }
    const scale = (Math.min(w, h) * 0.41) / maxR;
    const cosY = Math.cos(rot.ry);
    const sinY = Math.sin(rot.ry);
    const cosX = Math.cos(rot.rx);
    const sinX = Math.sin(rot.rx);

    const project = (p: number[]): [number, number, number] => {
      const dx = p[0] - cx;
      const dy = p[1] - cy;
      const dz = p[2] - cz;
      const x1 = dx * cosY - dz * sinY;
      const z1 = dx * sinY + dz * cosY;
      const y2 = dy * cosX - z1 * sinX;
      const z2 = dy * sinX + z1 * cosX;
      return [w / 2 + x1 * scale, h / 2 - y2 * scale, z2];
    };

    // 1. CA trace polyline
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.58)';
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    pts.forEach((p, idx) => {
      const [sx, sy] = project(p);
      if (idx === 0) ctx.moveTo(sx, sy);
      else ctx.lineTo(sx, sy);
    });
    ctx.stroke();

    // 2. Protected metals & cofactors (amber/violet spheres)
    const hets = (data.cofactors_metals || []).slice(0, MAX_HET_POINTS);
    for (const het of hets) {
      const [sx, sy] = project(het.xyz);
      ctx.fillStyle = ['FE', 'ZN', 'CA', 'MG', 'MN', 'CU', 'NI', 'CO'].includes(het.el.toUpperCase()) ? '#F59E0B' : '#A855F7';
      ctx.beginPath();
      ctx.arc(sx, sy, 5.0, 0, Math.PI * 2);
      ctx.fill();
    }

    // 3. Top docked pose atoms (bright emerald)
    const poseAtoms = (data.top_pose_atoms || []).slice(0, MAX_POSE_POINTS);
    for (const atom of poseAtoms) {
      const [sx, sy] = project(atom.xyz);
      ctx.fillStyle = atom.el === 'O' ? '#F87171' : atom.el === 'N' ? '#60A5FA' : '#10B981';
      ctx.beginPath();
      ctx.arc(sx, sy, 3.6, 0, Math.PI * 2);
      ctx.fill();
    }

    // 4. Interactive docking box wireframe (cyan)
    const [bx, by, bz] = boxCenter;
    const [hx, hy, hz] = [boxSize[0] / 2, boxSize[1] / 2, boxSize[2] / 2];
    const corners = [
      [bx - hx, by - hy, bz - hz],
      [bx + hx, by - hy, bz - hz],
      [bx + hx, by + hy, bz - hz],
      [bx - hx, by + hy, bz - hz],
      [bx - hx, by - hy, bz + hz],
      [bx + hx, by - hy, bz + hz],
      [bx + hx, by + hy, bz + hz],
      [bx - hx, by + hy, bz + hz],
    ].map(project);

    const edges: [number, number][] = [
      [0, 1], [1, 2], [2, 3], [3, 0],
      [4, 5], [5, 6], [6, 7], [7, 4],
      [0, 4], [1, 5], [2, 6], [3, 7],
    ];
    ctx.strokeStyle = '#2DD4BF';
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (const [a, b] of edges) {
      ctx.moveTo(corners[a][0], corners[a][1]);
      ctx.lineTo(corners[b][0], corners[b][1]);
    }
    ctx.stroke();

    // Legend & coordinate HUD
    ctx.fillStyle = 'rgba(15, 23, 42, 0.78)';
    ctx.fillRect(8, h - 28, w - 16, 22);
    ctx.fillStyle = '#E2E8F0';
    ctx.font = '11px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.textAlign = 'left';
    ctx.fillText(
      `${data.pdb_name || 'Receptor'} | Box (${boxCenter.map((v) => v.toFixed(1)).join(', ')}) ${boxSize.map((v) => v.toFixed(0)).join('x')} A | Drag / Arrows`,
      14,
      h - 13
    );
  }, [data, boxCenter, boxSize, rot]);

  return (
    <canvas
      ref={canvasRef}
      width={640}
      height={340}
      tabIndex={0}
      role="img"
      aria-label={`Interactive 3D docking box preview for ${data?.pdb_name || 'receptor'}. Drag or press arrow keys to rotate.`}
      className="w-full rounded-xl border border-slate-800 cursor-grab active:cursor-grabbing focus:outline-none focus:ring-2 focus:ring-teal-500 touch-none"
      onMouseDown={(e) => {
        dragRef.current = { active: true, x: e.clientX, y: e.clientY };
      }}
      onMouseUp={() => {
        dragRef.current.active = false;
      }}
      onMouseLeave={() => {
        dragRef.current.active = false;
      }}
      onMouseMove={(e) => {
        if (!dragRef.current.active) return;
        const dx = e.clientX - dragRef.current.x;
        const dy = e.clientY - dragRef.current.y;
        dragRef.current = { active: true, x: e.clientX, y: e.clientY };
        setRot((prev) => ({ rx: prev.rx + dy * 0.01, ry: prev.ry + dx * 0.01 }));
      }}
      onTouchStart={(e) => {
        const t = e.touches[0];
        if (t) dragRef.current = { active: true, x: t.clientX, y: t.clientY };
      }}
      onTouchEnd={() => {
        dragRef.current.active = false;
      }}
      onTouchMove={(e) => {
        const t = e.touches[0];
        if (!dragRef.current.active || !t) return;
        const dx = t.clientX - dragRef.current.x;
        const dy = t.clientY - dragRef.current.y;
        dragRef.current = { active: true, x: t.clientX, y: t.clientY };
        setRot((prev) => ({ rx: prev.rx + dy * 0.01, ry: prev.ry + dx * 0.01 }));
      }}
      onKeyDown={(e) => {
        if (e.key === 'ArrowLeft') {
          e.preventDefault();
          setRot((prev) => ({ ...prev, ry: prev.ry - 0.15 }));
        } else if (e.key === 'ArrowRight') {
          e.preventDefault();
          setRot((prev) => ({ ...prev, ry: prev.ry + 0.15 }));
        } else if (e.key === 'ArrowUp') {
          e.preventDefault();
          setRot((prev) => ({ ...prev, rx: prev.rx - 0.15 }));
        } else if (e.key === 'ArrowDown') {
          e.preventDefault();
          setRot((prev) => ({ ...prev, rx: prev.rx + 0.15 }));
        }
      }}
    />
  );
};
