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
      ctx.font = '13px Inter, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('Prepare a receptor to preview 3D CA backbone, protected metals & docking box', w / 2, h / 2);
      return;
    }

    const pts = data.ca_trace;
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
    const scale = (Math.min(w, h) * 0.42) / maxR;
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
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.55)';
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    pts.forEach((p, idx) => {
      const [sx, sy] = project(p);
      if (idx === 0) ctx.moveTo(sx, sy);
      else ctx.lineTo(sx, sy);
    });
    ctx.stroke();

    // 2. Protected metals & cofactors (amber/violet spheres)
    for (const het of data.cofactors_metals || []) {
      const [sx, sy] = project(het.xyz);
      ctx.fillStyle = het.el === 'FE' || het.el === 'ZN' || het.el === 'CA' || het.el === 'MG' ? '#F59E0B' : '#A855F7';
      ctx.beginPath();
      ctx.arc(sx, sy, 4.2, 0, Math.PI * 2);
      ctx.fill();
    }

    // 3. Top docked pose atoms (bright emerald)
    for (const atom of data.top_pose_atoms || []) {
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

    ctx.fillStyle = '#CBD5E1';
    ctx.font = '11px ui-monospace, monospace';
    ctx.textAlign = 'left';
    ctx.fillText(
      `${data.pdb_name || 'Receptor'} | Box (${boxCenter.map((v) => v.toFixed(1)).join(', ')}) Size ${boxSize.map((v) => v.toFixed(1)).join('x')} A | Drag to rotate`,
      12,
      h - 12
    );
  }, [data, boxCenter, boxSize, rot]);

  return (
    <canvas
      ref={canvasRef}
      width={620}
      height={320}
      className="w-full rounded-xl border border-slate-800 cursor-grab active:cursor-grabbing"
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
    />
  );
};
