import React from 'react'

interface RegimeGaugeProps {
  score: number
  predictedClass: string
  probabilities: Record<string, number>
  labels: [string, string, string]
  title: string
  disabled?: boolean
}

export const RegimeGauge: React.FC<RegimeGaugeProps> = ({
  score,
  predictedClass,
  probabilities,
  labels,
  title,
  disabled = false,
}) => {
  const pct = Math.max(0, Math.min(100, Number(score ?? 50)))
  const r = 46
  const cx = 62
  const cy = 58
  const angle = Math.PI - (pct / 100) * Math.PI
  const nx = cx + (r - 6) * Math.cos(angle)
  const ny = cy - (r - 6) * Math.sin(angle)
  const arcLen = Math.PI * r
  const dash = (pct / 100) * arcLen

  const strokeColor = disabled
    ? '#64748b'
    : pct >= 62
      ? '#10b981'
      : pct <= 38
        ? '#ef4444'
        : '#f59e0b'

  const probs = labels.map((k) => Number(probabilities?.[k] ?? 0))
  const barColors = ['bg-rose-500', 'bg-amber-400', 'bg-emerald-500']

  return (
    <div
      className={`rounded-xl border border-slate-800 bg-slate-900/70 p-3 flex flex-col items-center gap-1.5 ${
        disabled ? 'opacity-65' : ''
      }`}
    >
      <div className="flex items-center justify-between w-full text-xs">
        <span className="font-medium text-slate-400">{title}</span>
        {disabled ? (
          <span className="px-1.5 py-0.5 rounded bg-rose-500/15 text-rose-400 font-semibold text-[11px]">
            DISABLED
          </span>
        ) : (
          <span
            className="px-1.5 py-0.5 rounded font-semibold text-[11px]"
            style={{ backgroundColor: `${strokeColor}22`, color: strokeColor }}
          >
            {predictedClass}
          </span>
        )}
      </div>

      <svg viewBox="0 0 124 76" className="w-32 h-20">
        <path
          d={`M ${cx - r} ${cy} A ${r} ${r} 0 0 1 ${cx + r} ${cy}`}
          fill="none"
          stroke="#1e293b"
          strokeWidth="10"
          strokeLinecap="round"
        />
        <path
          d={`M ${cx - r} ${cy} A ${r} ${r} 0 0 1 ${cx + r} ${cy}`}
          fill="none"
          stroke={strokeColor}
          strokeWidth="10"
          strokeLinecap="round"
          strokeDasharray={`${dash.toFixed(1)} ${arcLen.toFixed(1)}`}
          className="transition-all duration-500"
        />
        <line
          x1={cx}
          y1={cy}
          x2={nx.toFixed(1)}
          y2={ny.toFixed(1)}
          stroke="#f8fafc"
          strokeWidth="2.2"
          strokeLinecap="round"
          className="transition-all duration-500"
        />
        <circle cx={cx} cy={cy} r="3.5" fill="#f8fafc" />
        <text
          x={cx}
          y={cy + 14}
          textAnchor="middle"
          fontSize="13"
          fontWeight="700"
          fill={strokeColor}
          fontFamily="ui-monospace, SFMono-Regular, monospace"
        >
          {disabled ? 'OFF' : pct.toFixed(1)}
        </text>
      </svg>

      <div className="w-full space-y-1">
        <div className="flex h-2 w-full rounded-full overflow-hidden bg-slate-800">
          {probs.map((p, idx) => (
            <div
              key={labels[idx]}
              className={`${barColors[idx]} transition-all duration-500`}
              style={{ width: `${(p * 100).toFixed(1)}%` }}
            />
          ))}
        </div>
        <div className="flex justify-between text-[11px] font-mono tabular-nums text-slate-400">
          {labels.map((lbl, idx) => (
            <span key={lbl}>
              {lbl.slice(0, 3)}: {(probs[idx] * 100).toFixed(0)}%
            </span>
          ))}
        </div>
      </div>
    </div>
  )
}
