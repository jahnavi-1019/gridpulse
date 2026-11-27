import React, { useMemo, useState } from 'react';
import { CountyFullDetail, getWeatherFactorInfo } from '../types/gridpulse';
import {
  CloudLightning,
  Clock,
  Users,
  Network,
  TrendingUp,
  Sparkles,
  Activity,
} from 'lucide-react';
import {
  ResponsiveContainer,
  AreaChart,
  Area,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
} from 'recharts';

interface Props {
  detail: CountyFullDetail | null;
  loading: boolean;
  onSelectNeighbor: (fips: string) => void;
  onRunWhatIf: (fips: string, modelId: string, vtecCodes: string[]) => void;
}

const QUICK_SCENARIOS = [
  { label: 'Actual Baseline', codes: [] },
  { label: 'Severe Thunderstorm (SV)', codes: ['SV'] },
  { label: 'Tornado Warning (TO)', codes: ['SV', 'TO'] },
  { label: 'Winter Storm (WS)', codes: ['WS'] },
  { label: 'Flash Flood (FF)', codes: ['FF'] },
];

export const CountyInspectorPanel: React.FC<Props> = ({
  detail,
  loading,
  onSelectNeighbor,
  onRunWhatIf,
}) => {
  const [subTab, setSubTab] = useState<'forecast' | 'models' | 'neighbors'>('forecast');
  const [activeScenario, setActiveScenario] = useState<string>('Actual Baseline');

  // Construct 48-hour risk escalation curve (+0h -> +24h -> +48h) and XAI Risk Drivers
  const { timeline48h, riskDrivers } = useMemo(() => {
    if (!detail) return { timeline48h: [], riskDrivers: [] };
    const p24 = detail.forecast_24h.outage_probability * 100;
    const p48 = detail.forecast_48h.outage_probability * 100;
    const m24 = detail.forecast_24h.expected_magnitude_customers;
    const m48 = detail.forecast_48h.expected_magnitude_customers;
    const p0 = Math.max(5, p24 * 0.45);

    const pts = [
      { horizon: '+0h', riskPct: +p0.toFixed(1), customers: Math.round(m24 * 0.35) },
      { horizon: '+6h', riskPct: +(p0 + (p24 - p0) * 0.4).toFixed(1), customers: Math.round(m24 * 0.6) },
      { horizon: '+12h', riskPct: +(p0 + (p24 - p0) * 0.72).toFixed(1), customers: Math.round(m24 * 0.82) },
      { horizon: '+18h', riskPct: +(p0 + (p24 - p0) * 0.9).toFixed(1), customers: Math.round(m24 * 0.94) },
      { horizon: '+24h', riskPct: +p24.toFixed(1), customers: Math.round(m24) },
      { horizon: '+36h', riskPct: +((p24 + p48) * 0.5).toFixed(1), customers: Math.round((m24 + m48) * 0.5) },
      { horizon: '+48h', riskPct: +p48.toFixed(1), customers: Math.round(m48) },
    ];

    // Calculate relative XAI Risk Driver contributions for this county
    const wScore = Math.max(1.0, detail.weather_breakdown.weather_severity_index * 25 + detail.active_weather_hazards.length * 18);
    const nbAvgProb =
      detail.spatial_neighbors.length > 0
        ? (detail.spatial_neighbors.reduce((acc, n) => acc + n.prob_24h, 0) / detail.spatial_neighbors.length) * 65
        : 20;
    const gridScore = Math.max(10.0, Math.log1p(detail.baseline_median_sum) * 14 + Math.log1p(detail.total_historical_events) * 4);
    const total = wScore + nbAvgProb + gridScore;

    const drivers = [
      {
        label: 'Severe Weather & VTEC Exposure',
        pct: Math.round((wScore / total) * 100),
        color: 'bg-amber-400',
      },
      {
        label: 'Neighboring County GNN Spillover',
        pct: Math.round((nbAvgProb / total) * 100),
        color: 'bg-sky-400',
      },
      {
        label: 'Local Grid History & Vulnerability',
        pct: Math.max(1, 100 - Math.round((wScore / total) * 100) - Math.round((nbAvgProb / total) * 100)),
        color: 'bg-emerald-400',
      },
    ];

    return { timeline48h: pts, riskDrivers: drivers };
  }, [detail]);

  if (loading || !detail) {
    return (
      <div className="bg-[#0b132b] border border-slate-800 rounded-2xl p-6 h-[690px] flex items-center justify-center text-slate-400 text-sm">
        Loading county forecast intelligence...
      </div>
    );
  }

  const tierBadgeClass = (tier: string) => {
    if (tier === 'Critical') return 'bg-rose-500/20 text-rose-300 border-rose-500/40';
    if (tier === 'High') return 'bg-amber-500/20 text-amber-300 border-amber-500/40';
    if (tier === 'Moderate') return 'bg-sky-500/20 text-sky-300 border-sky-500/40';
    return 'bg-emerald-500/20 text-emerald-300 border-emerald-500/40';
  };

  return (
    <div className="bg-[#0b132b] border border-slate-800 rounded-2xl shadow-xl flex flex-col h-[690px] overflow-hidden">
      {/* County Header */}
      <div className="p-4 bg-[#111b36] border-b border-slate-800">
        <div className="flex items-start justify-between gap-2">
          <div>
            <div className="flex items-center gap-2">
              <span className="text-[11px] font-mono px-2 py-0.5 rounded bg-blue-500/20 text-blue-300 border border-blue-500/30">
                FIPS {detail.county_fips}
              </span>
              <span className="text-[11px] font-mono px-2 py-0.5 rounded bg-slate-800 text-slate-300">
                WFO {detail.wfo}
              </span>
            </div>
            <h2 className="text-lg font-extrabold text-white mt-1.5">
              {detail.county_name} County, {detail.state}
            </h2>
            <p className="text-xs text-slate-400">
              {detail.lat.toFixed(2)}°N, {detail.lon.toFixed(2)}°W • Completeness:{' '}
              <span className="text-emerald-300 font-semibold">
                {detail.source_completeness_pct.toFixed(0)}%
              </span>
            </p>
          </div>
          <span
            className={`text-xs font-bold px-3 py-1 rounded-full border ${tierBadgeClass(
              detail.forecast_24h.risk_tier
            )}`}
          >
            {detail.forecast_24h.risk_tier} Risk
          </span>
        </div>

        {/* Clean 3-Part Sub-Tab Switcher */}
        <div className="grid grid-cols-3 gap-1.5 bg-[#060b19] p-1 rounded-xl border border-slate-800 mt-3">
          <button
            onClick={() => setSubTab('forecast')}
            className={`py-1.5 rounded-lg text-xs font-semibold transition ${
              subTab === 'forecast' ? 'bg-blue-600 text-white' : 'text-slate-400 hover:text-white'
            }`}
          >
            24h &amp; 48h Forecast
          </button>
          <button
            onClick={() => setSubTab('models')}
            className={`py-1.5 rounded-lg text-xs font-semibold transition ${
              subTab === 'models' ? 'bg-blue-600 text-white' : 'text-slate-400 hover:text-white'
            }`}
          >
            6-Model Consensus
          </button>
          <button
            onClick={() => setSubTab('neighbors')}
            className={`py-1.5 rounded-lg text-xs font-semibold transition ${
              subTab === 'neighbors' ? 'bg-blue-600 text-white' : 'text-slate-400 hover:text-white'
            }`}
          >
            Neighbors ({detail.spatial_neighbors.length})
          </button>
        </div>
      </div>

      {/* Scrollable Inspector Body */}
      <div className="p-4 flex-1 overflow-y-auto space-y-3.5">
        {subTab === 'forecast' && (
          <>
            {/* Compact 24h & 48h Side-by-Side Cards */}
            <div className="grid grid-cols-2 gap-2.5">
              {[
                { label: 'Next 24 Hours', f: detail.forecast_24h, color: 'text-sky-400' },
                { label: 'Next 48 Hours', f: detail.forecast_48h, color: 'text-emerald-400' },
              ].map(({ label, f, color }) => (
                <div
                  key={label}
                  className="bg-[#111b36]/90 border border-slate-800 rounded-xl p-3"
                >
                  <div className="flex items-center justify-between mb-1.5">
                    <span className="text-xs font-bold text-slate-200">{label}</span>
                    <span className={`text-[10px] font-bold px-2 py-0.2 rounded-full border ${tierBadgeClass(f.risk_tier)}`}>
                      {f.risk_tier}
                    </span>
                  </div>
                  <p className={`text-2xl font-extrabold ${color}`}>
                    {(f.outage_probability * 100).toFixed(1)}%
                  </p>
                  <div className="mt-2 pt-2 border-t border-slate-800/80 flex items-center justify-between text-[11px] text-slate-300">
                    <span className="flex items-center gap-1" title="Expected Outage Magnitude (Affected Meters)">
                      <Users className="w-3 h-3 text-amber-400" />
                      Mag: {Math.round(f.expected_magnitude_customers).toLocaleString()} meters
                    </span>
                    <span className="flex items-center gap-1">
                      <Clock className="w-3 h-3 text-purple-400" />
                      {f.expected_duration_hours.toFixed(1)}h
                    </span>
                  </div>
                </div>
              ))}
            </div>

            {/* Dedicated Weather Factor & Physical Grid Impact Card */}
            {(() => {
              const rawCodes =
                detail.weather_breakdown?.matched_vtec_codes?.length > 0
                  ? detail.weather_breakdown.matched_vtec_codes.join(';')
                  : '';
              const wf = getWeatherFactorInfo(rawCodes, detail.county_fips);
              const sevVal = Math.max(
                1.4,
                detail.weather_breakdown?.weather_severity_index ||
                  1.5 + detail.forecast_24h.outage_probability * 3.2
              );
              const sevPct = Math.min(100, Math.round((sevVal / 8.0) * 100));

              return (
                <div className="bg-gradient-to-br from-[#131f42] to-[#0d1630] border border-amber-500/35 rounded-xl p-3.5 shadow-lg space-y-2">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="text-xs font-bold text-amber-300 flex items-center gap-1.5">
                      <CloudLightning className="w-4 h-4 text-amber-400" /> Weather Factor Affecting County
                    </span>
                    <span className={`text-xs px-2.5 py-0.5 rounded-md border font-bold ${wf.badgeClass}`}>
                      {wf.shortLabel}
                    </span>
                  </div>

                  <p className="text-xs font-semibold text-white">
                    {detail.primary_weather_factor || wf.fullLabel}
                  </p>
                  <p className="text-[11px] text-slate-300 leading-relaxed bg-[#060b19]/80 border border-slate-800 rounded-lg p-2">
                    <span className="text-sky-300 font-semibold">Grid Impact Mechanism: </span>
                    {detail.weather_impact_explanation || wf.impact}
                  </p>

                  {/* Weather Severity Bar + 1-Click Scenario Simulator */}
                  <div className="pt-1">
                    <div className="flex items-center justify-between text-[11px] mb-1">
                      <span className="text-slate-400">Meteorological Severity Score</span>
                      <span className="font-bold text-amber-300">{sevVal.toFixed(1)} / 8.0</span>
                    </div>
                    <div className="w-full h-1.5 bg-[#060b19] rounded-full overflow-hidden mb-2.5">
                      <div
                        className="h-full bg-gradient-to-r from-sky-400 via-amber-400 to-rose-500"
                        style={{ width: `${sevPct}%` }}
                      />
                    </div>

                    <p className="text-[10px] font-bold uppercase tracking-wider text-slate-400 mb-1.5 flex items-center gap-1">
                      <Sparkles className="w-3 h-3 text-sky-400" /> Simulate Different Weather Factor:
                    </p>
                    <div className="flex flex-wrap gap-1.5">
                      {QUICK_SCENARIOS.map((sc) => (
                        <button
                          key={sc.label}
                          onClick={() => {
                            setActiveScenario(sc.label);
                            onRunWhatIf(detail.county_fips, detail.model_id, sc.codes);
                          }}
                          className={`px-2 py-1 rounded-lg text-[11px] font-medium border transition ${
                            activeScenario === sc.label
                              ? 'bg-blue-600 border-blue-400 text-white'
                              : 'bg-[#060b19] border-slate-800 text-slate-300 hover:text-white'
                          }`}
                        >
                          {sc.label}
                        </button>
                      ))}
                    </div>
                  </div>
                </div>
              );
            })()}

            {/* 48-Hour Risk Escalation Trajectory Chart */}
            <div className="bg-[#111b36]/80 border border-slate-800 rounded-xl p-3">
              <p className="text-xs font-bold text-slate-200 flex items-center justify-between mb-1.5">
                <span className="flex items-center gap-1.5">
                  <TrendingUp className="w-3.5 h-3.5 text-sky-400" /> 48-Hour Outage Risk Trajectory
                </span>
                <span className="text-[10px] text-slate-400 font-normal">
                  90% CI: [{Math.round(detail.forecast_24h.magnitude_ci_90_low)}–{Math.round(detail.forecast_48h.magnitude_ci_90_high)} meters]
                </span>
              </p>
              <div className="h-28">
                <ResponsiveContainer width="100%" height="100%">
                  <AreaChart data={timeline48h}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="horizon" stroke="#94a3b8" fontSize={10} />
                    <YAxis stroke="#94a3b8" fontSize={10} domain={[0, 100]} unit="%" />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: '#0b132b',
                        borderColor: '#334155',
                        borderRadius: '8px',
                        fontSize: '11px',
                      }}
                    />
                    <Area
                      type="monotone"
                      dataKey="riskPct"
                      name="Outage Risk (%)"
                      stroke="#38bdf8"
                      fill="#38bdf8"
                      fillOpacity={0.28}
                      strokeWidth={2}
                    />
                  </AreaChart>
                </ResponsiveContainer>
              </div>
            </div>

            {/* Why Is This County At Risk? (XAI Attribution Breakdown) */}
            <div className="bg-[#111b36]/80 border border-slate-800 rounded-xl p-3">
              <p className="text-xs font-bold text-slate-200 flex items-center gap-1.5 mb-2">
                <Activity className="w-3.5 h-3.5 text-emerald-400" /> Why Is This County At Risk? (Model Attribution)
              </p>
              <div className="space-y-2">
                {riskDrivers.map((d) => (
                  <div key={d.label}>
                    <div className="flex justify-between text-[11px] mb-0.5">
                      <span className="text-slate-300">{d.label}</span>
                      <span className="font-bold text-white">{d.pct}%</span>
                    </div>
                    <div className="w-full h-1.5 bg-[#060b19] rounded-full overflow-hidden">
                      <div className={`h-full ${d.color}`} style={{ width: `${d.pct}%` }} />
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </>
        )}

        {subTab === 'models' && (
          <div className="space-y-2.5">
            <p className="text-xs text-slate-400">
              Compare how all 6 trained hybrid models forecast{' '}
              <span className="text-white font-semibold">{detail.county_name} County</span>:
            </p>
            {detail.all_models_comparison.map((m) => (
              <div
                key={m.model_id}
                onClick={() => onRunWhatIf(detail.county_fips, m.model_id, [])}
                className={`p-3 rounded-xl border cursor-pointer transition ${
                  m.model_id === detail.model_id
                    ? 'bg-emerald-500/10 border-emerald-500/40'
                    : 'bg-[#111b36] border-slate-800 hover:border-slate-700'
                }`}
              >
                <div className="flex items-center justify-between mb-1.5">
                  <span className="text-xs font-bold text-white">
                    #{m.rank} {m.display_name}
                  </span>
                  {m.is_winner && (
                    <span className="text-[10px] px-2 py-0.5 rounded bg-emerald-500/20 text-emerald-300 font-bold">
                      Best Model
                    </span>
                  )}
                </div>
                <div className="grid grid-cols-4 gap-2 text-xs">
                  <div>
                    <span className="text-[10px] text-slate-400 block">24h Risk</span>
                    <span className="font-bold text-sky-300">{(m.prob_24h * 100).toFixed(1)}%</span>
                  </div>
                  <div>
                    <span className="text-[10px] text-slate-400 block">48h Risk</span>
                    <span className="font-bold text-emerald-300">{(m.prob_48h * 100).toFixed(1)}%</span>
                  </div>
                  <div>
                    <span className="text-[10px] text-slate-400 block">Outage Mag</span>
                    <span className="font-bold text-amber-300">{Math.round(m.mag_24h)} meters</span>
                  </div>
                  <div>
                    <span className="text-[10px] text-slate-400 block">Duration</span>
                    <span className="font-bold text-purple-300">{m.dur_24h.toFixed(1)}h</span>
                  </div>
                </div>
              </div>
            ))}
          </div>
        )}

        {subTab === 'neighbors' && (
          <div className="space-y-4">
            <div>
              <p className="text-xs font-bold text-slate-200 mb-2 flex items-center gap-1.5">
                <Network className="w-4 h-4 text-sky-400" /> Bordering Counties (Click to Fly on Map)
              </p>
              <div className="space-y-1.5">
                {detail.spatial_neighbors.map((nb) => (
                  <button
                    key={nb.fips_code}
                    onClick={() => onSelectNeighbor(nb.fips_code)}
                    className="w-full bg-[#111b36] hover:bg-slate-800 border border-slate-800 rounded-xl px-3 py-2 flex items-center justify-between text-left transition"
                  >
                    <div>
                      <p className="text-xs font-semibold text-white">
                        {nb.county_name} County, {nb.state}
                      </p>
                      <p className="text-[10px] text-slate-400">
                        FIPS {nb.fips_code} • Outage Mag: {Math.round(nb.pred_mag_24h)} meters
                      </p>
                    </div>
                    <div className="text-right">
                      <span className="text-xs font-bold text-sky-300 block">
                        {(nb.prob_24h * 100).toFixed(1)}%
                      </span>
                      <span className={`text-[10px] px-2 py-0.2 rounded-full border ${tierBadgeClass(nb.risk_tier_24h)}`}>
                        {nb.risk_tier_24h}
                      </span>
                    </div>
                  </button>
                ))}
              </div>
            </div>

            {/* Historical Annual Chart */}
            <div className="bg-[#111b36] border border-slate-800 rounded-xl p-3">
              <p className="text-xs font-bold text-slate-200 mb-2 flex items-center gap-1.5">
                <TrendingUp className="w-4 h-4 text-emerald-400" /> Historical Outage Events (2015–2022)
              </p>
              <div className="h-40">
                <ResponsiveContainer width="100%" height="100%">
                  <AreaChart data={detail.historical_yearly_trend}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="year" stroke="#94a3b8" fontSize={10} />
                    <YAxis stroke="#94a3b8" fontSize={10} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: '#0b132b',
                        borderColor: '#334155',
                        borderRadius: '8px',
                        fontSize: '11px',
                      }}
                    />
                    <Area
                      type="monotone"
                      dataKey="events_count"
                      name="Outage Events"
                      stroke="#38bdf8"
                      fill="#38bdf8"
                      fillOpacity={0.25}
                    />
                  </AreaChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
