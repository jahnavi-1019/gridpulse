import React from 'react';
import { ShieldAlert, Globe, CloudLightning, MapPin } from 'lucide-react';
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
} from 'recharts';

interface Props {
  regionalData: any;
  onSelectCountyFromTable: (fips: string) => void;
}

export const RegionalReliabilityPage: React.FC<Props> = ({
  regionalData,
  onSelectCountyFromTable,
}) => {
  if (!regionalData) {
    return <div className="p-8 text-slate-400">Loading regional reliability analytics...</div>;
  }

  return (
    <div className="space-y-6">
      {/* Top 30 Highest-Risk US Counties Table */}
      <div className="bg-[#0b132b] border border-slate-800 rounded-2xl p-5 shadow-xl">
        <div className="flex items-center justify-between mb-4">
          <div>
            <h2 className="text-base font-bold text-white flex items-center gap-2">
              <ShieldAlert className="w-5 h-5 text-rose-400" /> Top 30 Highest-Risk US Counties (Next 24h &amp; 48h)
            </h2>
            <p className="text-xs text-slate-400">
              Click &ldquo;Show on Map&rdquo; on any row to fly directly to that county on the interactive US map and view its full forecast.
            </p>
          </div>
        </div>

        <div className="overflow-x-auto max-h-96">
          <table className="w-full text-xs text-left">
            <thead className="bg-[#111b36] text-slate-300 uppercase text-[11px] sticky top-0">
              <tr>
                <th className="py-2.5 px-3">FIPS</th>
                <th className="py-2.5 px-3">County &amp; State</th>
                <th className="py-2.5 px-2">WFO</th>
                <th className="py-2.5 px-2">24h Outage Prob</th>
                <th className="py-2.5 px-2">48h Outage Prob</th>
                <th className="py-2.5 px-2">Expected Magnitude</th>
                <th className="py-2.5 px-2">Expected Duration</th>
                <th className="py-2.5 px-2">Active VTEC</th>
                <th className="py-2.5 px-2">Locate on Map</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800">
              {regionalData.top_30_highest_risk_counties?.map((c: any) => (
                <tr
                  key={c.fips_code}
                  onClick={() => onSelectCountyFromTable(c.fips_code)}
                  className="hover:bg-slate-800/60 cursor-pointer transition"
                >
                  <td className="py-2.5 px-3 font-mono text-sky-400">{c.fips_code}</td>
                  <td className="py-2.5 px-3 font-semibold text-white">
                    {c.county_name} County, {c.state}
                  </td>
                  <td className="py-2.5 px-2 font-mono text-emerald-400">{c.wfo}</td>
                  <td className="py-2.5 px-2 font-bold text-rose-300">
                    {(c.prob_24h * 100).toFixed(1)}%
                  </td>
                  <td className="py-2.5 px-2 font-bold text-amber-300">
                    {(c.prob_48h * 100).toFixed(1)}%
                  </td>
                  <td className="py-2.5 px-2 text-slate-200">
                    {Math.round(c.pred_mag_24h).toLocaleString()} customers
                  </td>
                  <td className="py-2.5 px-2 text-slate-200">{c.pred_dur_24h.toFixed(1)} hrs</td>
                  <td className="py-2.5 px-2 text-amber-300 font-mono">{c.matched_vtec}</td>
                  <td className="py-2.5 px-2">
                    <button
                      onClick={(e) => {
                        e.stopPropagation();
                        onSelectCountyFromTable(c.fips_code);
                      }}
                      className="px-3 py-1 rounded-lg bg-blue-600/25 text-sky-300 border border-blue-500/40 hover:bg-blue-600 hover:text-white transition flex items-center gap-1.5 font-semibold"
                    >
                      <MapPin className="w-3.5 h-3.5" /> Show on Map
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* State & WFO Regional Risk Charts */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-[#0b132b] border border-slate-800 rounded-2xl p-5 shadow-xl">
          <h3 className="text-sm font-bold text-white flex items-center gap-2 mb-3">
            <Globe className="w-4 h-4 text-sky-400" /> Top 15 States by Mean 24h Outage Risk
          </h3>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={regionalData.state_reliability_ranking?.slice(0, 15)}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="state" stroke="#94a3b8" fontSize={10} angle={-25} textAnchor="end" height={60} />
                <YAxis stroke="#94a3b8" fontSize={11} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#0b132b',
                    borderColor: '#334155',
                    borderRadius: '10px',
                    fontSize: '12px',
                  }}
                />
                <Bar dataKey="mean_prob_24h" name="Mean 24h Outage Probability" fill="#38bdf8" radius={[4, 4, 0, 0]} />
                <Bar dataKey="mean_prob_48h" name="Mean 48h Outage Probability" fill="#10b981" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="bg-[#0b132b] border border-slate-800 rounded-2xl p-5 shadow-xl">
          <h3 className="text-sm font-bold text-white flex items-center gap-2 mb-3">
            <CloudLightning className="w-4 h-4 text-amber-400" /> Top 15 NWS WFO Weather Corridors by Outage Risk
          </h3>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={regionalData.wfo_regional_clusters?.slice(0, 15)}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="wfo" stroke="#94a3b8" fontSize={11} />
                <YAxis stroke="#94a3b8" fontSize={11} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#0b132b',
                    borderColor: '#334155',
                    borderRadius: '10px',
                    fontSize: '12px',
                  }}
                />
                <Bar dataKey="mean_prob_24h" name="Mean 24h Outage Prob" fill="#f59e0b" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>
    </div>
  );
};
