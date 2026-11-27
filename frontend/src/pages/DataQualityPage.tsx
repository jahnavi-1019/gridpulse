import React from 'react';
import { Database, CheckCircle2, AlertCircle, FileSpreadsheet } from 'lucide-react';
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  LineChart,
  Line,
} from 'recharts';

interface Props {
  qualityData: any;
}

export const DataQualityPage: React.FC<Props> = ({ qualityData }) => {
  if (!qualityData || !qualityData.datasets) {
    return <div className="p-8 text-slate-400">Loading Phase 1 dataset profiling &amp; completeness audit...</div>;
  }

  const eagle = qualityData.datasets['Eagle_I_US_2024_with_VTEC_Updated.csv'];
  const avail = qualityData.datasets['EAGLEI_Source_Record_Availability.csv'];
  const sens = qualityData.datasets['Missing_Data_Sensitivity_Summary.csv'];
  const nws = qualityData.datasets['NWS_WARNINGS_COMBINED_data_Updated.csv'];

  return (
    <div className="space-y-6">
      {/* 4 Dataset Summary Cards */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
        {[eagle, avail, sens, nws].map((ds: any) => (
          <div key={ds.filename} className="bg-[#0b132b] border border-slate-800 rounded-2xl p-4 shadow-xl">
            <div className="flex items-center gap-2 text-sky-400 text-xs font-bold mb-1">
              <FileSpreadsheet className="w-4 h-4" />
              <span className="truncate">{ds.filename}</span>
            </div>
            <p className="text-2xl font-extrabold text-white">{ds.row_count.toLocaleString()} rows</p>
            <p className="text-xs text-slate-400 mt-1">
              {ds.column_count} cols • {(ds.file_size_bytes / (1024 * 1024)).toFixed(2)} MB
            </p>
            {ds.min_timestamp && (
              <p className="text-[11px] text-emerald-300 font-mono mt-2">
                {ds.min_timestamp} → {ds.max_timestamp}
              </p>
            )}
          </div>
        ))}
      </div>

      {/* Missing Data Sensitivity Tiers Table (Missing_Data_Sensitivity_Summary.csv) */}
      <div className="bg-[#0b132b] border border-slate-800 rounded-2xl p-5 shadow-xl">
        <h3 className="text-sm font-bold text-white flex items-center gap-2 mb-3">
          <CheckCircle2 className="w-4 h-4 text-emerald-400" /> Telemetry Completeness Sensitivity &amp; Loss Weighting Tiers (Missing_Data_Sensitivity_Summary.csv)
        </h3>
        <div className="overflow-x-auto">
          <table className="w-full text-xs text-left">
            <thead className="bg-[#111b36] text-slate-300 uppercase">
              <tr>
                <th className="py-2.5 px-3">Completeness Tier</th>
                <th className="py-2.5 px-3">Total County-Hour Observations</th>
                <th className="py-2.5 px-3">Median Absolute Difference</th>
                <th className="py-2.5 px-3">Median Relative Difference (%)</th>
                <th className="py-2.5 px-3">GridPulse Empirical Loss Weight w(c,t)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800">
              {sens.summary_stats.tiers.map((t: any) => (
                <tr key={t.completeness_tier}>
                  <td className="py-2.5 px-3 font-bold text-white">{t.completeness_tier}</td>
                  <td className="py-2.5 px-3 font-mono text-sky-300">
                    {t.Total_Observations.toLocaleString()}
                  </td>
                  <td className="py-2.5 px-3 text-slate-200">{t.Median_Abs_Difference}</td>
                  <td className="py-2.5 px-3 text-amber-300 font-semibold">
                    {t.Median_Relative_Difference}%
                  </td>
                  <td className="py-2.5 px-3 text-emerald-300 font-bold">
                    {(1 - t.Median_Relative_Difference / 100).toFixed(4)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Coverage Timelines */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-[#0b132b] border border-slate-800 rounded-2xl p-5 shadow-xl">
          <h3 className="text-sm font-bold text-white mb-3">
            Primary Outage Dataset Yearly Coverage (2015–2023)
          </h3>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={eagle.summary_stats.yearly_breakdown}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="year" stroke="#94a3b8" fontSize={11} />
                <YAxis stroke="#94a3b8" fontSize={11} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#0b132b',
                    borderColor: '#334155',
                    borderRadius: '10px',
                    fontSize: '12px',
                  }}
                />
                <Bar dataKey="outage_hour_rows" name="Outage-Hour Records" fill="#38bdf8" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="bg-[#0b132b] border border-slate-800 rounded-2xl p-5 shadow-xl">
          <h3 className="text-sm font-bold text-white mb-3">
            Daily Source Record Availability Mean % by Year (2015–2024)
          </h3>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={avail.summary_stats.yearly_breakdown}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="year" stroke="#94a3b8" fontSize={11} />
                <YAxis stroke="#94a3b8" fontSize={11} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#0b132b',
                    borderColor: '#334155',
                    borderRadius: '10px',
                    fontSize: '12px',
                  }}
                />
                <Line
                  type="monotone"
                  dataKey="mean_avail_pct"
                  name="Mean Daily Source Availability (%)"
                  stroke="#10b981"
                  strokeWidth={2.5}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>
    </div>
  );
};
