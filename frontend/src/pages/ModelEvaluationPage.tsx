import React, { useState } from 'react';
import {
  Award,
  Cpu,
  BarChart3,
  Image as ImageIcon,
  CheckCircle2,
  Clock,
  Zap,
} from 'lucide-react';
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  Legend,
} from 'recharts';

interface Props {
  metricsData: any;
}

const DIAGNOSTIC_PLOTS = [
  {
    id: 'roc',
    src: '/plots/roc_curves_24h_48h.png',
    label: 'ROC Curves (24h & 48h)',
    desc: 'Receiver Operating Characteristic curves comparing true positive vs. false positive rates across all 6 hybrid models.',
  },
  {
    id: 'pr',
    src: '/plots/pr_curves_24h_48h.png',
    label: 'Precision-Recall Curves',
    desc: 'Precision vs. Recall tradeoff curves on the 2022 Held-Out Test Set for 24-hour and 48-hour forecast horizons.',
  },
  {
    id: 'cm',
    src: '/plots/confusion_matrices_6_models.png',
    label: 'Confusion Matrices (All 6 Models)',
    desc: 'True Positives, True Negatives, False Positives, and False Negatives for each of the 6 hybrid architectures.',
  },
  {
    id: 'res',
    src: '/plots/actual_vs_predicted_and_residuals.png',
    label: 'Actual vs. Predicted & Residuals',
    desc: 'Log-stabilized outage magnitude scatter density and residual error distribution for the winning architecture.',
  },
  {
    id: 'hor',
    src: '/plots/horizon_comparison_24h_vs_48h.png',
    label: '24h vs. 48h Horizon Comparison',
    desc: 'Multi-horizon performance comparison showing accuracy and ROC-AUC gains from 24-hour to 48-hour windows.',
  },
  {
    id: 'imp',
    src: '/plots/feature_importance_top15.png',
    label: 'Top 15 Predictive Features',
    desc: 'Ranked importance of historical outage lags, NWS VTEC weather warnings, temporal calendar, and spatial GNN neighbor features.',
  },
  {
    id: 'scale',
    src: '/plots/data_scalability_and_partition_impact.png',
    label: 'Big Data Scalability & Partitions',
    desc: 'Empirical scaling from 10% to 100% data volume (3.57M rows), partition count speedup (P=1..128), and partition skew analysis.',
  },
];

export const ModelEvaluationPage: React.FC<Props> = ({ metricsData }) => {
  const [sectionTab, setSectionTab] = useState<'classification' | 'regression' | 'charts'>('classification');
  const [evalSplit, setEvalSplit] = useState<'test_2022' | 'validation_2021' | 'geographical_holdout_2022'>('test_2022');
  const [regTask, setRegTask] = useState<
    'regression_magnitude_24h' | 'regression_magnitude_48h' | 'regression_duration_24h' | 'regression_duration_48h'
  >('regression_magnitude_24h');
  const [clsHorizon, setClsHorizon] = useState<'classification_24h' | 'classification_48h'>('classification_24h');
  const [selectedPlotId, setSelectedPlotId] = useState<string>('roc');
  const [focusedModelId, setFocusedModelId] = useState<string>('');

  if (!metricsData || !metricsData.ranking) {
    return <div className="p-8 text-slate-400">Loading 6-model evaluation suite...</div>;
  }

  const bestId = metricsData.best_model_id;
  const activeFocusId = focusedModelId || bestId;
  const ranking = metricsData.ranking;
  const models = metricsData.models;

  const chartData = ranking.map((r: any) => {
    const m = models[r.model_id][evalSplit];
    const ovAcc =
      m?.overall_classification?.Overall_Accuracy ??
      0.5 * (m.classification_24h.Accuracy + m.classification_48h.Accuracy);
    const shortName = r.display_name.replace(/^Model \d+:\s*/, '');
    return {
      name: `#${r.rank} ${shortName.length > 22 ? shortName.slice(0, 22) + '…' : shortName}`,
      overallAcc: +(ovAcc * 100).toFixed(2),
      acc24: +(m.classification_24h.Accuracy * 100).toFixed(2),
      acc48: +(m.classification_48h.Accuracy * 100).toFixed(2),
      roc48: +(m.classification_48h.ROC_AUC * 100).toFixed(2),
    };
  });

  const activePlot = DIAGNOSTIC_PLOTS.find((p) => p.id === selectedPlotId) || DIAGNOSTIC_PLOTS[0];

  return (
    <div className="space-y-5">
      {/* Top Control Header: Split Selector + 3 Clean View Sub-Tabs */}
      <div className="bg-[#0b132b] border border-slate-800 rounded-2xl p-4 shadow-xl flex flex-wrap items-center justify-between gap-3">
        {/* Sub-Tabs so the user never has to scroll through a giant wall of tables */}
        <div className="flex flex-wrap items-center gap-1.5 bg-[#060b19] p-1.5 rounded-xl border border-slate-800">
          <button
            onClick={() => setSectionTab('classification')}
            className={`px-4 py-2 rounded-lg text-xs font-bold flex items-center gap-1.5 transition ${
              sectionTab === 'classification'
                ? 'bg-blue-600 text-white shadow'
                : 'text-slate-400 hover:text-white'
            }`}
          >
            <Cpu className="w-4 h-4" /> 1. Overall Accuracy &amp; Classification
          </button>
          <button
            onClick={() => setSectionTab('regression')}
            className={`px-4 py-2 rounded-lg text-xs font-bold flex items-center gap-1.5 transition ${
              sectionTab === 'regression'
                ? 'bg-emerald-600 text-white shadow'
                : 'text-slate-400 hover:text-white'
            }`}
          >
            <BarChart3 className="w-4 h-4" /> 2. 9 Statistical Regression Metrics
          </button>
          <button
            onClick={() => setSectionTab('charts')}
            className={`px-4 py-2 rounded-lg text-xs font-bold flex items-center gap-1.5 transition ${
              sectionTab === 'charts'
                ? 'bg-purple-600 text-white shadow'
                : 'text-slate-400 hover:text-white'
            }`}
          >
            <ImageIcon className="w-4 h-4" /> 3. Visual Plots &amp; Scalability ({DIAGNOSTIC_PLOTS.length})
          </button>
        </div>

        {/* Dataset Split Switcher */}
        <div className="flex items-center gap-1.5 bg-[#060b19] p-1 rounded-xl border border-slate-800">
          {[
            { id: 'test_2022', label: '2022 Test Set' },
            { id: 'validation_2021', label: '2021 Val Set' },
            { id: 'geographical_holdout_2022', label: '15% Geo Holdout' },
          ].map((s) => (
            <button
              key={s.id}
              onClick={() => setEvalSplit(s.id as any)}
              className={`px-3 py-1.5 rounded-lg text-xs font-semibold transition ${
                evalSplit === s.id ? 'bg-slate-800 text-sky-300 border border-sky-500/30' : 'text-slate-400 hover:text-white'
              }`}
            >
              {s.label}
            </button>
          ))}
        </div>
      </div>

      {/* Interactive 6-Model Leaderboard Cards Row (Click any card to focus that model) */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-6 gap-3">
        {ranking.map((r: any) => {
          const m = models[r.model_id];
          const sp = m[evalSplit];
          const ovAcc =
            sp?.overall_classification?.Overall_Accuracy ??
            0.5 * (sp.classification_24h.Accuracy + sp.classification_48h.Accuracy);
          const isWinner = r.model_id === bestId;
          const isFocused = r.model_id === activeFocusId;
          const shortTitle = m.display_name.replace(/^Model \d+:\s*/, '');

          return (
            <div
              key={r.model_id}
              onClick={() => setFocusedModelId(r.model_id)}
              className={`rounded-2xl p-3.5 border cursor-pointer transition flex flex-col justify-between ${
                isFocused
                  ? 'bg-gradient-to-b from-emerald-950/60 to-[#0b132b] border-emerald-400 shadow-lg shadow-emerald-500/10'
                  : 'bg-[#0b132b] border-slate-800 hover:border-slate-700'
              }`}
            >
              <div>
                <div className="flex items-center justify-between gap-1 mb-1.5">
                  <span className="text-xs font-mono font-bold text-slate-400">
                    Rank #{r.rank}
                  </span>
                  {isWinner && (
                    <span className="text-[10px] font-bold px-2 py-0.5 rounded-full bg-emerald-500/20 text-emerald-300 border border-emerald-500/40 flex items-center gap-1">
                      <Award className="w-3 h-3" /> BEST
                    </span>
                  )}
                </div>
                <h3 className="text-xs font-bold text-white leading-snug line-clamp-2">
                  {shortTitle}
                </h3>
              </div>

              <div className="mt-3 pt-2.5 border-t border-slate-800/80">
                <div className="flex items-baseline justify-between">
                  <span className="text-[10px] text-slate-400">Overall Acc</span>
                  <span className="text-base font-extrabold text-emerald-300">
                    {(ovAcc * 100).toFixed(2)}%
                  </span>
                </div>
                <div className="w-full h-1.5 bg-[#060b19] rounded-full overflow-hidden my-1.5">
                  <div
                    className="h-full bg-gradient-to-r from-sky-400 to-emerald-400"
                    style={{ width: `${Math.min(100, ovAcc * 100)}%` }}
                  />
                </div>
                <div className="flex items-center justify-between text-[10px] text-slate-400">
                  <span>24h: {(sp.classification_24h.Accuracy * 100).toFixed(1)}%</span>
                  <span>48h: {(sp.classification_48h.Accuracy * 100).toFixed(1)}%</span>
                </div>
              </div>
            </div>
          );
        })}
      </div>

      {/* SUB-TAB 1: OVERALL ACCURACY & CLASSIFICATION METRICS */}
      {sectionTab === 'classification' && (
        <div className="grid grid-cols-1 xl:grid-cols-12 gap-5 items-start">
          {/* Left: Clean Classification Comparison Table (7 Cols) */}
          <div className="xl:col-span-7 bg-[#0b132b] border border-slate-800 rounded-2xl p-5 shadow-xl">
            <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
              <div>
                <h3 className="text-sm font-bold text-white">
                  Classification Accuracy &amp; Probabilistic Calibration
                </h3>
                <p className="text-xs text-slate-400">
                  Switch between 24-Hour and 48-Hour outage forecast horizons
                </p>
              </div>
              <div className="inline-flex rounded-xl bg-[#060b19] p-1 border border-slate-800">
                <button
                  onClick={() => setClsHorizon('classification_24h')}
                  className={`px-3 py-1 rounded-lg text-xs font-bold ${
                    clsHorizon === 'classification_24h' ? 'bg-blue-600 text-white' : 'text-slate-400'
                  }`}
                >
                  24-Hour Horizon
                </button>
                <button
                  onClick={() => setClsHorizon('classification_48h')}
                  className={`px-3 py-1 rounded-lg text-xs font-bold ${
                    clsHorizon === 'classification_48h' ? 'bg-emerald-600 text-white' : 'text-slate-400'
                  }`}
                >
                  48-Hour Horizon
                </button>
              </div>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-xs text-left">
                <thead className="bg-[#111b36] text-slate-300 uppercase text-[11px]">
                  <tr>
                    <th className="py-2.5 px-3 rounded-l-lg">Model</th>
                    <th className="py-2.5 px-2 text-emerald-300">Overall Acc</th>
                    <th className="py-2.5 px-2">Horizon Acc</th>
                    <th className="py-2.5 px-2">ROC-AUC</th>
                    <th className="py-2.5 px-2">PR-AUC</th>
                    <th className="py-2.5 px-2">F1-Score</th>
                    <th className="py-2.5 px-2">Precision</th>
                    <th className="py-2.5 px-2">Recall</th>
                    <th className="py-2.5 px-2 rounded-r-lg">Brier ↓</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800">
                  {ranking.map((r: any) => {
                    const m = models[r.model_id];
                    const cm = m[evalSplit][clsHorizon];
                    const ovAcc =
                      m[evalSplit]?.overall_classification?.Overall_Accuracy ??
                      0.5 * (m[evalSplit].classification_24h.Accuracy + m[evalSplit].classification_48h.Accuracy);
                    const isFocused = r.model_id === activeFocusId;
                    return (
                      <tr
                        key={r.model_id}
                        onClick={() => setFocusedModelId(r.model_id)}
                        className={`cursor-pointer transition ${
                          isFocused ? 'bg-emerald-500/15' : 'hover:bg-slate-800/40'
                        }`}
                      >
                        <td className="py-2.5 px-3 font-semibold text-white">
                          <span className="text-slate-400 font-mono mr-1">#{r.rank}</span>
                          {m.display_name.replace(/^Model \d+:\s*/, '')}
                        </td>
                        <td className="py-2.5 px-2 font-extrabold text-emerald-300">
                          {(ovAcc * 100).toFixed(2)}%
                        </td>
                        <td className="py-2.5 px-2 font-bold text-white">
                          {(cm.Accuracy * 100).toFixed(2)}%
                        </td>
                        <td className="py-2.5 px-2 font-bold text-sky-300">{cm.ROC_AUC.toFixed(4)}</td>
                        <td className="py-2.5 px-2 text-emerald-300 font-semibold">{cm.PR_AUC.toFixed(4)}</td>
                        <td className="py-2.5 px-2 text-amber-300 font-semibold">{cm.F1.toFixed(4)}</td>
                        <td className="py-2.5 px-2 text-slate-300">{cm.Precision.toFixed(4)}</td>
                        <td className="py-2.5 px-2 text-slate-300">{cm.Recall.toFixed(4)}</td>
                        <td className="py-2.5 px-2 text-purple-300">{cm.Brier_Score.toFixed(4)}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>

          {/* Right: Visual Accuracy Bar Chart & Computational Speed (5 Cols) */}
          <div className="xl:col-span-5 bg-[#0b132b] border border-slate-800 rounded-2xl p-5 shadow-xl space-y-4">
            <h3 className="text-sm font-bold text-white">
              Visual Accuracy &amp; ROC-AUC Benchmark (%)
            </h3>
            <div className="h-60">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="name" stroke="#94a3b8" fontSize={10} angle={-15} textAnchor="end" height={50} />
                  <YAxis stroke="#94a3b8" fontSize={11} domain={[68, 94]} unit="%" />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#0b132b',
                      borderColor: '#334155',
                      borderRadius: '10px',
                      fontSize: '12px',
                    }}
                  />
                  <Legend wrapperStyle={{ fontSize: '11px' }} />
                  <Bar dataKey="overallAcc" name="Overall Acc (%)" fill="#10b981" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="acc48" name="48h Acc (%)" fill="#38bdf8" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="roc48" name="48h ROC-AUC (%)" fill="#a78bfa" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>

            {/* Focused Model Speed & Footprint Summary */}
            <div className="bg-[#111b36] border border-slate-800 rounded-xl p-3.5 grid grid-cols-3 gap-2 text-center">
              <div>
                <p className="text-[10px] text-slate-400">Training Time</p>
                <p className="text-sm font-bold text-white">
                  {models[activeFocusId]?.train_time_sec}s
                </p>
              </div>
              <div>
                <p className="text-[10px] text-slate-400">Inference (1k rows)</p>
                <p className="text-sm font-bold text-sky-300">
                  {models[activeFocusId]?.inference_ms_per_1k} ms
                </p>
              </div>
              <div>
                <p className="text-[10px] text-slate-400">Checkpoint Size</p>
                <p className="text-sm font-bold text-emerald-300">
                  {models[activeFocusId]?.memory_mb} MB
                </p>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* SUB-TAB 2: ALL 9 STATISTICAL REGRESSION METRICS */}
      {sectionTab === 'regression' && (
        <div className="bg-[#0b132b] border border-slate-800 rounded-2xl p-5 shadow-xl space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h3 className="text-base font-bold text-white">
                All 9 Required Statistical Regression Metrics (Outage Magnitude &amp; Duration)
              </h3>
              <p className="text-xs text-slate-400">
                Evaluated on log1p-stabilized outage severity across all 6 hybrid models. Note: Nash-Sutcliffe Efficiency (NSE) is algebraically identical to R².
              </p>
            </div>

            <div className="flex flex-wrap gap-1.5 bg-[#060b19] p-1 rounded-xl border border-slate-800">
              {[
                { id: 'regression_magnitude_24h', label: '24h Magnitude' },
                { id: 'regression_magnitude_48h', label: '48h Magnitude' },
                { id: 'regression_duration_24h', label: '24h Duration' },
                { id: 'regression_duration_48h', label: '48h Duration' },
              ].map((t) => (
                <button
                  key={t.id}
                  onClick={() => setRegTask(t.id as any)}
                  className={`px-3 py-1.5 rounded-lg text-xs font-bold transition ${
                    regTask === t.id ? 'bg-emerald-600 text-white' : 'text-slate-400 hover:text-white'
                  }`}
                >
                  {t.label}
                </button>
              ))}
            </div>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-xs text-left">
              <thead className="bg-[#111b36] text-slate-300 uppercase text-[11px]">
                <tr>
                  <th className="py-2.5 px-3 rounded-l-lg">Hybrid Architecture</th>
                  <th className="py-2.5 px-2">1. MAE ↓</th>
                  <th className="py-2.5 px-2">2. MSE ↓</th>
                  <th className="py-2.5 px-2">3. RMSE ↓</th>
                  <th className="py-2.5 px-2">4. MAPE (%) ↓</th>
                  <th className="py-2.5 px-2">5. R² ↑</th>
                  <th className="py-2.5 px-2">6. Adj R² ↑</th>
                  <th className="py-2.5 px-2">7. Corr (r) ↑</th>
                  <th className="py-2.5 px-2">8. Theil&apos;s U ↓</th>
                  <th className="py-2.5 px-2 rounded-r-lg">9. NSE ↑</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800">
                {ranking.map((r: any) => {
                  const m = models[r.model_id];
                  const rm = m[evalSplit][regTask];
                  const isFocused = r.model_id === activeFocusId;
                  return (
                    <tr
                      key={r.model_id}
                      onClick={() => setFocusedModelId(r.model_id)}
                      className={`cursor-pointer transition ${
                        isFocused ? 'bg-emerald-500/15' : 'hover:bg-slate-800/40'
                      }`}
                    >
                      <td className="py-3 px-3 font-semibold text-white">
                        <span className="text-slate-400 font-mono mr-1.5">#{r.rank}</span>
                        {m.display_name}
                      </td>
                      <td className="py-3 px-2 text-sky-300 font-semibold">{rm.MAE.toFixed(4)}</td>
                      <td className="py-3 px-2 text-slate-300">{rm.MSE.toFixed(4)}</td>
                      <td className="py-3 px-2 text-amber-300 font-semibold">{rm.RMSE.toFixed(4)}</td>
                      <td className="py-3 px-2 text-slate-200">{rm.MAPE.toFixed(2)}%</td>
                      <td className="py-3 px-2 text-emerald-300 font-bold">{rm.R2.toFixed(4)}</td>
                      <td className="py-3 px-2 text-emerald-400">{rm.Adjusted_R2.toFixed(4)}</td>
                      <td className="py-3 px-2 text-purple-300 font-bold">{rm.Corr.toFixed(4)}</td>
                      <td className="py-3 px-2 text-rose-300 font-semibold">{rm.Theils_U.toFixed(4)}</td>
                      <td className="py-3 px-2 text-emerald-300 font-bold">{rm.NSE.toFixed(4)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* SUB-TAB 3: VISUAL DIAGNOSTIC CHARTS & SCALABILITY GALLERY */}
      {sectionTab === 'charts' && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
          {/* Left Chart Selector List (4 Cols) */}
          <div className="lg:col-span-4 bg-[#0b132b] border border-slate-800 rounded-2xl p-4 shadow-xl space-y-2">
            <h3 className="text-xs font-bold uppercase tracking-wider text-slate-300 mb-2">
              Select Diagnostic Visualization
            </h3>
            {DIAGNOSTIC_PLOTS.map((p) => {
              const active = selectedPlotId === p.id;
              return (
                <button
                  key={p.id}
                  onClick={() => setSelectedPlotId(p.id)}
                  className={`w-full text-left p-3 rounded-xl border transition ${
                    active
                      ? 'bg-blue-600/20 border-blue-400 text-white shadow-md'
                      : 'bg-[#111b36] border-slate-800 text-slate-300 hover:border-slate-700'
                  }`}
                >
                  <p className="text-xs font-bold">{p.label}</p>
                  <p className="text-[11px] text-slate-400 mt-0.5 line-clamp-2">{p.desc}</p>
                </button>
              );
            })}
          </div>

          {/* Right High-Resolution Chart Canvas (8 Cols) */}
          <div className="lg:col-span-8 bg-[#0b132b] border border-slate-800 rounded-2xl p-5 shadow-xl">
            <div className="mb-3">
              <h3 className="text-base font-bold text-white">{activePlot.label}</h3>
              <p className="text-xs text-slate-400">{activePlot.desc}</p>
            </div>
            <img
              src={activePlot.src}
              alt={activePlot.label}
              className="w-full rounded-xl border border-slate-800 shadow-2xl"
            />
          </div>
        </div>
      )}
    </div>
  );
};
