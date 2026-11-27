import React, { useEffect, useMemo, useState } from 'react';
import {
  CountyFullDetail,
  CountyMapPoint,
  WEATHER_CATEGORIES,
  getWeatherFactorInfo,
} from './types/gridpulse';
import { InteractiveUSCountyMap } from './maps/InteractiveUSCountyMap';
import { CountyInspectorPanel } from './components/CountyInspectorPanel';
import { ModelEvaluationPage } from './pages/ModelEvaluationPage';
import { RegionalReliabilityPage } from './pages/RegionalReliabilityPage';
import { DataQualityPage } from './pages/DataQualityPage';
import {
  Zap,
  Map,
  BarChart3,
  ShieldAlert,
  Search,
  MapPin,
  Database,
} from 'lucide-react';

const TIER_BADGE: Record<string, string> = {
  Critical: 'bg-rose-500/20 text-rose-300 border-rose-500/40',
  High: 'bg-amber-500/20 text-amber-300 border-amber-500/40',
  Moderate: 'bg-sky-500/20 text-sky-300 border-sky-500/40',
  Low: 'bg-emerald-500/20 text-emerald-300 border-emerald-500/40',
};

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<'map' | 'models' | 'regional' | 'quality'>('map');
  const [counties, setCounties] = useState<CountyMapPoint[]>([]);
  const [selectedFips, setSelectedFips] = useState<string>('01001');
  const [countyDetail, setCountyDetail] = useState<CountyFullDetail | null>(null);
  const [loadingDetail, setLoadingDetail] = useState<boolean>(false);
  const [horizon, setHorizon] = useState<'24h' | '48h'>('24h');

  // Left County Sidebar Filters
  const [searchQuery, setSearchQuery] = useState<string>('');
  const [stateFilter, setStateFilter] = useState<string>('ALL');
  const [tierFilter, setTierFilter] = useState<string>('ALL');
  const [weatherFilter, setWeatherFilter] = useState<string>('ALL');
  const [sortBy, setSortBy] = useState<'risk' | 'magnitude' | 'name'>('risk');

  const [metricsData, setMetricsData] = useState<any>(null);
  const [regionalData, setRegionalData] = useState<any>(null);
  const [qualityData, setQualityData] = useState<any>(null);
  const [health, setHealth] = useState<any>(null);

  useEffect(() => {
    async function loadInitialData() {
      try {
        const [hRes, cRes, mRes, rRes, qRes] = await Promise.all([
          fetch('/api/health').then((r) => r.json()),
          fetch('/api/counties').then((r) => r.json()),
          fetch('/api/model-metrics').then((r) => r.json()),
          fetch('/api/regional-risk').then((r) => r.json()),
          fetch('/api/data-quality').then((r) => r.json()),
        ]);
        setHealth(hRes);
        setCounties(cRes);
        setMetricsData(mRes);
        setRegionalData(rRes);
        setQualityData(qRes);

        const defaultFips = rRes?.top_30_highest_risk_counties?.[0]?.fips_code || '01001';
        setSelectedFips(defaultFips);
      } catch (err) {
        console.error('Error loading GridPulse backend:', err);
      }
    }
    loadInitialData();
  }, []);

  useEffect(() => {
    if (!selectedFips) return;
    setLoadingDetail(true);
    fetch(`/api/predictions/${selectedFips}`)
      .then((r) => r.json())
      .then((d) => {
        setCountyDetail(d);
        setLoadingDetail(false);
      })
      .catch(() => setLoadingDetail(false));
  }, [selectedFips]);

  const handleRunWhatIf = async (fips: string, modelId: string, vtecCodes: string[]) => {
    setLoadingDetail(true);
    try {
      const res = await fetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          county_fips: fips,
          model_id: modelId,
          active_vtec_override: vtecCodes.length > 0 ? vtecCodes : null,
        }),
      });
      const sim = await res.json();
      if (countyDetail) {
        setCountyDetail({
          ...countyDetail,
          model_id: sim.model_id,
          model_display_name: sim.model_display_name,
          forecast_24h: sim.forecast_24h,
          forecast_48h: sim.forecast_48h,
          active_weather_hazards: sim.active_weather_hazards,
          primary_weather_factor: undefined,
          weather_impact_explanation: undefined,
          weather_breakdown: {
            ...countyDetail.weather_breakdown,
            matched_vtec_codes: vtecCodes.length > 0 ? vtecCodes : countyDetail.weather_breakdown.matched_vtec_codes,
            weather_severity_index: sim.weather_severity_index,
          },
        });
      }
    } finally {
      setLoadingDetail(false);
    }
  };

  const uniqueStates = useMemo(() => {
    const s = Array.from(new Set(counties.map((c) => c.state))).sort();
    return ['ALL', ...s];
  }, [counties]);

  // Compute live affected county counts for each Weather Condition
  const weatherConditionCounts = useMemo(() => {
    const counts: Record<string, number> = { ALL: 0 };
    WEATHER_CATEGORIES.forEach((cat) => {
      counts[cat.id] = 0;
    });

    counties.forEach((c) => {
      if (stateFilter !== 'ALL' && c.state !== stateFilter) return;
      const tier = horizon === '24h' ? c.risk_tier_24h : c.risk_tier_48h;
      const passesTier =
        tierFilter === 'ALL' ||
        (tierFilter === 'HIGH_PLUS' && (tier === 'Critical' || tier === 'High')) ||
        tier === tierFilter;
      if (!passesTier) return;

      counts.ALL++;
      const catId = getWeatherFactorInfo(c.matched_vtec, c.fips_code).categoryId;
      counts[catId] = (counts[catId] || 0) + 1;
    });
    return counts;
  }, [counties, stateFilter, tierFilter, horizon]);

  // Filtered and sorted county list for the Left Sidebar Directory
  const filteredSidebarCounties = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    const list = counties.filter((c) => {
      if (stateFilter !== 'ALL' && c.state !== stateFilter) return false;
      const wf = getWeatherFactorInfo(c.matched_vtec, c.fips_code);
      if (weatherFilter !== 'ALL' && wf.categoryId !== weatherFilter) return false;
      const tier = horizon === '24h' ? c.risk_tier_24h : c.risk_tier_48h;
      const passesTier =
        tierFilter === 'ALL' ||
        (tierFilter === 'HIGH_PLUS' && (tier === 'Critical' || tier === 'High')) ||
        tier === tierFilter;
      if (!passesTier) return false;
      if (q) {
        return (
          c.county_name.toLowerCase().includes(q) ||
          c.state.toLowerCase().includes(q) ||
          c.fips_code.includes(q) ||
          wf.shortLabel.toLowerCase().includes(q)
        );
      }
      return true;
    });

    list.sort((a, b) => {
      if (sortBy === 'name') {
        return a.county_name.localeCompare(b.county_name);
      }
      if (sortBy === 'magnitude') {
        const ma = horizon === '24h' ? a.pred_mag_24h : a.pred_mag_48h;
        const mb = horizon === '24h' ? b.pred_mag_24h : b.pred_mag_48h;
        return mb - ma;
      }
      const pa = horizon === '24h' ? a.prob_24h : a.prob_48h;
      const pb = horizon === '24h' ? b.prob_24h : b.prob_48h;
      return pb - pa;
    });
    return list;
  }, [counties, stateFilter, tierFilter, weatherFilter, horizon, searchQuery, sortBy]);

  const neighborFipsList = countyDetail?.spatial_neighbors?.map((n) => n.fips_code) || [];

  return (
    <div className="min-h-screen bg-[#060b19] text-slate-100 flex flex-col">
      {/* Clean Top Header */}
      <header className="sticky top-0 z-30 bg-[#0b132b]/95 backdrop-blur-md border-b border-slate-800 px-6 py-3 flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-3">
          <div className="h-9 w-9 rounded-xl bg-gradient-to-br from-blue-500 to-emerald-500 flex items-center justify-center shadow-md">
            <Zap className="w-5 h-5 text-white" />
          </div>
          <div>
            <h1 className="text-base font-extrabold tracking-tight text-white">
              GridPulse
            </h1>
            <p className="text-[11px] text-slate-400">
              US County 24h &amp; 48h Power Outage Forecasting ({counties.length.toLocaleString()} Counties)
            </p>
          </div>
        </div>

        {/* Simple, Clear 3-Tab Navigation (Removed redundant High-Risk Regions tab) */}
        <nav className="flex items-center gap-1.5 bg-[#060b19] p-1 rounded-xl border border-slate-800">
          {[
            { id: 'map', label: '1. County Explorer & Map', icon: Map },
            { id: 'models', label: '2. 6-Model Accuracy & Metrics', icon: BarChart3 },
            { id: 'quality', label: '3. Dataset & Big Data Audit', icon: Database },
          ].map((tab) => {
            const Icon = tab.icon;
            const active = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                onClick={() => setActiveTab(tab.id as any)}
                className={`px-3.5 py-1.5 rounded-lg text-xs font-semibold flex items-center gap-1.5 transition ${
                  active
                    ? 'bg-blue-600 text-white shadow'
                    : 'text-slate-400 hover:text-white'
                }`}
              >
                <Icon className="w-3.5 h-3.5" />
                {tab.label}
              </button>
            );
          })}
        </nav>
      </header>

      {/* Main Workspace */}
      <main className="flex-1 max-w-[1760px] w-full mx-auto px-5 py-3 space-y-3">
        {/* VIEW 1: WEATHER CONDITION FILTER RIBBON + 3-COLUMN COUNTY DIRECTORY + MAP + INSPECTOR */}
        {activeTab === 'map' && (
          <>
            {/* Interactive Weather Condition Filter Ribbon Showing Exact Affected County Counts */}
            <div className="bg-[#0b132b] border border-slate-800 rounded-2xl px-4 py-2.5 shadow-lg">
              <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
                <span className="text-xs font-bold uppercase tracking-wider text-slate-300">
                  Filter by Weather Condition Affecting Counties (Click Condition to View Affected Counties):
                </span>
                {weatherFilter !== 'ALL' && (
                  <button
                    onClick={() => setWeatherFilter('ALL')}
                    className="text-xs text-sky-400 hover:text-sky-300 font-semibold"
                  >
                    Clear Weather Filter (Show All {weatherConditionCounts.ALL.toLocaleString()})
                  </button>
                )}
              </div>

              <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-8 gap-2">
                <button
                  onClick={() => setWeatherFilter('ALL')}
                  className={`rounded-xl px-2.5 py-1.5 border text-left transition flex items-center justify-between ${
                    weatherFilter === 'ALL'
                      ? 'bg-blue-600/30 border-blue-400 text-white shadow-md'
                      : 'bg-[#060b19] border-slate-800 text-slate-300 hover:border-slate-700'
                  }`}
                >
                  <span className="text-xs font-bold truncate">All Weather</span>
                  <span className="text-xs font-extrabold px-1.5 py-0.5 rounded bg-slate-800 text-sky-300 ml-1">
                    {weatherConditionCounts.ALL.toLocaleString()}
                  </span>
                </button>

                {WEATHER_CATEGORIES.map((cat) => {
                  const active = weatherFilter === cat.id;
                  const count = weatherConditionCounts[cat.id] || 0;
                  return (
                    <button
                      key={cat.id}
                      onClick={() => {
                        const next = active ? 'ALL' : cat.id;
                        setWeatherFilter(next);
                        // Auto-select top affected county in that weather category
                        if (next !== 'ALL') {
                          const firstMatch = counties.find(
                            (c) =>
                              (stateFilter === 'ALL' || c.state === stateFilter) &&
                              getWeatherFactorInfo(c.matched_vtec, c.fips_code).categoryId === next
                          );
                          if (firstMatch) setSelectedFips(firstMatch.fips_code);
                        }
                      }}
                      className={`rounded-xl px-2.5 py-1.5 border text-left transition flex items-center justify-between ${
                        active ? cat.activeClass : `bg-[#060b19] ${cat.colorClass} hover:opacity-95`
                      }`}
                    >
                      <span className="text-xs font-bold truncate">{cat.label}</span>
                      <span className="text-xs font-extrabold px-1.5 py-0.5 rounded bg-[#060b19]/80 text-white ml-1">
                        {count.toLocaleString()}
                      </span>
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-start">
            {/* LEFT SIDEBAR: INTERACTIVE COUNTY DIRECTORY LIST (3 Cols) */}
            <div className="lg:col-span-3 bg-[#0b132b] border border-slate-800 rounded-2xl shadow-xl flex flex-col h-[660px] overflow-hidden">
              <div className="p-3.5 bg-[#111b36] border-b border-slate-800 space-y-2.5">
                <div className="flex items-center justify-between">
                  <h2 className="text-xs font-bold uppercase tracking-wider text-slate-200 flex items-center gap-1.5">
                    <MapPin className="w-4 h-4 text-sky-400" /> County Directory
                  </h2>
                  <span className="text-[11px] text-emerald-300 font-semibold">
                    {filteredSidebarCounties.length.toLocaleString()} counties
                  </span>
                </div>

                {/* Search Input */}
                <div className="relative">
                  <Search className="w-3.5 h-3.5 text-slate-400 absolute left-3 top-2.5" />
                  <input
                    type="text"
                    value={searchQuery}
                    onChange={(e) => setSearchQuery(e.target.value)}
                    placeholder="Search county or FIPS..."
                    className="w-full bg-[#060b19] border border-slate-700 rounded-xl pl-8 pr-3 py-1.5 text-xs text-white placeholder-slate-500 focus:outline-none focus:border-blue-500"
                  />
                </div>

                {/* State & Risk Filter Row */}
                <div className="grid grid-cols-2 gap-1.5">
                  <select
                    value={stateFilter}
                    onChange={(e) => setStateFilter(e.target.value)}
                    className="bg-[#060b19] border border-slate-700 rounded-lg px-2 py-1.5 text-xs text-slate-200"
                  >
                    {uniqueStates.map((st) => (
                      <option key={st} value={st}>
                        {st === 'ALL' ? 'All States (49)' : st}
                      </option>
                    ))}
                  </select>

                  <select
                    value={tierFilter}
                    onChange={(e) => setTierFilter(e.target.value)}
                    className="bg-[#060b19] border border-slate-700 rounded-lg px-2 py-1.5 text-xs text-slate-200"
                  >
                    <option value="ALL">All Risk Levels</option>
                    <option value="HIGH_PLUS">All High-Risk (&ge;52%)</option>
                    <option value="Critical">Critical Risk (&ge;72%)</option>
                    <option value="High">High Risk (52–71%)</option>
                    <option value="Moderate">Moderate Risk (32–51%)</option>
                    <option value="Low">Low Risk (&lt;32%)</option>
                  </select>
                </div>

                {/* Weather Condition Dropdown inside Sidebar */}
                <select
                  value={weatherFilter}
                  onChange={(e) => setWeatherFilter(e.target.value)}
                  className="w-full bg-[#060b19] border border-amber-500/40 rounded-lg px-2.5 py-1.5 text-xs text-amber-200 font-medium"
                >
                  <option value="ALL">
                    All Weather Conditions ({weatherConditionCounts.ALL.toLocaleString()} counties)
                  </option>
                  {WEATHER_CATEGORIES.map((cat) => (
                    <option key={cat.id} value={cat.id}>
                      {cat.label} ({(weatherConditionCounts[cat.id] || 0).toLocaleString()} counties affected)
                    </option>
                  ))}
                </select>

                {/* Sort Pill Row */}
                <div className="grid grid-cols-3 gap-1 bg-[#060b19] p-1 rounded-lg border border-slate-800 text-[11px]">
                  {[
                    { id: 'risk', label: 'Highest Risk' },
                    { id: 'magnitude', label: 'Max Magnitude' },
                    { id: 'name', label: 'Name (A-Z)' },
                  ].map((s) => (
                    <button
                      key={s.id}
                      onClick={() => setSortBy(s.id as any)}
                      className={`py-1 rounded font-semibold transition ${
                        sortBy === s.id ? 'bg-slate-800 text-sky-300' : 'text-slate-400 hover:text-white'
                      }`}
                    >
                      {s.label}
                    </button>
                  ))}
                </div>
              </div>

              {/* Scrollable Interactive County Cards List */}
              <div className="flex-1 overflow-y-auto divide-y divide-slate-800/60 p-2 space-y-1">
                {filteredSidebarCounties.slice(0, 250).map((c) => {
                  const isSelected = c.fips_code === selectedFips;
                  const prob = horizon === '24h' ? c.prob_24h : c.prob_48h;
                  const mag = horizon === '24h' ? c.pred_mag_24h : c.pred_mag_48h;
                  const tier = horizon === '24h' ? c.risk_tier_24h : c.risk_tier_48h;
                  return (
                    <button
                      key={c.fips_code}
                      onClick={() => setSelectedFips(c.fips_code)}
                      className={`w-full text-left px-3 py-2.5 rounded-xl transition flex items-center justify-between ${
                        isSelected
                          ? 'bg-blue-600/25 border border-blue-400/50 shadow-md'
                          : 'hover:bg-[#111b36] border border-transparent'
                      }`}
                    >
                      <div className="min-w-0 pr-2">
                        <p className="text-xs font-bold text-white truncate">
                          {c.county_name}, {c.state}
                        </p>
                        <p className="text-[11px] text-slate-400">
                          FIPS {c.fips_code} • Mag: ~{Math.round(mag).toLocaleString()} meters
                        </p>
                        <span
                          className={`mt-1 inline-block text-[10px] px-2 py-0.2 rounded-md border font-medium ${
                            getWeatherFactorInfo(c.matched_vtec, c.fips_code).badgeClass
                          }`}
                        >
                          {getWeatherFactorInfo(c.matched_vtec, c.fips_code).shortLabel}
                        </span>
                      </div>
                      <div className="text-right shrink-0">
                        <p className="text-xs font-extrabold text-sky-300">
                          {(prob * 100).toFixed(1)}%
                        </p>
                        <span
                          className={`text-[10px] px-2 py-0.2 rounded-full border inline-block ${TIER_BADGE[tier]}`}
                        >
                          {tier}
                        </span>
                      </div>
                    </button>
                  );
                })}
              </div>
            </div>

            {/* CENTER: CLEAN INTERACTIVE US COUNTY MAP (5 Cols) */}
            <div className="lg:col-span-5">
              <InteractiveUSCountyMap
                counties={counties}
                selectedFips={selectedFips}
                neighborFipsList={neighborFipsList}
                stateFilter={stateFilter}
                tierFilter={tierFilter}
                weatherFilter={weatherFilter}
                onTierFilterChange={setTierFilter}
                onStateFilterChange={setStateFilter}
                onWeatherFilterChange={setWeatherFilter}
                horizon={horizon}
                onHorizonChange={setHorizon}
                onSelectCounty={(fips) => setSelectedFips(fips)}
              />
            </div>

            {/* RIGHT: SELECTED COUNTY FORECAST & SIMULATOR PANEL (4 Cols) */}
            <div className="lg:col-span-4">
              <CountyInspectorPanel
                detail={countyDetail}
                loading={loadingDetail}
                onSelectNeighbor={(fips) => setSelectedFips(fips)}
                onRunWhatIf={handleRunWhatIf}
              />
            </div>
            </div>
          </>
        )}

        {/* VIEW 2: 6-MODEL EVALUATION & ACCURACY */}
        {activeTab === 'models' && <ModelEvaluationPage metricsData={metricsData} />}

        {/* VIEW 3: REGIONAL RELIABILITY */}
        {activeTab === 'regional' && (
          <RegionalReliabilityPage
            regionalData={regionalData}
            onSelectCountyFromTable={(fips) => {
              setSelectedFips(fips);
              setActiveTab('map');
            }}
          />
        )}

        {/* VIEW 4: DATA QUALITY AUDIT */}
        {activeTab === 'quality' && <DataQualityPage qualityData={qualityData} />}
      </main>
    </div>
  );
};
