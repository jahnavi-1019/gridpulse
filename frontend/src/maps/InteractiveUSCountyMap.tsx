import React, { useMemo, useState, useEffect } from 'react';
import { CountyMapPoint, getWeatherFactorInfo } from '../types/gridpulse';
import { ZoomIn, ZoomOut, RotateCcw } from 'lucide-react';
import usStatesRaw from './usStateBoundaries.json';

interface StateBoundary {
  state_fips: string;
  abbr: string;
  name: string;
  cx: number;
  cy: number;
  path: string;
}

const US_STATES: StateBoundary[] = usStatesRaw as StateBoundary[];

interface Props {
  counties: CountyMapPoint[];
  selectedFips: string;
  neighborFipsList: string[];
  stateFilter: string;
  tierFilter: string;
  weatherFilter: string;
  onTierFilterChange: (tier: string) => void;
  onStateFilterChange: (state: string) => void;
  onWeatherFilterChange: (weather: string) => void;
  horizon: '24h' | '48h';
  onHorizonChange: (h: '24h' | '48h') => void;
  onSelectCounty: (fips: string) => void;
}

const RISK_COLORS: Record<string, string> = {
  Critical: '#f43f5e',
  High: '#f59e0b',
  Moderate: '#38bdf8',
  Low: '#10b981',
};

function projectLatLon(lat: number, lon: number): { x: number; y: number } {
  const minLon = -125.5;
  const maxLon = -66.5;
  const minLat = 24.2;
  const maxLat = 49.6;

  const clampedLon = Math.max(minLon, Math.min(maxLon, lon));
  const clampedLat = Math.max(minLat, Math.min(maxLat, lat));

  const x = ((clampedLon - minLon) / (maxLon - minLon)) * 880 + 40;
  const y = (1 - (clampedLat - minLat) / (maxLat - minLat)) * 480 + 40;
  return { x, y };
}

export const InteractiveUSCountyMap: React.FC<Props> = ({
  counties,
  selectedFips,
  neighborFipsList,
  stateFilter,
  tierFilter,
  weatherFilter,
  onTierFilterChange,
  onStateFilterChange,
  onWeatherFilterChange,
  horizon,
  onHorizonChange,
  onSelectCounty,
}) => {
  const [hoveredCounty, setHoveredCounty] = useState<CountyMapPoint | null>(null);
  const [viewBox, setViewBox] = useState({ x: 0, y: 0, w: 960, h: 560 });
  const [autoFollowSelected, setAutoFollowSelected] = useState<boolean>(true);
  const [isDragging, setIsDragging] = useState(false);
  const [isInteracting, setIsInteracting] = useState(false);
  const [dragStart, setDragStart] = useState({ x: 0, y: 0 });
  const mapContainerRef = React.useRef<HTMLDivElement>(null);

  const projectedCounties = useMemo(() => {
    return counties.map((c) => {
      const { x, y } = projectLatLon(c.lat, c.lon);
      return { ...c, x, y };
    });
  }, [counties]);

  const countyByFips = useMemo(() => {
    const m = new Map<string, (typeof projectedCounties)[0]>();
    projectedCounties.forEach((c) => m.set(c.fips_code, c));
    return m;
  }, [projectedCounties]);

  const selectedPoint = countyByFips.get(selectedFips);
  const neighborSet = useMemo(() => new Set(neighborFipsList), [neighborFipsList]);

  // Separate counts of High-Risk Areas across current State view
  const mapCounts = useMemo(() => {
    let critical = 0;
    let high = 0;
    let moderate = 0;
    let low = 0;
    let shown = 0;

    projectedCounties.forEach((c) => {
      if (stateFilter !== 'ALL' && c.state !== stateFilter) return;
      if (
        weatherFilter !== 'ALL' &&
        getWeatherFactorInfo(c.matched_vtec, c.fips_code).categoryId !== weatherFilter
      ) {
        return;
      }
      const tier = horizon === '24h' ? c.risk_tier_24h : c.risk_tier_48h;
      if (tier === 'Critical') critical++;
      else if (tier === 'High') high++;
      else if (tier === 'Moderate') moderate++;
      else low++;

      const passesTier =
        tierFilter === 'ALL' ||
        (tierFilter === 'HIGH_PLUS' && (tier === 'Critical' || tier === 'High')) ||
        tier === tierFilter;
      if (passesTier) shown++;
    });

    return {
      shown,
      totalInState: critical + high + moderate + low,
      critical,
      high,
      totalHighRisk: critical + high,
      moderate,
      low,
    };
  }, [projectedCounties, stateFilter, tierFilter, weatherFilter, horizon]);

  // Cursor-centered Mouse Wheel Zoom
  useEffect(() => {
    const el = mapContainerRef.current;
    if (!el) return;

    let wheelTimer: ReturnType<typeof setTimeout>;

    const handleWheel = (e: WheelEvent) => {
      // Prevent parent webpage from scrolling up/down when mouse is over the map
      e.preventDefault();

      const rect = el.getBoundingClientRect();
      if (rect.width === 0 || rect.height === 0) return;

      setIsInteracting(true);
      clearTimeout(wheelTimer);
      wheelTimer = setTimeout(() => setIsInteracting(false), 150);

      // Relative coordinates of cursor inside container
      const mouseX = e.clientX - rect.left;
      const mouseY = e.clientY - rect.top;

      const relX = Math.max(0, Math.min(1, mouseX / rect.width));
      const relY = Math.max(0, Math.min(1, mouseY / rect.height));

      // Zoom factor: deltaY < 0 is scroll up (Zoom In), deltaY > 0 is scroll down (Zoom Out)
      const factor = e.deltaY < 0 ? 0.82 : 1.22;

      setViewBox((prev) => {
        const svgMouseX = prev.x + relX * prev.w;
        const svgMouseY = prev.y + relY * prev.h;

        const newW = Math.max(50, Math.min(960, prev.w * factor));
        const newH = (newW * 560) / 960;

        let newX = svgMouseX - relX * newW;
        let newY = svgMouseY - relY * newH;

        newX = Math.max(0, Math.min(960 - newW, newX));
        newY = Math.max(0, Math.min(560 - newH, newY));

        return { x: newX, y: newY, w: newW, h: newH };
      });
    };

    el.addEventListener('wheel', handleWheel, { passive: false });
    return () => {
      el.removeEventListener('wheel', handleWheel);
      clearTimeout(wheelTimer);
    };
  }, []);

  // Retain exact zoom size when selecting another county
  useEffect(() => {
    if (!selectedPoint || !autoFollowSelected) return;

    setViewBox((prev) => {
      // Strictly maintain the user's current zoom scale (prev.w & prev.h)
      const curW = prev.w;
      const curH = prev.h;

      // If at full map (curW >= 950), keep the full view without jumping
      if (curW >= 950) {
        return prev;
      }

      // If the selected county is already comfortably visible, keep view as is
      const marginX = curW * 0.12;
      const marginY = curH * 0.12;
      const isAlreadyVisible =
        selectedPoint.x >= prev.x + marginX &&
        selectedPoint.x <= prev.x + curW - marginX &&
        selectedPoint.y >= prev.y + marginY &&
        selectedPoint.y <= prev.y + curH - marginY;

      if (isAlreadyVisible) {
        return prev;
      }

      // If outside current view, pan to center on the selected county while staying at EXACT same zoom size
      return {
        x: Math.max(0, Math.min(960 - curW, selectedPoint.x - curW / 2)),
        y: Math.max(0, Math.min(560 - curH, selectedPoint.y - curH / 2)),
        w: curW,
        h: curH,
      };
    });
  }, [selectedFips, selectedPoint, autoFollowSelected]);

  // Auto-Zoom to State when stateFilter changes
  useEffect(() => {
    if (stateFilter === 'ALL') {
      setViewBox({ x: 0, y: 0, w: 960, h: 560 });
      return;
    }
    const statePts = projectedCounties.filter((c) => c.state === stateFilter);
    if (statePts.length === 0) return;
    const xs = statePts.map((p) => p.x);
    const ys = statePts.map((p) => p.y);
    const minX = Math.min(...xs);
    const maxX = Math.max(...xs);
    const minY = Math.min(...ys);
    const maxY = Math.max(...ys);
    const cx = (minX + maxX) / 2;
    const cy = (minY + maxY) / 2;
    const spanW = Math.max(180, (maxX - minX) * 1.65);
    const spanH = (spanW * 560) / 960;
    setViewBox({
      x: Math.max(0, Math.min(960 - spanW, cx - spanW / 2)),
      y: Math.max(0, Math.min(560 - spanH, cy - spanH / 2)),
      w: spanW,
      h: spanH,
    });
  }, [stateFilter, projectedCounties]);

  const handleZoom = (factor: number) => {
    setViewBox((prev) => {
      const newW = Math.max(50, Math.min(960, prev.w * factor));
      const newH = (newW * 560) / 960;
      const cx = prev.x + prev.w / 2;
      const cy = prev.y + prev.h / 2;
      return {
        x: Math.max(0, Math.min(960 - newW, cx - newW / 2)),
        y: Math.max(0, Math.min(560 - newH, cy - newH / 2)),
        w: newW,
        h: newH,
      };
    });
  };

  const zoomRatio = 960 / viewBox.w;

  const orderedPoints = useMemo(() => {
    return [...projectedCounties].sort((a, b) => {
      if (a.fips_code === selectedFips) return 1;
      if (b.fips_code === selectedFips) return -1;
      const pa = horizon === '24h' ? a.prob_24h : a.prob_48h;
      const pb = horizon === '24h' ? b.prob_24h : b.prob_48h;
      return pa - pb;
    });
  }, [projectedCounties, selectedFips, horizon]);

  return (
    <div className="bg-[#0b132b] border border-slate-800 rounded-2xl overflow-hidden shadow-xl flex flex-col h-[690px]">
      {/* Top Map Toolbar */}
      <div className="px-4 py-3 bg-[#111b36] border-b border-slate-800 flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <div className="inline-flex rounded-xl bg-[#060b19] p-1 border border-slate-800">
            <button
              onClick={() => onHorizonChange('24h')}
              className={`px-3 py-1 rounded-lg text-xs font-bold transition ${
                horizon === '24h' ? 'bg-blue-600 text-white' : 'text-slate-400 hover:text-white'
              }`}
            >
              24-Hour Risk
            </button>
            <button
              onClick={() => onHorizonChange('48h')}
              className={`px-3 py-1 rounded-lg text-xs font-bold transition ${
                horizon === '48h' ? 'bg-emerald-600 text-white' : 'text-slate-400 hover:text-white'
              }`}
            >
              48-Hour Risk
            </button>
          </div>
        </div>

        {/* Zoom & Full US View Controls */}
        <div className="flex items-center gap-1.5">
          <button
            onClick={() => setAutoFollowSelected((v) => !v)}
            className={`px-2.5 py-1.5 rounded-lg border text-xs font-medium transition ${
              autoFollowSelected
                ? 'bg-sky-500/20 border-sky-500/40 text-sky-300'
                : 'bg-[#060b19] border-slate-700 text-slate-400'
            }`}
            title="Auto-Focus: Centers map on selected county while retaining your exact zoom level"
          >
            Auto-Center: {autoFollowSelected ? 'ON' : 'OFF'}
          </button>
          <span
            className="text-[11px] font-mono px-2 py-1 rounded bg-[#060b19] border border-slate-800 text-sky-400 font-semibold"
            title="Current View Zoom Scale (Preserved across county selections)"
          >
            {Math.round((960 / viewBox.w) * 100)}%
          </span>
          <button
            onClick={() => handleZoom(0.7)}
            className="p-1.5 rounded-lg bg-[#060b19] border border-slate-700 text-slate-300 hover:text-white hover:border-slate-500 transition"
            title="Zoom In (or scroll wheel up at cursor)"
          >
            <ZoomIn className="w-4 h-4" />
          </button>
          <button
            onClick={() => handleZoom(1.4)}
            className="p-1.5 rounded-lg bg-[#060b19] border border-slate-700 text-slate-300 hover:text-white hover:border-slate-500 transition"
            title="Zoom Out (or scroll wheel down at cursor)"
          >
            <ZoomOut className="w-4 h-4" />
          </button>
          <button
            onClick={() => {
              onStateFilterChange('ALL');
              onTierFilterChange('ALL');
              onWeatherFilterChange('ALL');
              setViewBox({ x: 0, y: 0, w: 960, h: 560 });
            }}
            className="px-2.5 py-1.5 rounded-lg bg-[#060b19] border border-slate-700 text-xs text-slate-300 hover:text-white flex items-center gap-1 font-medium hover:border-slate-500 transition"
            title="Reset to 100% full US view"
          >
            <RotateCcw className="w-3.5 h-3.5" /> Reset View
          </button>
        </div>
      </div>

      {/* Clickable 6-Card Risk Areas Filter Ribbon (Including Moderate & Low) */}
      <div className="px-3 py-2 bg-[#0d1630] border-b border-slate-800 grid grid-cols-3 sm:grid-cols-6 gap-1.5 text-center">
        <button
          onClick={() => onTierFilterChange(tierFilter === 'HIGH_PLUS' ? 'ALL' : 'HIGH_PLUS')}
          className={`rounded-xl py-1.5 px-1.5 border transition text-center ${
            tierFilter === 'HIGH_PLUS'
              ? 'bg-rose-500/25 border-rose-400 shadow-md'
              : 'bg-[#060b19]/90 border-rose-500/30 hover:border-rose-400/70'
          }`}
          title="Click to filter map & list to All High-Risk Areas (Critical + High)"
        >
          <p className="text-[9.5px] text-rose-300 uppercase font-bold tracking-wider leading-tight">
            Total High-Risk
          </p>
          <p className="text-sm font-extrabold text-rose-400 mt-0.5">
            {mapCounts.totalHighRisk.toLocaleString()}
          </p>
        </button>

        <button
          onClick={() => onTierFilterChange(tierFilter === 'Critical' ? 'ALL' : 'Critical')}
          className={`rounded-xl py-1.5 px-1.5 border transition text-center ${
            tierFilter === 'Critical'
              ? 'bg-rose-500/25 border-rose-400 shadow-md'
              : 'bg-[#060b19]/90 border-rose-500/20 hover:border-rose-400/60'
          }`}
          title="Click to filter map & list to Critical Risk Areas (>=72%)"
        >
          <p className="text-[9.5px] text-slate-300 uppercase font-semibold leading-tight">
            Critical (&ge;72%)
          </p>
          <p className="text-sm font-extrabold text-rose-300 mt-0.5">
            {mapCounts.critical.toLocaleString()}
          </p>
        </button>

        <button
          onClick={() => onTierFilterChange(tierFilter === 'High' ? 'ALL' : 'High')}
          className={`rounded-xl py-1.5 px-1.5 border transition text-center ${
            tierFilter === 'High'
              ? 'bg-amber-500/25 border-amber-400 shadow-md'
              : 'bg-[#060b19]/90 border-amber-500/20 hover:border-amber-400/60'
          }`}
          title="Click to filter map & list to High Risk Areas (52-71%)"
        >
          <p className="text-[9.5px] text-slate-300 uppercase font-semibold leading-tight">
            High (52–71%)
          </p>
          <p className="text-sm font-extrabold text-amber-300 mt-0.5">
            {mapCounts.high.toLocaleString()}
          </p>
        </button>

        <button
          onClick={() => onTierFilterChange(tierFilter === 'Moderate' ? 'ALL' : 'Moderate')}
          className={`rounded-xl py-1.5 px-1.5 border transition text-center ${
            tierFilter === 'Moderate'
              ? 'bg-sky-500/25 border-sky-400 shadow-md'
              : 'bg-[#060b19]/90 border-sky-500/20 hover:border-sky-400/60'
          }`}
          title="Click to filter map & list to Moderate Risk Areas (32-51%)"
        >
          <p className="text-[9.5px] text-slate-300 uppercase font-semibold leading-tight">
            Moderate (32–51%)
          </p>
          <p className="text-sm font-extrabold text-sky-300 mt-0.5">
            {mapCounts.moderate.toLocaleString()}
          </p>
        </button>

        <button
          onClick={() => onTierFilterChange(tierFilter === 'Low' ? 'ALL' : 'Low')}
          className={`rounded-xl py-1.5 px-1.5 border transition text-center ${
            tierFilter === 'Low'
              ? 'bg-emerald-500/25 border-emerald-400 shadow-md'
              : 'bg-[#060b19]/90 border-emerald-500/20 hover:border-emerald-400/60'
          }`}
          title="Click to filter map & list to Low Risk Areas (<32%)"
        >
          <p className="text-[9.5px] text-emerald-300 uppercase font-semibold leading-tight">
            Low (&lt;32%)
          </p>
          <p className="text-sm font-extrabold text-emerald-400 mt-0.5">
            {mapCounts.low.toLocaleString()}
          </p>
        </button>

        <button
          onClick={() => onTierFilterChange('ALL')}
          className={`rounded-xl py-1.5 px-1.5 border transition text-center ${
            tierFilter === 'ALL'
              ? 'bg-blue-500/20 border-blue-400/60'
              : 'bg-[#060b19]/90 border-slate-800 hover:border-sky-500/40'
          }`}
          title="Click to show all counties"
        >
          <p className="text-[9.5px] text-slate-300 uppercase font-semibold leading-tight">
            Counties Shown
          </p>
          <p className="text-sm font-extrabold text-white mt-0.5">
            {mapCounts.shown.toLocaleString()}
          </p>
        </button>
      </div>

      {/* Main Interactive SVG Canvas with Real US State Borders */}
      <div
        ref={mapContainerRef}
        className="relative flex-1 bg-[#060c1e] overflow-hidden select-none cursor-grab active:cursor-grabbing"
        onMouseDown={(e) => {
          if (e.button !== 0) return;
          setIsDragging(true);
          setIsInteracting(true);
          setDragStart({ x: e.clientX, y: e.clientY });
        }}
        onMouseMove={(e) => {
          if (!isDragging) return;
          const rect = mapContainerRef.current?.getBoundingClientRect();
          const width = rect?.width || 800;
          const height = rect?.height || 500;
          const dx = ((e.clientX - dragStart.x) / width) * viewBox.w;
          const dy = ((e.clientY - dragStart.y) / height) * viewBox.h;
          setDragStart({ x: e.clientX, y: e.clientY });
          setViewBox((prev) => ({
            ...prev,
            x: Math.max(0, Math.min(960 - prev.w, prev.x - dx)),
            y: Math.max(0, Math.min(560 - prev.h, prev.y - dy)),
          }));
        }}
        onMouseUp={() => {
          setIsDragging(false);
          setIsInteracting(false);
        }}
        onMouseLeave={() => {
          setIsDragging(false);
          setIsInteracting(false);
        }}
        onDoubleClick={(e) => {
          const rect = mapContainerRef.current?.getBoundingClientRect();
          if (!rect) return;
          const mouseX = e.clientX - rect.left;
          const mouseY = e.clientY - rect.top;
          const relX = Math.max(0, Math.min(1, mouseX / rect.width));
          const relY = Math.max(0, Math.min(1, mouseY / rect.height));

          setViewBox((prev) => {
            const svgMouseX = prev.x + relX * prev.w;
            const svgMouseY = prev.y + relY * prev.h;
            const newW = Math.max(50, Math.min(960, prev.w * 0.65));
            const newH = (newW * 560) / 960;
            let newX = svgMouseX - relX * newW;
            let newY = svgMouseY - relY * newH;
            return {
              x: Math.max(0, Math.min(960 - newW, newX)),
              y: Math.max(0, Math.min(560 - newH, newY)),
              w: newW,
              h: newH,
            };
          });
        }}
      >
        <svg
          viewBox={`${viewBox.x} ${viewBox.y} ${viewBox.w} ${viewBox.h}`}
          className={`w-full h-full select-none ${
            isDragging || isInteracting ? 'transition-none' : 'transition-all duration-200 ease-out'
          }`}
        >
          <defs>
            <radialGradient id="selectedCountyPulse" cx="50%" cy="50%" r="50%">
              <stop offset="0%" stopColor="#38bdf8" stopOpacity="0.95" />
              <stop offset="100%" stopColor="#38bdf8" stopOpacity="0" />
            </radialGradient>
          </defs>

          {/* 1. Real Contiguous US State Boundary Polygons & State Code Labels */}
          <g>
            {US_STATES.map((st) => {
              const isSelectedCountyState = selectedPoint?.state === st.name;
              const isFilteredState = stateFilter === st.name;
              return (
                <g key={st.state_fips}>
                  <path
                    d={st.path}
                    fill={
                      isFilteredState || isSelectedCountyState
                        ? '#102048'
                        : '#0b1530'
                    }
                    fillOpacity={
                      stateFilter !== 'ALL' && !isFilteredState ? 0.35 : 0.9
                    }
                    stroke={
                      isFilteredState || isSelectedCountyState
                        ? '#38bdf8'
                        : '#293d6e'
                    }
                    strokeWidth={
                      (isFilteredState || isSelectedCountyState ? 1.4 : 0.75) /
                      Math.pow(zoomRatio, 0.6)
                    }
                  />
                  <text
                    x={st.cx}
                    y={st.cy}
                    textAnchor="middle"
                    fill={
                      isFilteredState || isSelectedCountyState
                        ? '#7dd3fc'
                        : '#475569'
                    }
                    fillOpacity={0.75}
                    fontSize={9 / Math.pow(zoomRatio, 0.45)}
                    fontWeight="bold"
                    pointerEvents="none"
                  >
                    {st.abbr}
                  </text>
                </g>
              );
            })}
          </g>

          {/* 2. Connected Neighbor Edges for Selected County */}
          {selectedPoint &&
            neighborFipsList.map((nfips) => {
              const nb = countyByFips.get(nfips);
              if (!nb) return null;
              return (
                <line
                  key={`edge-${nfips}`}
                  x1={selectedPoint.x}
                  y1={selectedPoint.y}
                  x2={nb.x}
                  y2={nb.y}
                  stroke="#38bdf8"
                  strokeWidth={2.0 / Math.sqrt(zoomRatio)}
                  strokeOpacity={0.95}
                />
              );
            })}

          {/* 3. County Points */}
          {orderedPoints.map((c) => {
            const tier = horizon === '24h' ? c.risk_tier_24h : c.risk_tier_48h;
            const isSelected = c.fips_code === selectedFips;
            const isNeighbor = neighborSet.has(c.fips_code);

            const passesTier =
              tierFilter === 'ALL' ||
              (tierFilter === 'HIGH_PLUS' && (tier === 'Critical' || tier === 'High')) ||
              tier === tierFilter;

            const passesWeather =
              weatherFilter === 'ALL' ||
              getWeatherFactorInfo(c.matched_vtec, c.fips_code).categoryId === weatherFilter;

            if ((!passesTier || !passesWeather) && !isSelected && !isNeighbor) {
              return null;
            }

            const inSelectedState = stateFilter === 'ALL' || c.state === stateFilter;
            const color = RISK_COLORS[tier] || '#10b981';

            const baseR = isSelected
              ? 7.5
              : isNeighbor
              ? 4.8
              : tier === 'Critical'
              ? 3.0
              : tier === 'High'
              ? 2.4
              : 1.75;
            const r = baseR / Math.pow(zoomRatio, 0.55);

            return (
              <g
                key={c.fips_code}
                className="cursor-pointer"
                onClick={(e) => {
                  e.stopPropagation();
                  onSelectCounty(c.fips_code);
                }}
                onMouseEnter={() => setHoveredCounty(c)}
                onMouseLeave={() => setHoveredCounty(null)}
              >
                {isSelected && (
                  <>
                    <circle
                      cx={c.x}
                      cy={c.y}
                      r={24 / Math.pow(zoomRatio, 0.55)}
                      fill="url(#selectedCountyPulse)"
                    />
                    <circle
                      cx={c.x}
                      cy={c.y}
                      r={14 / Math.pow(zoomRatio, 0.55)}
                      fill="none"
                      stroke="#38bdf8"
                      strokeWidth={1.6 / Math.pow(zoomRatio, 0.55)}
                    >
                      <animate
                        attributeName="r"
                        from={String(7 / Math.pow(zoomRatio, 0.55))}
                        to={String(22 / Math.pow(zoomRatio, 0.55))}
                        dur="1.6s"
                        repeatCount="indefinite"
                      />
                      <animate
                        attributeName="opacity"
                        from="1"
                        to="0"
                        dur="1.6s"
                        repeatCount="indefinite"
                      />
                    </circle>
                  </>
                )}
                <circle
                  cx={c.x}
                  cy={c.y}
                  r={r}
                  fill={color}
                  fillOpacity={
                    isSelected ? 1.0 : !inSelectedState ? 0.12 : tier === 'Low' ? 0.55 : 0.92
                  }
                  stroke={isSelected ? '#ffffff' : isNeighbor ? '#38bdf8' : '#060b19'}
                  strokeWidth={(isSelected ? 1.8 : isNeighbor ? 1.2 : 0.35) / Math.pow(zoomRatio, 0.55)}
                />
              </g>
            );
          })}

          {/* 4. On-Map Pin Label for Selected County */}
          {selectedPoint && (
            <g transform={`translate(${selectedPoint.x}, ${selectedPoint.y - 12 / Math.pow(zoomRatio, 0.55)})`}>
              <rect
                x={-72 / Math.pow(zoomRatio, 0.55)}
                y={-24 / Math.pow(zoomRatio, 0.55)}
                width={144 / Math.pow(zoomRatio, 0.55)}
                height={20 / Math.pow(zoomRatio, 0.55)}
                rx={5 / Math.pow(zoomRatio, 0.55)}
                fill="#0b132b"
                stroke="#38bdf8"
                strokeWidth={1.2 / Math.pow(zoomRatio, 0.55)}
              />
              <text
                x={0}
                y={-11 / Math.pow(zoomRatio, 0.55)}
                textAnchor="middle"
                fill="#ffffff"
                fontSize={9.5 / Math.pow(zoomRatio, 0.55)}
                fontWeight="bold"
              >
                {selectedPoint.county_name} ({((horizon === '24h' ? selectedPoint.prob_24h : selectedPoint.prob_48h) * 100).toFixed(0)}%)
              </text>
            </g>
          )}
        </svg>

        {/* Live Selected County Overlay at Top-Left of Map (With Weather Factor) */}
        {selectedPoint && (
          <div className="absolute top-3 left-3 bg-[#0b132b]/95 backdrop-blur-md border border-sky-500/40 rounded-xl p-3 shadow-2xl max-w-xs pointer-events-none">
            <div className="flex items-center gap-2">
              <span className="w-2.5 h-2.5 rounded-full bg-sky-400 animate-ping" />
              <p className="text-xs font-extrabold text-white">
                {selectedPoint.county_name} County, {selectedPoint.state}
              </p>
            </div>
            <p className="text-[11px] text-slate-300 mt-1">
              24h Risk:{' '}
              <span className="font-bold text-sky-300">{(selectedPoint.prob_24h * 100).toFixed(1)}%</span> • 48h
              Risk:{' '}
              <span className="font-bold text-emerald-300">
                {(selectedPoint.prob_48h * 100).toFixed(1)}%
              </span>
            </p>
            <p className="text-[11px] text-slate-400 mt-0.5">
              Outage Mag: ~{Math.round(selectedPoint.pred_mag_24h).toLocaleString()} meters •{' '}
              {selectedPoint.pred_dur_24h.toFixed(1)}h duration
            </p>
            <div className="mt-1.5 pt-1.5 border-t border-slate-800 flex items-center justify-between gap-2">
              <span className="text-[10px] text-slate-400">Weather Factor:</span>
              <span
                className={`text-[10px] px-2 py-0.5 rounded border font-semibold ${
                  getWeatherFactorInfo(selectedPoint.matched_vtec, selectedPoint.fips_code).badgeClass
                }`}
              >
                {getWeatherFactorInfo(selectedPoint.matched_vtec, selectedPoint.fips_code).shortLabel}
              </span>
            </div>
          </div>
        )}

        {/* Hover Tooltip (With Weather Factor) */}
        {hoveredCounty && hoveredCounty.fips_code !== selectedFips && (
          <div className="absolute top-3 right-3 bg-[#0b132b]/95 border border-slate-700 rounded-xl p-2.5 shadow-2xl w-64 pointer-events-none z-20">
            <p className="text-xs font-bold text-white">
              {hoveredCounty.county_name} County, {hoveredCounty.state}
            </p>
            <p className="text-[11px] text-sky-300 font-semibold mt-0.5">
              {horizon} Risk:{' '}
              {((horizon === '24h' ? hoveredCounty.prob_24h : hoveredCounty.prob_48h) * 100).toFixed(1)}% (
              {horizon === '24h' ? hoveredCounty.risk_tier_24h : hoveredCounty.risk_tier_48h})
            </p>
            <p className="text-[10px] text-amber-300 mt-1">
              Weather: {getWeatherFactorInfo(hoveredCounty.matched_vtec, hoveredCounty.fips_code).shortLabel}
            </p>
          </div>
        )}

        {/* Legend Footer */}
        <div className="absolute bottom-3 left-3 right-3 bg-[#0b132b]/90 backdrop-blur-md border border-slate-800 rounded-xl px-3.5 py-2 flex flex-wrap items-center justify-between gap-2 text-xs">
          <div className="flex items-center gap-3">
            <span className="flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-full bg-[#f43f5e]" /> Critical (&ge;72%)
            </span>
            <span className="flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-full bg-[#f59e0b]" /> High (52–71%)
            </span>
            <span className="flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-full bg-[#38bdf8]" /> Moderate (32–51%)
            </span>
            <span className="flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-full bg-[#10b981]" /> Low (&lt;32%)
            </span>
          </div>
          <span className="text-[11px] text-sky-300 font-medium flex items-center gap-1.5">
            <span>🖱️ Scroll cursor to zoom in/out</span>
            <span className="text-slate-600">•</span>
            <span>Drag to pan</span>
            <span className="text-slate-600">•</span>
            <span className="text-emerald-400">Zoom locked on county selection</span>
          </span>
        </div>
      </div>
    </div>
  );
};
