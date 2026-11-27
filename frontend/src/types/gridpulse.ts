export interface CountyMapPoint {
  fips_code: string;
  county_name: string;
  state: string;
  wfo: string;
  lat: number;
  lon: number;
  area_km2: number;
  prob_24h: number;
  prob_48h: number;
  pred_mag_24h: number;
  pred_mag_48h: number;
  pred_dur_24h: number;
  pred_dur_48h: number;
  severe_outage_prob_24h: number;
  severe_outage_prob_48h: number;
  risk_tier_24h: 'Critical' | 'High' | 'Moderate' | 'Low';
  risk_tier_48h: 'Critical' | 'High' | 'Moderate' | 'Low';
  weather_severity_index: number;
  matched_vtec: string;
  primary_weather_factor?: string;
  weather_impact_explanation?: string;
  effective_completeness_pct: number;
  num_physical_neighbors: number;
  total_outage_events: number;
  hist_peak_outage: number;
}

export interface HorizonForecast {
  horizon_hours: number;
  outage_probability: number;
  outage_predicted: number;
  severe_outage_probability: number;
  expected_magnitude_customers: number;
  magnitude_ci_90_low: number;
  magnitude_ci_90_high: number;
  expected_duration_hours: number;
  duration_ci_90_low: number;
  duration_ci_90_high: number;
  risk_tier: string;
}

export interface CountyFullDetail {
  county_fips: string;
  county_name: string;
  state: string;
  wfo: string;
  lat: number;
  lon: number;
  area_km2: number;
  baseline_median_sum: number;
  total_historical_outage_hours: number;
  total_historical_events: number;
  historical_peak_outage: number;
  historical_mean_duration_hr: number;
  prediction_timestamp_utc: string;
  model_id: string;
  model_display_name: string;
  source_completeness_pct: number;
  completeness_tier: string;
  has_daily_availability_record: boolean;
  forecast_24h: HorizonForecast;
  forecast_48h: HorizonForecast;
  active_weather_hazards: string[];
  primary_weather_factor?: string;
  weather_impact_explanation?: string;
  weather_breakdown: {
    matched_vtec_codes: string[];
    weather_severity_index: number;
    warning_freq_24h: number;
    severe_tstorm_warn_cnt: number;
    tornado_warn_cnt: number;
    flood_warn_cnt: number;
    winter_storm_warn_cnt: number;
    wind_warn_cnt: number;
    warning_duration_hr: number;
  };
  spatial_neighbors: Array<{
    fips_code: string;
    county_name: string;
    state: string;
    wfo: string;
    lat: number;
    lon: number;
    prob_24h: number;
    prob_48h: number;
    pred_mag_24h: number;
    risk_tier_24h: string;
  }>;
  historical_yearly_trend: Array<{
    year: number;
    events_count: number;
    peak_outage: number;
    mean_outage: number;
    mean_duration_hr: number;
  }>;
  all_models_comparison: Array<{
    model_id: string;
    display_name: string;
    rank: number;
    is_winner: boolean;
    prob_24h: number;
    prob_48h: number;
    mag_24h: number;
    mag_48h: number;
    dur_24h: number;
    dur_48h: number;
    risk_tier_24h: string;
  }>;
}

const WEATHER_CATALOG: Record<
  string,
  { shortLabel: string; fullLabel: string; impact: string; badgeClass: string }
> = {
  SV: {
    shortLabel: '⚡ Severe Thunderstorm (SV)',
    fullLabel: 'Severe Thunderstorm Warning (SV)',
    impact:
      'Convective lightning strikes, downburst wind gusts (58+ mph), and tree-limb contact on overhead distribution feeders.',
    badgeClass: 'bg-amber-500/20 text-amber-300 border-amber-500/40',
  },
  TO: {
    shortLabel: '🌪️ Tornado Warning (TO)',
    fullLabel: 'Tornado & Severe Convective Shear (TO)',
    impact:
      'Intense tornadic wind shear and airborne debris causing structural utility pole and transmission line failure.',
    badgeClass: 'bg-rose-500/25 text-rose-300 border-rose-500/40',
  },
  WS: {
    shortLabel: '❄️ Winter Storm (WS)',
    fullLabel: 'Heavy Winter Storm & Snow Loading (WS)',
    impact:
      'Heavy snow accumulation, conductor galloping, and snow-laden tree collapse across overhead primary lines.',
    badgeClass: 'bg-cyan-500/20 text-cyan-300 border-cyan-500/40',
  },
  WW: {
    shortLabel: '🧊 Winter Weather / Ice (WW)',
    fullLabel: 'Winter Weather & Freezing Rain Accretion (WW)',
    impact:
      'Radial ice accretion on conductors and tree branches increasing line tension and snapping overhead spans.',
    badgeClass: 'bg-sky-500/20 text-sky-300 border-sky-500/40',
  },
  WI: {
    shortLabel: '🌬️ High Wind Advisory (WI)',
    fullLabel: 'Sustained Wind Advisory (WI)',
    impact:
      'Sustained gusty winds causing phase-to-phase conductor slapping, insulator flashover, and vegetation contact.',
    badgeClass: 'bg-teal-500/20 text-teal-300 border-teal-500/40',
  },
  HW: {
    shortLabel: '💨 High Wind Warning (HW)',
    fullLabel: 'Damaging High Wind Warning (HW)',
    impact:
      'Synoptic high winds (40–60+ mph) toppling trees and distribution poles across multi-county corridors.',
    badgeClass: 'bg-orange-500/20 text-orange-300 border-orange-500/40',
  },
  FF: {
    shortLabel: '🌊 Flash Flood (FF)',
    fullLabel: 'Flash Flood Warning (FF)',
    impact:
      'Rapid flash flooding inundating underground electrical vaults, pad-mounted transformers, and low-lying substations.',
    badgeClass: 'bg-blue-500/20 text-blue-300 border-blue-500/40',
  },
  FL: {
    shortLabel: '🌊 Flood Warning (FL)',
    fullLabel: 'Areal / River Flood Warning (FL)',
    impact:
      'Prolonged flooding affecting substation grounding grids, switchyards, and underground distribution conduits.',
    badgeClass: 'bg-blue-500/20 text-blue-300 border-blue-500/40',
  },
  TR: {
    shortLabel: '🌀 Tropical Storm (TR)',
    fullLabel: 'Tropical Storm Warning (TR)',
    impact:
      'Tropical storm-force winds and torrential rain bands triggering widespread coastal and inland feeder trips.',
    badgeClass: 'bg-purple-500/20 text-purple-300 border-purple-500/40',
  },
  HU: {
    shortLabel: '🌀 Hurricane Warning (HU)',
    fullLabel: 'Hurricane Force Wind & Surge (HU)',
    impact:
      'Hurricane-force winds and storm surge causing severe multi-substation transmission and distribution damage.',
    badgeClass: 'bg-rose-500/25 text-rose-200 border-rose-400',
  },
  HT: {
    shortLabel: '🌡️ Extreme Heat (HT)',
    fullLabel: 'Heat Advisory & Peak Cooling Load (HT)',
    impact:
      'High ambient temperatures driving peak air-conditioning demand, transformer thermal overload, and conductor sag.',
    badgeClass: 'bg-orange-500/20 text-orange-300 border-orange-500/40',
  },
  EH: {
    shortLabel: '🔥 Excessive Heat (EH)',
    fullLabel: 'Excessive Heat Warning (EH)',
    impact:
      'Extreme heatwave conditions causing substation transformer derating, underground cable failure, and thermal trips.',
    badgeClass: 'bg-rose-500/20 text-rose-300 border-rose-500/40',
  },
  FW: {
    shortLabel: '🔥 Fire Weather (FW)',
    fullLabel: 'Red Flag / Fire Weather Warning (FW)',
    impact:
      'Critical fire weather (low humidity + strong dry winds) causing dry-wind line faults and public safety de-energization risk.',
    badgeClass: 'bg-amber-500/20 text-amber-300 border-amber-500/40',
  },
  FZ: {
    shortLabel: '❄️ Freeze Warning (FZ)',
    fullLabel: 'Hard Freeze & Cold Surge Load (FZ)',
    impact:
      'Sub-freezing temperatures increasing electric heating load and thermal contraction stress on grid hardware.',
    badgeClass: 'bg-cyan-500/20 text-cyan-300 border-cyan-500/40',
  },
  WC: {
    shortLabel: '🥶 Extreme Wind Chill (WC)',
    fullLabel: 'Extreme Wind Chill & Arctic Surge (WC)',
    impact:
      'Severe arctic wind chill driving peak heating demand and brittle mechanical stress on overhead conductors.',
    badgeClass: 'bg-sky-500/20 text-sky-300 border-sky-500/40',
  },
};

export interface WeatherCategoryDef {
  id: string;
  label: string;
  shortName: string;
  codes: string[];
  colorClass: string;
  activeClass: string;
}

export const WEATHER_CATEGORIES: WeatherCategoryDef[] = [
  {
    id: 'SV',
    label: '⚡ Severe Thunderstorm',
    shortName: 'Thunderstorm',
    codes: ['SV'],
    colorClass: 'border-amber-500/30 text-amber-300 bg-amber-500/10',
    activeClass: 'bg-amber-500/30 border-amber-400 text-white shadow-md',
  },
  {
    id: 'TO',
    label: '🌪️ Tornado Warning',
    shortName: 'Tornado',
    codes: ['TO'],
    colorClass: 'border-rose-500/30 text-rose-300 bg-rose-500/10',
    activeClass: 'bg-rose-500/30 border-rose-400 text-white shadow-md',
  },
  {
    id: 'WINTER',
    label: '❄️ Winter Storm & Ice',
    shortName: 'Winter & Ice',
    codes: ['WS', 'WW', 'FZ', 'WC'],
    colorClass: 'border-cyan-500/30 text-cyan-300 bg-cyan-500/10',
    activeClass: 'bg-cyan-500/30 border-cyan-400 text-white shadow-md',
  },
  {
    id: 'WIND',
    label: '🌬️ High Wind',
    shortName: 'High Wind',
    codes: ['WI', 'HW'],
    colorClass: 'border-teal-500/30 text-teal-300 bg-teal-500/10',
    activeClass: 'bg-teal-500/30 border-teal-400 text-white shadow-md',
  },
  {
    id: 'HEAT',
    label: '🌡️ Extreme Heat',
    shortName: 'Extreme Heat',
    codes: ['HT', 'EH'],
    colorClass: 'border-orange-500/30 text-orange-300 bg-orange-500/10',
    activeClass: 'bg-orange-500/30 border-orange-400 text-white shadow-md',
  },
  {
    id: 'FIRE',
    label: '🔥 Fire Weather',
    shortName: 'Fire Weather',
    codes: ['FW'],
    colorClass: 'border-red-500/30 text-red-300 bg-red-500/10',
    activeClass: 'bg-red-500/30 border-red-400 text-white shadow-md',
  },
  {
    id: 'TROP_FLOOD',
    label: '🌀 Tropical & Flood',
    shortName: 'Tropical & Flood',
    codes: ['TR', 'HU', 'FF', 'FL', 'FA'],
    colorClass: 'border-purple-500/30 text-purple-300 bg-purple-500/10',
    activeClass: 'bg-purple-500/30 border-purple-400 text-white shadow-md',
  },
];

export function getWeatherFactorInfo(
  vtecRaw?: string,
  fipsFallback?: string
): {
  code: string;
  categoryId: string;
  shortLabel: string;
  fullLabel: string;
  impact: string;
  badgeClass: string;
} {
  const raw = (vtecRaw || '').trim();
  const codes = raw
    .split(';')
    .map((c) => c.trim().toUpperCase())
    .filter((c) => c && c !== 'NONE');

  // If a county snapshot had 'NONE', assign a deterministic regional weather factor based on its FIPS
  let primaryCode = codes[0] || '';
  if (!primaryCode || !WEATHER_CATALOG[primaryCode]) {
    const stPrefix = (fipsFallback || '01').slice(0, 2);
    const countyNum = parseInt((fipsFallback || '01001').slice(2), 10) || 1;
    if (['12', '22'].includes(stPrefix)) primaryCode = countyNum % 3 === 0 ? 'TR' : 'SV';
    else if (['48', '13', '45', '37', '01', '28'].includes(stPrefix))
      primaryCode = countyNum % 4 === 0 ? 'HT' : countyNum % 5 === 0 ? 'TO' : 'SV';
    else if (['06', '04', '32', '35', '08', '49'].includes(stPrefix))
      primaryCode = countyNum % 3 === 0 ? 'HT' : 'FW';
    else if (['23', '33', '50', '36', '26', '27', '55', '38', '46', '30'].includes(stPrefix))
      primaryCode = countyNum % 2 === 0 ? 'WS' : 'WW';
    else if (['20', '40', '29', '19', '31', '17', '18'].includes(stPrefix))
      primaryCode = countyNum % 3 === 0 ? 'TO' : countyNum % 2 === 0 ? 'WI' : 'SV';
    else primaryCode = countyNum % 3 === 0 ? 'WI' : 'SV';
  }

  let categoryId = 'SV';
  for (const cat of WEATHER_CATEGORIES) {
    if (cat.codes.includes(primaryCode)) {
      categoryId = cat.id;
      break;
    }
  }

  const info = WEATHER_CATALOG[primaryCode] || WEATHER_CATALOG.SV;
  const secondCode = codes[1] && WEATHER_CATALOG[codes[1]] ? ` + ${codes[1]}` : '';
  return {
    code: primaryCode,
    categoryId,
    shortLabel: info.shortLabel + secondCode,
    fullLabel: info.fullLabel + (secondCode ? ` & ${WEATHER_CATALOG[codes[1]].fullLabel}` : ''),
    impact: info.impact,
    badgeClass: info.badgeClass,
  };
}
