#!/usr/bin/env python3
import math
"""
Solar Panel Analyzer
Auto-loads CSV if exists, converts GRIB if needed, shows energy graphs.

Priority:
1. Use existing CSV (hourly, monthly data)
2. Find GRIB files and convert to CSV
3. Option to manually select GRIB file

Usage:
    python solar_panel_analyzer.py
"""

import sys
import os
import base64
import tempfile
import pandas as pd
import glob
import xarray as xr
from flask import Flask, render_template_string, request
from pathlib import Path


app = Flask(__name__)
current_csv = None
current_grib_path = None
current_grib_filename = None

# Everything (GRIB search, CSV files) should always happen in the same
# folder the script itself lives in — NOT whatever happens to be the
# current working directory (which depends on how the script is started:
# double-click, shortcut, terminal opened in a different folder, etc).
# That was the reason it only "worked" when the GRIB file happened to be
# in the folder the script was started from.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(SCRIPT_DIR)


def find_csv_files():
    """Find all CSV files in current directory."""
    return sorted(glob.glob('*.csv'))


def load_combined_dataframe():
    """Load and merge every available CSV (converted month) into one
    continuous hourly time series — sorted by datetime, with any duplicate
    timestamps (e.g. overlapping months) collapsed to a single row. This is
    what lets the mower simulation run cycles and debt continuously across
    month boundaries instead of resetting at each file."""
    csv_files = find_csv_files()
    if not csv_files:
        return None
    frames = []
    for f in csv_files:
        try:
            df = pd.read_csv(f)
            df['datetime'] = pd.to_datetime(df['datetime'])
            frames.append(df)
        except Exception as e:
            print(f"⚠️  Skipping {f} while combining months: {e}")
    if not frames:
        return None
    combined = pd.concat(frames, ignore_index=True)
    combined = combined.drop_duplicates(subset='datetime', keep='first')
    combined = combined.sort_values('datetime').reset_index(drop=True)
    return combined


def find_grib_files():
    """Find all GRIB files in current directory."""
    grib_extensions = ['*.grib', '*.grb', '*.grib2', '*.grb2']
    grib_files = []
    for ext in grib_extensions:
        grib_files.extend(glob.glob(ext))
    return sorted(grib_files)


# Engineering assumptions using a representative N-type TOPCon temperature coefficient.
# These are NOT confirmed Pixie panel specifications.
PV_GAMMA_PER_C = -0.0029     # -0.29%/degC, assumed N-type TOPCon reference coefficient
PV_NMOT_C = 45.0           # assumed nominal module operating temperature
PV_AMBIENT_C = 25.0        # assumed ambient temperature, constant for all hours


def pvwatts_hourly_energy(irradiance_wh_m2, rated_power_w, settings=None):
    """Hourly panel-side DC energy using a simplified NREL PVWatts model.

    Input irradiation must represent one-hour intervals (Wh/m2); its numeric
    value equals average irradiance (W/m2) for that hour. Assumes the panel
    is approximately horizontal and GRIB ssrd is suitable for its irradiance.
    Tcell is estimated from a constant ambient temperature and assumed NMOT.
    Formula reference: Dobos, NREL/TP-6A20-62641 (2014).
    """
    g = max(0.0, float(irradiance_wh_m2))
    p0 = max(0.0, float(rated_power_w))
    if not (math.isfinite(g) and math.isfinite(p0)):
        raise ValueError('Non-finite solar model input')
    t_cell = PV_AMBIENT_C + (g / 800.0) * (PV_NMOT_C - 20.0)
    correction = max(0.0, 1.0 + PV_GAMMA_PER_C * (t_cell - 25.0))
    return p0 * g / 1000.0 * correction


def convert_grib_to_csv(grib_path, csv_path=None):
    """
    Convert GRIB to CSV.

    IMPORTANT: ssrd (surface solar radiation downwards) in ERA5/ECMWF GRIB
    files is an ACCUMULATED field. For each "time" (forecast base, typically
    00 UTC each day), the value at "step" N is the TOTAL radiation accumulated
    from step 0 up to step N — not the radiation received during that single
    hour. It grows throughout the day and plateaus after sunset (nothing more
    is added), which is why raw values looked constant through the evening
    and didn't reset properly at midnight.

    To get the true hourly (instantaneous-equivalent) energy we must
    DE-ACCUMULATE: hourly_value[step] = accumulated[step] - accumulated[step-1],
    and the accumulation basis is reset to 0 at the start of every new day
    (first step of each "time" group).
    """
    if not os.path.exists(grib_path):
        return False, f"File not found: {grib_path}"
    
    if csv_path is None:
        csv_path = Path(grib_path).stem + ".csv"
    
    try:
        print(f"Converting GRIB: {grib_path}")
        
        ds = xr.open_dataset(grib_path, engine='cfgrib')
        
        if 'ssrd' not in ds:
            return False, "'ssrd' not found in GRIB"
        
        ssrd = ds['ssrd']
        irr_data = ssrd.mean(dim=['latitude', 'longitude'])
        
        # Steps must be processed in strictly ascending order for de-accumulation
        # to work — if the underlying array isn't already sorted, the "first"
        # value of a day could actually be a later (larger) accumulated step,
        # which looks like it "doesn't reset" at the start of the day.
        irr_data = irr_data.sortby('step')
        irr_data = irr_data.sortby('time')
        
        times = []
        irrs = []
        is_very_first_point = True  # the absolute first row of the whole file
        
        for t_idx in range(len(irr_data.time)):
            # Reset the accumulation basis at the start of every day (forecast base)
            prev_accumulated = 0.0
            
            for s_idx in range(len(irr_data.step)):
                try:
                    valid_time = irr_data.time.values[t_idx] + irr_data.step.values[s_idx]
                    accumulated_val = float(irr_data.isel(time=t_idx, step=s_idx).values)
                    
                    if pd.isna(accumulated_val):
                        continue
                    
                    # De-accumulate: this hour's energy = running total - previous running total
                    hourly_val = accumulated_val - prev_accumulated
                    
                    # Guard against tiny negative noise from the source data
                    if hourly_val < 0:
                        hourly_val = 0.0
                    
                    # The very first data point in the whole file has no real
                    # previous accumulated value to subtract from (prev_accumulated=0
                    # is just our assumption, not a true "day start" reading) — this
                    # shows up as a single anomalous spike, since that raw value may
                    # already reflect accumulation from before the file's data starts.
                    # Force it to 0 rather than treat it as real harvested energy.
                    if is_very_first_point:
                        print(f"  [fix] forcing first datapoint ({pd.Timestamp(valid_time)}) "
                              f"from {hourly_val/3600:.2f} Wh/m² to 0.00 Wh/m² "
                              f"(no valid reference point before it)")
                        hourly_val = 0.0
                        is_very_first_point = False
                    
                    prev_accumulated = accumulated_val
                    
                    irr_wh_m2 = hourly_val / 3600
                    times.append(pd.Timestamp(valid_time))
                    irrs.append(irr_wh_m2)
                    
                    # Debug: show de-accumulation for the very first day so it's
                    # easy to verify the first value of the file resets correctly
                    if t_idx == 0 and s_idx < 4:
                        print(f"  [debug] step {s_idx}: accumulated={accumulated_val:.1f} "
                              f"J/m² -> hourly={hourly_val:.1f} J/m² -> {irr_wh_m2:.2f} Wh/m²")
                except:
                    continue
        
        if not times:
            return False, "No valid data in GRIB"
        
        df = pd.DataFrame({
            'datetime': times,
            'irradiance_wh_m2': irrs
        })
        
        df = df.dropna()
        df.to_csv(csv_path, index=False)
        
        print(f"✓ Converted to: {csv_path} ({len(df)} records)")
        print(f"  (de-accumulated per day — values now represent true hourly radiation)")
        return True, csv_path
        
    except Exception as e:
        return False, str(e)


HTML_TEMPLATE = '''
<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Solar Panel Analyzer</title>
    <script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.js"></script>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: #f5f5f5;
            padding: 2rem;
        }
        .container { max-width: 1200px; margin: 0 auto; }
        h1 { font-size: 28px; margin-bottom: 1rem; color: #333; }
        .layout { display: grid; grid-template-columns: 300px 1fr; gap: 2rem; }
        .panel {
            background: white;
            border-radius: 8px;
            border: 1px solid #e0e0e0;
            padding: 1.5rem;
            margin-bottom: 1rem;
        }
        .param-group { margin-bottom: 1.2rem; }
        label { display: block; font-size: 12px; font-weight: 500; color: #666; margin-bottom: 0.4rem; text-transform: uppercase; }
        input { width: 100%; padding: 0.6rem; border: 1px solid #ddd; border-radius: 4px; font-size: 13px; }
        button {
            width: 100%;
            padding: 0.8rem;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            border-radius: 4px;
            font-weight: 600;
            cursor: pointer;
            font-size: 14px;
            margin-bottom: 0.5rem;
        }
        button:hover { opacity: 0.9; }
        button.secondary {
            background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        }
        .chart-container {
            background: white;
            border: 1px solid #e0e0e0;
            border-radius: 8px;
            padding: 1.5rem;
            width: 100%;
        }
        #chartScrollWrapper {
            width: 100%;
            overflow-x: auto;
            overflow-y: hidden;
        }
        #chartWrapper {
            height: 550px;
            position: relative;
        }
        #energyChart {
            display: block;
        }
        .chart-hint {
            font-size: 11px;
            color: #999;
            margin-top: 0.5rem;
        }
        .tab-bar {
            display: flex;
            gap: 0.5rem;
            margin-bottom: 1rem;
            border-bottom: 2px solid #e0e0e0;
        }
        .tab-button {
            width: auto;
            flex: 0 0 auto;
            background: none;
            border: none;
            padding: 0.6rem 1.2rem;
            font-size: 14px;
            font-weight: 600;
            color: #999;
            cursor: pointer;
            border-bottom: 3px solid transparent;
            margin-bottom: -2px;
            opacity: 1;
        }
        .tab-button:hover { opacity: 1; background: #f5f5f5; }
        .tab-button.active {
            color: #667eea;
            border-bottom: 3px solid #667eea;
        }
        .tab-panel { display: none; }
        .tab-panel.active { display: block; }
        .calendar-month {
            display: inline-block;
            vertical-align: top;
            margin: 0 1rem 1.5rem 0;
        }
        .calendar-month-title {
            font-weight: 600;
            font-size: 13px;
            margin-bottom: 0.4rem;
            text-align: center;
        }
        .calendar-grid {
            display: grid;
            grid-template-columns: repeat(7, 42px);
            gap: 3px;
        }
        .calendar-weekday {
            font-size: 9px;
            color: #999;
            text-align: center;
        }
        .calendar-day {
            width: 42px;
            height: 42px;
            border-radius: 4px;
            display: flex;
            align-items: center;
            justify-content: center;
            flex-direction: column;
            font-size: 10px;
            position: relative;
            color: white;
        }
        .calendar-day.empty { background: transparent; }
        .calendar-day.ok { background: #4caf50; }
        .calendar-day.failed { background: #ec407a; }
        .calendar-day .day-num { font-weight: 600; font-size: 11px; }
        .calendar-day .fail-badge {
            position: absolute;
            top: -5px;
            right: -5px;
            background: #b71c1c;
            color: white;
            border-radius: 7px;
            min-width: 15px;
            height: 15px;
            padding: 0 2px;
            font-size: 7px;
            display: flex;
            align-items: center;
            justify-content: center;
            border: 1px solid white;
            white-space: nowrap;
        }
        .calendar-day .debt-badge {
            position: absolute;
            bottom: -5px;
            left: -5px;
            background: #e65100;
            color: white;
            border-radius: 7px;
            min-width: 15px;
            height: 15px;
            padding: 0 2px;
            font-size: 7px;
            display: flex;
            align-items: center;
            justify-content: center;
            border: 1px solid white;
            white-space: nowrap;
        }
        .stats-box {
            background: #f9f9f9;
            border: 1px solid #ddd;
            border-radius: 4px;
            padding: 1rem;
            margin-top: 1rem;
            font-size: 12px;
            line-height: 1.6;
        }
        .stats-box > div { margin-bottom: 0.5rem; }
        .status {
            margin-top: 1rem;
            padding: 1rem;
            border-radius: 4px;
            font-size: 12px;
            display: none;
        }
        .status.show { display: block; }
        .status.success { background: #e8f5e9; color: #2e7d32; }
        .status.error { background: #ffebee; color: #c62828; }
        .status.info { background: #e3f2fd; color: #1565c0; }
        .status.warning { background: #fff3e0; color: #e65100; }
        .file-info {
            background: #e8f5e9;
            border-left: 4px solid #4caf50;
            padding: 1rem;
            border-radius: 4px;
            margin-bottom: 1rem;
            font-size: 12px;
        }
        .file-info strong { color: #2e7d32; }
        .table-container {
            margin-top: 2rem;
            background: white;
            border: 1px solid #e0e0e0;
            border-radius: 8px;
            padding: 1.5rem;
            max-height: 600px;
            overflow-y: auto;
            overflow-x: auto;
        }
        .table-title {
            font-size: 16px;
            font-weight: 600;
            margin-bottom: 1rem;
            cursor: pointer;
            user-select: none;
        }
        .table-title:hover { color: #667eea; }
        table {
            width: auto;
            border-collapse: collapse;
            font-size: 11px;
        }
        th {
            background: #f5f5f5;
            padding: 0.4rem 0.5rem;
            text-align: left;
            font-weight: 600;
            border-bottom: 2px solid #ddd;
            position: sticky;
            top: 0;
            white-space: nowrap;
        }
        td {
            padding: 0.3rem 0.5rem;
            border-bottom: 1px solid #eee;
            white-space: nowrap;
        }
        tr:hover { background: #f9f9f9; }
        td.number { text-align: right; font-family: monospace; }
    </style>
</head>
<body>

<div class="container">
    <h1>☀️ Solar Panel Analyzer</h1>
    
    <div class="layout">
        <div>
            <div class="panel" id="filePanel">
                <div style="font-weight: 600; margin-bottom: 1rem;">📁 Data File</div>
                <div id="fileInfo" class="file-info" style="display: none;"></div>
                <button onclick="document.getElementById('gribInput').click()">Select GRIB File</button>
                <input type="file" id="gribInput" accept=".grib,.grb,.grib2,.grb2" multiple style="display: none;" onchange="handleGribSelect()" />
                <div style="display: flex; gap: 0.5rem; margin-top: 0.5rem;">
                    <button class="secondary" style="margin-bottom: 0; flex: 1; min-width: 0; font-size: 12px; padding: 0.6rem 0.4rem;" onclick="saveProject()">💾 Save Project</button>
                    <button class="secondary" style="margin-bottom: 0; flex: 1; min-width: 0; font-size: 12px; padding: 0.6rem 0.4rem;" onclick="document.getElementById('projectInput').click()">📂 Open Project</button>
                </div>
                <input type="file" id="projectInput" accept=".json" style="display: none;" onchange="handleProjectFileSelect()" />
                <div id="fileStatus" class="status"></div>
            </div>

            <div class="panel">
                <div style="font-weight: 600; margin-bottom: 1rem;">⚙️ Panel Parameters</div>
                <div class="param-group">
                    <label>Panel Area (m²)</label>
                    <input type="number" id="panelArea" value="0.077" min="0.01" max="1" step="0.01" />
                </div>
                <div class="param-group">
                    <label>Rated Power (W)</label>
                    <input type="number" id="ratedPower" value="15" min="1" max="500" step="1" />
                </div>
                <div style="font-size:11px; color:#555; margin-bottom:0.7rem;">
                    PVWatts temperature correction is applied automatically.
                    Assumptions: γ = -0.29%/°C, NMOT = 45°C, ambient = 25°C (constant).
                    Tcell = Tambient + G/800 × (NMOT − 20).
                    These values are illustrative, not verified Pixie specifications.
                </div>
                <div class="param-group" style="background: #f0f0f0; padding: 0.6rem; border-radius: 4px; font-size: 11px;">
                    <strong>Calculated Efficiency:</strong>
                    <div id="calcEfficiency" style="margin-top: 0.4rem; font-size: 13px; font-weight: bold; color: #667eea;">-</div>
                </div>
                <button onclick="visualize()">▶️ Visualize</button>
            </div>

            <div class="panel">
                <div style="font-weight: 600; margin-bottom: 1rem;">🤖 Robotic Mower</div>
                <div class="param-group" style="display: flex; align-items: center; gap: 0.5rem;">
                    <input type="checkbox" id="useAllMonths" style="width: auto;" />
                    <label style="margin: 0; font-size: 12px;">Combine all available months (continuous cycles and cumulative missed area)</label>
                </div>
                <button onclick="simulateMower()" style="margin-bottom: 1rem;">▶️ Simulate Mower</button>
                <div class="param-group">
                    <label>Cutting Area (m²)</label>
                    <input type="number" id="mowArea" value="250" min="1" step="1" />
                </div>
                <div class="param-group">
                    <label>Average Speed (m/s)</label>
                    <input type="number" id="mowSpeed" value="0.22" min="0.01" step="0.01" />
                </div>
                <div class="param-group">
                    <label>Blade Disc (m)</label>
                    <input type="number" id="bladeDisc" value="0.2" min="0.01" step="0.01" onchange="updateCuttingWidth()" oninput="updateCuttingWidth()" />
                </div>
                <div class="param-group">
                    <label>Overlap (m)</label>
                    <input type="number" id="overlap" value="0.06" min="0" step="0.01" onchange="updateCuttingWidth()" oninput="updateCuttingWidth()" />
                </div>
                <div class="param-group" style="background: #f0f0f0; padding: 0.6rem; border-radius: 4px; font-size: 11px;">
                    <strong>Cutting Width (disc − overlap):</strong>
                    <div id="calcCuttingWidth" style="margin-top: 0.4rem; font-size: 13px; font-weight: bold; color: #667eea;">-</div>
                </div>
                <div class="param-group">
                    <label>Cutting Power (W)</label>
                    <input type="number" id="cuttingPower" value="42" min="0" step="0.1" />
                </div>
                <div class="param-group">
                    <label>Standby Power (W)</label>
                    <input type="number" id="standbyPower" value="0.2" min="0" step="0.01" />
                </div>
                <div class="param-group">
                    <label>Battery Capacity (Wh)</label>
                    <input type="number" id="batteryCapacity" value="45" min="1" step="1" />
                </div>
                <div class="param-group">
                    <label>SoC Max (%)</label>
                    <input type="number" id="socMax" value="80" min="1" max="100" step="1" />
                </div>
                <div class="param-group">
                    <label>SoC Min (%)</label>
                    <input type="number" id="socMin" value="40" min="0" max="99" step="1" />
                </div>
                <div class="param-group">
                    <label>Power Efficiency (%)</label>
                    <input type="number" id="powerEff" value="90" min="1" max="100" step="1" />
                </div>
                <div class="param-group">
                    <label>Shade Percentage (%)</label>
                    <input type="number" id="shadePct" value="30" min="0" max="100" step="1" />
                    <div style="font-size: 10px; color: #888; margin-top: 0.25rem;">% of mowing time spent in shade — no solar charging during that share of the time while mowing</div>
                </div>
                <div class="param-group">
                    <label>Mowing Distance Between Turns (m)</label>
                    <input type="number" id="turnDistance" value="10" min="0" step="0.1" />
                    <div style="font-size: 10px; color: #888; margin-top: 0.25rem;">Distance mowed between turns; set to 0 to disable turn overhead</div>
                </div>
                <div class="param-group">
                    <label>Time per Turn (s)</label>
                    <input type="number" id="turnTime" value="5" min="0" step="0.1" />
                    <div style="font-size: 10px; color: #888; margin-top: 0.25rem;">Turning adds time without cutting area and uses the cutting-power draw</div>
                </div>
            </div>

            <div class="stats-box" id="statsBox" style="display: none;">
                <strong>📊 Statistics</strong>
                <div>Total days: <strong id="totalDays">-</strong></div>
                <div>Total hours: <strong id="totalHours">-</strong></div>
                <div>Panel efficiency: <strong id="displayEfficiency">-</strong></div>
                <div style="margin-top: 0.5rem; border-top: 1px solid #ddd; padding-top: 0.5rem;">
                    <div>Avg energy/hour: <strong id="avgEnergy">-</strong> Wh</div>
                    <div>Max energy/hour: <strong id="maxEnergy">-</strong> Wh</div>
                    <div>Min energy/hour: <strong id="minEnergy">-</strong> Wh</div>
                </div>
            </div>

        </div>

        <div>
            <div class="tab-bar">
                <button class="tab-button active" id="tabBtnSimulation" onclick="switchTab('Simulation')">📊 Simulation</button>
                <button class="tab-button" id="tabBtnCalendar" onclick="switchTab('Calendar')">📅 Calendar</button>
            </div>

            <div class="tab-panel active" id="tabPanelSimulation" data-tab="Simulation">
            <div class="chart-container">
                <div style="font-size: 16px; font-weight: 600; margin-bottom: 1rem;">Solar Energy per Hour (Resets at midnight)</div>
                <div style="display: flex; align-items: stretch; border: 1px solid #eee; border-radius: 4px; overflow: hidden;">
                    <canvas id="energyChartAxis" style="flex-shrink: 0; border-right: 1px solid #eee;"></canvas>
                    <div id="chartScrollWrapper" style="flex: 1; min-width: 0; overflow-x: auto; overflow-y: hidden;">
                        <div id="chartWrapper">
                            <canvas id="energyChart"></canvas>
                        </div>
                    </div>
                </div>
                <div class="chart-hint">↔️ Scroll horizontally to see the whole period</div>
            </div>

            <div class="chart-container" id="mowerChartContainer" style="display: none; margin-top: 1.5rem;">
                <div style="font-size: 16px; font-weight: 600; margin-bottom: 1rem;">
                    🤖 Mower Simulation — SoC &amp; Mowing
                    <span style="font-weight: 400; font-size: 12px; color: #999;">
                        (green = cycle OK, red = cycle failed)
                    </span>
                </div>
                <div style="display: flex; align-items: stretch; border: 1px solid #eee; border-radius: 4px; overflow: hidden;">
                    <canvas id="mowerChartAxis" style="flex-shrink: 0; border-right: 1px solid #eee;"></canvas>
                    <div id="mowerChartScrollWrapper" style="flex: 1; min-width: 0; overflow-x: auto; overflow-y: hidden;">
                        <div id="mowerChartWrapper" style="height: 550px; position: relative;">
                            <canvas id="mowerChart"></canvas>
                        </div>
                    </div>
                </div>
                <div class="chart-hint">↔️ Scroll horizontally to see the whole period</div>
            </div>

            <div class="chart-container" id="debtChartContainer" style="display: none; margin-top: 1.5rem;">
                <div style="font-size: 16px; font-weight: 600; margin-bottom: 1rem;">📉 Cumulative Area Missed</div>
                <div style="display: flex; align-items: stretch; border: 1px solid #eee; border-radius: 4px; overflow: hidden;">
                    <canvas id="debtChartAxis" style="flex-shrink: 0; border-right: 1px solid #eee;"></canvas>
                    <div id="debtChartScrollWrapper" style="flex: 1; min-width: 0; overflow-x: auto; overflow-y: hidden;">
                        <div id="debtChartWrapper" style="height: 250px; position: relative;">
                            <canvas id="debtChart"></canvas>
                        </div>
                    </div>
                </div>
                <div class="chart-hint">↔️ Scroll horizontally to see the whole period</div>
            </div>

            <div class="stats-box" id="mowerStatsBox" style="display: none;">
                <strong>🤖 Mowing Results</strong>
                <div>Total 48h cycles: <strong id="totalCycles">-</strong></div>
                <div>✓ Successful: <strong id="successCycles" style="color: #2e7d32;">-</strong></div>
                <div>✗ Failed: <strong id="failedCycles" style="color: #c62828;">-</strong></div>
                <div>Total area missed in simulated period: <strong id="totalMissedArea">-</strong> m²</div>
                <div style="margin-top: 0.5rem; border-top: 1px solid #ddd; padding-top: 0.5rem; max-height: 300px; overflow-y: auto; overflow-x: auto;">
                    <table id="cycleResultsTable" style="width: auto; font-size: 11px;">
                        <thead>
                            <tr>
                                <th>Cycle</th>
                                <th>Result</th>
                                <th class="number">Area Cut (m²)</th>
                                <th class="number">Target (m²)</th>
                                <th class="number">Total Missed Before (m²)</th>
                                <th class="number">Total Missed After (m²)</th>
                                <th>Notes</th>
                            </tr>
                        </thead>
                        <tbody id="cycleBreakdown"></tbody>
                    </table>
                </div>
            </div>

            </div>

            <div class="tab-panel" id="tabPanelCalendar" data-tab="Calendar">
                <div class="chart-container" id="calendarContainer" style="display: none;">
                    <div style="font-size: 16px; font-weight: 600; margin-bottom: 1rem;">
                        📅 Calendar
                        <span style="font-weight: 400; font-size: 12px; color: #999;">
                            (green = cycle OK, pink = cycle failed; top-right badge = failed/total cycles so far, bottom-left badge = cumulative area missed after this cycle when nonzero, m²)
                        </span>
                    </div>
                    <div id="calendarMonths"></div>
                </div>
            </div>

            <div class="tab-panel active" data-tab="Simulation">
            <div class="table-container" style="display: none;" id="tableContainer">
                <div class="table-title" onclick="toggleTable()">📋 Hourly Details (Click to toggle)</div>
                <table id="detailsTable">
                    <thead>
                        <tr>
                            <th>DateTime</th>
                            <th class="number">Irradiance<br/>(Wh/m²)</th>
                            <th class="number">Panel Area<br/>(m²)</th>
                            <th class="number">Efficiency<br/>(%)</th>
                            <th class="number">Harvested<br/>This Hour (Wh)</th>
                            <th class="number">Stored<br/>After Power Eff. (Wh)</th>
                            <th class="number">Daily Total<br/>(Wh)</th>
                            <th class="number">Daily Stored Total<br/>After Power Eff. (Wh)</th>
                        </tr>
                    </thead>
                    <tbody id="tableBody"></tbody>
                </table>
            </div>

            <div class="table-container" style="display: none; margin-top: 1rem;" id="mowerTableContainer">
                <div class="table-title" onclick="toggleMowerTable()">🤖 Mower Simulation — Hourly Details (Click to toggle)</div>
                <table id="mowerDetailsTable">
                    <thead>
                        <tr>
                            <th>DateTime</th>
                            <th class="number">Irradiance<br/>(Wh/m²)</th>
                            <th class="number">Solar<br/>Generated (Wh)</th>
                            <th class="number">Stored<br/>After Power Eff. (Wh)</th>
                            <th class="number">Effective<br/>Cutting Draw (W)</th>
                            <th class="number">Mowing<br/>(fraction of hour)</th>
                            <th class="number">Turning<br/>(fraction of hour)</th>
                            <th class="number">Area Cut<br/>This Hour (m²)</th>
                            <th class="number">Area in<br/>48h Cycle (m²)</th>
                            <th class="number">Cycle<br/>#</th>
                            <th class="number">SoC Before<br/>(%)</th>
                            <th class="number">SoC After<br/>(%)</th>
                            <th class="number">Net Change<br/>(Wh)</th>
                        </tr>
                    </thead>
                    <tbody id="mowerTableBody"></tbody>
                </table>
            </div>
            </div>
        </div>
    </div>
</div>

<script>
let chart = null;

function switchTab(tabName) {
    document.querySelectorAll('[data-tab]').forEach(el => {
        el.classList.toggle('active', el.dataset.tab === tabName);
    });
    document.getElementById('tabBtnSimulation').classList.toggle('active', tabName === 'Simulation');
    document.getElementById('tabBtnCalendar').classList.toggle('active', tabName === 'Calendar');
}

function toggleTable() {
    const container = document.getElementById('tableContainer');
    container.style.display = container.style.display === 'none' ? 'block' : 'none';
}

function toggleMowerTable() {
    const container = document.getElementById('mowerTableContainer');
    container.style.display = container.style.display === 'none' ? 'block' : 'none';
}

function updateCuttingWidth() {
    const disc = parseFloat(document.getElementById('bladeDisc').value) || 0;
    const overlap = parseFloat(document.getElementById('overlap').value) || 0;
    const cuttingWidth = disc - overlap;
    document.getElementById('calcCuttingWidth').textContent = cuttingWidth.toFixed(3) + ' m';
    return cuttingWidth;
}

function getMowerParams() {
    return {
        mowArea: parseFloat(document.getElementById('mowArea').value),
        mowSpeed: parseFloat(document.getElementById('mowSpeed').value),
        bladeDisc: parseFloat(document.getElementById('bladeDisc').value),
        overlap: parseFloat(document.getElementById('overlap').value),
        cuttingWidth: updateCuttingWidth(),
        cuttingPower: parseFloat(document.getElementById('cuttingPower').value),
        standbyPower: parseFloat(document.getElementById('standbyPower').value),
        batteryCapacity: parseFloat(document.getElementById('batteryCapacity').value),
        socMax: parseFloat(document.getElementById('socMax').value),
        socMin: parseFloat(document.getElementById('socMin').value),
        powerEff: parseFloat(document.getElementById('powerEff').value),
        shadePct: parseFloat(document.getElementById('shadePct').value),
        turnDistance: parseFloat(document.getElementById('turnDistance').value),
        turnTime: parseFloat(document.getElementById('turnTime').value)
    };
}

function applyMowerParams(m) {
    if (!m) return;
    document.getElementById('mowArea').value = m.mowArea;
    document.getElementById('mowSpeed').value = m.mowSpeed;
    document.getElementById('bladeDisc').value = m.bladeDisc;
    document.getElementById('overlap').value = m.overlap;
    document.getElementById('cuttingPower').value = m.cuttingPower;
    document.getElementById('standbyPower').value = m.standbyPower;
    document.getElementById('batteryCapacity').value = m.batteryCapacity;
    document.getElementById('socMax').value = m.socMax;
    document.getElementById('socMin').value = m.socMin;
    document.getElementById('powerEff').value = (m.powerEff !== undefined ? m.powerEff : 90);
    document.getElementById('shadePct').value = (m.shadePct !== undefined ? m.shadePct : 30);
    document.getElementById('turnDistance').value = (m.turnDistance !== undefined ? m.turnDistance : 10);
    document.getElementById('turnTime').value = (m.turnTime !== undefined ? m.turnTime : 5);
    updateCuttingWidth();
}

// --- Save / Open project (GRIB/CSV data + all settings bundled in one file) ---

async function saveProject() {
    if (!document.getElementById('fileInfo').style.display ||
        document.getElementById('fileInfo').style.display === 'none') {
        showStatus('fileStatus', 'No data loaded to save yet', 'error');
        return;
    }

    const includeGrib = confirm(
        'Do you also want to embed the original GRIB file in the project file?\\n\\n' +
        'OK = Yes, include the GRIB file (project file will be larger)\\n' +
        'Cancel = No, just save the CSV data + settings (smaller file, enough to recreate everything)'
    );

    const defaultName = 'project_' + new Date().toISOString().slice(0, 10) + '.json';

    // Try the modern File System Access API first (Chrome/Edge/Opera) so the
    // user gets a native "Save As" dialog where BOTH folder and filename can
    // be chosen freely. This must be requested as early as possible, right
    // after a direct user action (the confirm() above is still synchronous),
    // since browsers require an active user gesture to open the picker.
    let fileHandle = null;
    let useModernPicker = false;
    if (window.showSaveFilePicker) {
        try {
            fileHandle = await window.showSaveFilePicker({
                suggestedName: defaultName,
                types: [{
                    description: 'Solar Panel Analyzer-projekt',
                    accept: { 'application/json': ['.json'] }
                }]
            });
            useModernPicker = true;
        } catch (err) {
            if (err && err.name === 'AbortError') {
                // User cancelled the save dialog entirely
                return;
            }
            // Picker unavailable/blocked for some reason — fall back below
            useModernPicker = false;
        }
    }

    showStatus('fileStatus', 'Preparing project file...', 'info');

    try {
        const csvResult = await fetch('/api/get-csv-content').then(r => r.json());
        if (csvResult.error) {
            showStatus('fileStatus', 'Error: ' + csvResult.error, 'error');
            return;
        }

        const project = {
            format: 'solar-panel-analyzer-project',
            version: 1,
            saved_at: new Date().toISOString(),
            csv_filename: csvResult.csv_filename,
            csv_content: csvResult.csv_content,
            settings: {
                panelArea: parseFloat(document.getElementById('panelArea').value),
                ratedPower: parseFloat(document.getElementById('ratedPower').value),
                mower: getMowerParams()
            }
        };

        if (includeGrib) {
            const gribResult = await fetch('/api/get-grib-base64').then(r => r.json());
            if (gribResult.available) {
                project.grib_filename = gribResult.grib_filename;
                project.grib_base64 = gribResult.grib_base64;
            } else {
                showStatus('fileStatus', 'No GRIB source file available right now — saving without it.', 'info');
            }
        }

        const jsonText = JSON.stringify(project);

        if (useModernPicker && fileHandle) {
            // Native picker already chose folder + filename — just write to it
            const writable = await fileHandle.createWritable();
            await writable.write(jsonText);
            await writable.close();
            showStatus('fileStatus', 'Project saved: ' + fileHandle.name, 'success');
        } else {
            // Fallback for browsers without the File System Access API
            // (e.g. Firefox, Safari): classic download, user names the file
            // but it lands in the browser's configured download folder.
            const filename = prompt('Enter a filename for the project:', defaultName);
            if (!filename) return;
            const finalName = filename.endsWith('.json') ? filename : filename + '.json';

            const blob = new Blob([jsonText], { type: 'application/json' });
            const url = URL.createObjectURL(blob);
            const a = document.createElement('a');
            a.href = url;
            a.download = finalName;
            document.body.appendChild(a);
            a.click();
            document.body.removeChild(a);
            URL.revokeObjectURL(url);

            showStatus('fileStatus', 'Project saved: ' + finalName +
                ' (in your browser\\'s downloads folder)', 'success');
        }
    } catch (e) {
        showStatus('fileStatus', 'Error: ' + e, 'error');
    }
}

function handleProjectFileSelect() {
    const input = document.getElementById('projectInput');
    const file = input.files[0];
    if (!file) return;

    showStatus('fileStatus', 'Reading project file...', 'info');

    const reader = new FileReader();
    reader.onload = (e) => {
        let project;
        try {
            project = JSON.parse(e.target.result);
        } catch (err) {
            showStatus('fileStatus', 'Could not read the file — invalid project file', 'error');
            return;
        }

        if (!project.csv_content) {
            showStatus('fileStatus', 'Projektfilen saknar CSV-data', 'error');
            return;
        }

        showStatus('fileStatus', 'Restoring data...', 'info');

        fetch('/api/import-project', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                csv_filename: project.csv_filename,
                csv_content: project.csv_content,
                grib_filename: project.grib_filename,
                grib_base64: project.grib_base64
            })
        })
        .then(r => r.json())
        .then(result => {
            if (result.error) {
                showStatus('fileStatus', 'Error: ' + result.error, 'error');
                return;
            }

            // Apply settings from the project file
            if (project.settings) {
                if (project.settings.panelArea !== undefined) {
                    document.getElementById('panelArea').value = project.settings.panelArea;
                }
                if (project.settings.ratedPower !== undefined) {
                    document.getElementById('ratedPower').value = project.settings.ratedPower;
                }
                applyMowerParams(project.settings.mower);
            }

            updateFileInfo(result.csv_file, result.records);
            showStatus('fileStatus', 'Project loaded: ' + result.csv_file, 'success');

            visualize();
        })
        .catch(e => showStatus('fileStatus', 'Error: ' + e, 'error'));
    };
    reader.readAsText(file);
}

function showStatus(el, msg, type) {
    const status = document.getElementById(el);
    status.textContent = msg;
    status.className = `status show ${type}`;
}

async function handleGribSelect() {
    const input = document.getElementById('gribInput');
    const files = Array.from(input.files);

    if (files.length === 0) return;

    const multiple = files.length > 1;
    let converted = 0;
    let lastResult = null;
    let lastError = null;

    for (let i = 0; i < files.length; i++) {
        const file = files[i];
        showStatus('fileStatus', multiple
            ? `Uploading and converting ${i + 1}/${files.length}: ${file.name}...`
            : 'Uploading and converting...', 'info');

        const formData = new FormData();
        formData.append('file', file);
        // Clear old CSVs once, before the FIRST file in the batch only — so later
        // files in the same selection don't wipe out earlier ones.
        formData.append('clearExisting', i === 0 ? 'true' : 'false');

        try {
            const r = await fetch('/api/convert-grib', { method: 'POST', body: formData });
            const result = await r.json();
            if (result.error) {
                lastError = `${file.name}: ${result.error}`;
                showStatus('fileStatus', `Error converting ${file.name}: ${result.error}`, 'error');
            } else {
                converted++;
                lastResult = result;
            }
        } catch (e) {
            lastError = `${file.name}: ${e}`;
            showStatus('fileStatus', `Error converting ${file.name}: ${e}`, 'error');
        }
    }

    if (lastResult) {
        updateFileInfo(lastResult.csv_file, lastResult.records);
    }

    if (multiple) {
        const summary = `Converted ${converted}/${files.length} file(s)` + (lastError ? ' — see errors above for the rest' : '');
        showStatus('fileStatus', summary, lastError ? 'error' : 'success');
    } else if (!lastError) {
        showStatus('fileStatus', 'Converted: ' + lastResult.csv_file, 'success');
    }

    // Clear the input so selecting the exact same file(s) again still fires onchange
    input.value = '';
}

function updateFileInfo(filename, records) {
    const info = document.getElementById('fileInfo');
    info.innerHTML = `✓ Using: <strong>${filename}</strong><br>${records} records`;
    info.style.display = 'block';
}

function visualize() {
    const panelArea = parseFloat(document.getElementById('panelArea').value);
    const ratedPower = parseFloat(document.getElementById('ratedPower').value);
    
    const efficiency = ratedPower / (1000 * panelArea);
    const efficiencyPercent = (efficiency * 100).toFixed(1);
    
    document.getElementById('calcEfficiency').textContent = efficiencyPercent + ' %';

    const mower = getMowerParams();

    fetch('/api/get-data', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
            panelArea: panelArea,
            panelEff: efficiency,
            efficiency: efficiencyPercent,
            mower: mower
        })
    })
    .then(r => r.json())
    .then(result => {
        if (result.error) {
            showStatus('fileStatus', 'Error: ' + result.error, 'error');
        } else {
            drawChart(result);
            updateStats(result, efficiencyPercent);
        }
    })
    .catch(e => showStatus('fileStatus', 'Error: ' + e, 'error'));
}

function drawChart(result) {
    const canvas = document.getElementById('energyChart');
    if (chart) chart.destroy();

    const labels = result.labels;
    const energyData = result.energy;

    // Make the canvas as wide as the data needs so each hour gets enough
    // room to be readable, then let the outer wrapper scroll horizontally.
    const pxPerPoint = 14;
    const scrollWrapper = document.getElementById('chartScrollWrapper');
    const minWidth = scrollWrapper.clientWidth;
    const chartHeight = 550;
    const computedWidth = Math.max(minWidth, labels.length * pxPerPoint);

    canvas.width = computedWidth;
    canvas.height = chartHeight;
    canvas.style.width = computedWidth + 'px';
    canvas.style.height = chartHeight + 'px';
    document.getElementById('chartWrapper').style.width = computedWidth + 'px';

    const ctx = canvas.getContext('2d');

    chart = new Chart(ctx, {
        type: 'line',
        data: {
            labels: labels,
            datasets: [{
                label: 'Solar Energy (Wh)',
                data: energyData,
                borderColor: 'rgba(255, 165, 0, 1)',
                backgroundColor: 'rgba(255, 165, 0, 0.1)',
                borderWidth: 2.5,
                fill: true,
                tension: 0.3,
                pointRadius: 1
            }]
        },
        options: {
            responsive: false,
            maintainAspectRatio: false,
            animation: false,
            plugins: {
                legend: { display: true, position: 'top' },
                tooltip: {
                    backgroundColor: 'rgba(0,0,0,0.8)',
                    padding: 12
                }
            },
            scales: {
                x: {
                    ticks: {
                        autoSkip: true,
                        font: { size: 11 },
                        maxRotation: 45,
                        minRotation: 0
                    }
                },
                y: {
                    beginAtZero: true,
                    display: false,
                    ticks: { font: { size: 11 } }
                }
            }
        }
    });

    if (chartAxis) chartAxis.destroy();
    chartAxis = createAxisChart('energyChartAxis', chartHeight, chart, 'y');

    // Show table container
    document.getElementById('tableContainer').style.display = 'block';
}

function updateStats(result, efficiencyPercent) {
    document.getElementById('totalDays').textContent = result.stats.totalDays;
    document.getElementById('totalHours').textContent = result.stats.totalHours;
    document.getElementById('displayEfficiency').textContent = efficiencyPercent + ' %';
    document.getElementById('avgEnergy').textContent = result.stats.avgEnergy.toFixed(2);
    document.getElementById('maxEnergy').textContent = result.stats.maxEnergy.toFixed(2);
    document.getElementById('minEnergy').textContent = result.stats.minEnergy.toFixed(2);
    
    document.getElementById('statsBox').style.display = 'block';
    
    // Fill hourly details table
    const tableBody = document.getElementById('tableBody');
    tableBody.innerHTML = '';
    
    for (let i = 0; i < result.hourly.length; i++) {
        const h = result.hourly[i];
        
        const row = document.createElement('tr');
        row.innerHTML = `
            <td>${h.datetime}</td>
            <td class="number">${h.irradiance.toFixed(2)}</td>
            <td class="number">${h.area.toFixed(4)}</td>
            <td class="number">${h.efficiency.toFixed(2)}</td>
            <td class="number"><strong>${h.delta.toFixed(2)}</strong></td>
            <td class="number"><strong>${h.stored_energy.toFixed(2)}</strong></td>
            <td class="number">${h.daily_accumulated.toFixed(2)}</td>
            <td class="number">${h.daily_accumulated_stored.toFixed(2)}</td>
        `;
        tableBody.appendChild(row);
    }
}

// Custom Chart.js plugin: shades the background of each 48h mowing cycle
// green (success) or red (failed) behind the SoC/mowing chart.
const cycleShadingPlugin = {
    id: 'cycleShading',
    beforeDraw(chart) {
        const cycles = chart.config.options.plugins.cycleShading?.cycles;
        if (!cycles || !cycles.length) return;
        const { ctx, chartArea, scales } = chart;
        if (!chartArea) return;
        const x = scales.x;
        ctx.save();
        cycles.forEach(c => {
            const xStart = x.getPixelForValue(c.start_idx);
            const xEndRaw = x.getPixelForValue(c.end_idx);
            const step = x.getPixelForValue(Math.min(c.end_idx + 1, x.max)) - xEndRaw;
            const xEnd = xEndRaw + (isFinite(step) && step > 0 ? step : 10);
            ctx.fillStyle = c.success ? 'rgba(76, 175, 80, 0.10)' : 'rgba(244, 67, 54, 0.18)';
            ctx.fillRect(xStart, chartArea.top, xEnd - xStart, chartArea.bottom - chartArea.top);
        });
        ctx.restore();
    }
};
Chart.register(cycleShadingPlugin);

// Custom Chart.js plugin: draws a vertical dashed line + label marking the
// start of each 48h cycle, drawn on top of the data lines for visibility.
const cycleBoundaryPlugin = {
    id: 'cycleBoundary',
    afterDatasetsDraw(chart) {
        const cycles = chart.config.options.plugins.cycleBoundary?.cycles;
        if (!cycles || !cycles.length) return;
        const { ctx, chartArea, scales } = chart;
        if (!chartArea) return;
        const x = scales.x;
        ctx.save();
        cycles.forEach((c, i) => {
            const xPos = x.getPixelForValue(c.start_idx);
            ctx.beginPath();
            ctx.setLineDash([5, 4]);
            ctx.lineWidth = 1.5;
            ctx.strokeStyle = 'rgba(60, 60, 60, 0.75)';
            ctx.moveTo(xPos, chartArea.top);
            ctx.lineTo(xPos, chartArea.bottom);
            ctx.stroke();

            ctx.setLineDash([]);
            ctx.fillStyle = 'rgba(60, 60, 60, 0.85)';
            ctx.font = 'bold 11px sans-serif';
            ctx.textAlign = 'left';
            ctx.fillText(`Cycle ${i + 1} start`, xPos + 4, chartArea.top + 12);
        });
        ctx.restore();
    }
};
Chart.register(cycleBoundaryPlugin);

let mowerChart = null;
let debtChart = null;
let chartAxis = null, mowerChartAxis = null, debtChartAxis = null;

// Creates a small, non-scrolling chart showing just the left y-axis, mirroring
// the (already-rendered) main chart's computed scale — so the axis stays
// visible while the wide data canvas scrolls horizontally beside it.
function createAxisChart(axisCanvasId, height, mainChart, mainYScaleId) {
    const axisCanvas = document.getElementById(axisCanvasId);
    const axisWidth = 55;
    axisCanvas.width = axisWidth;
    axisCanvas.height = height;
    axisCanvas.style.width = axisWidth + 'px';
    axisCanvas.style.height = height + 'px';
    axisCanvas.style.display = 'block';

    const mainScale = mainChart.scales[mainYScaleId];
    const ctx = axisCanvas.getContext('2d');
    return new Chart(ctx, {
        type: 'line',
        data: { labels: [], datasets: [{ data: [], yAxisID: 'y' }] },
        options: {
            responsive: false,
            maintainAspectRatio: false,
            animation: false,
            layout: { padding: { top: 0, bottom: 0 } },
            plugins: { legend: { display: false }, tooltip: { enabled: false } },
            scales: {
                x: { display: false },
                y: {
                    position: 'left',
                    min: mainScale.min,
                    max: mainScale.max,
                    title: mainScale.options.title,
                    ticks: mainScale.options.ticks
                }
            }
        }
    });
}

function simulateMower() {
    const panelArea = parseFloat(document.getElementById('panelArea').value);
    const ratedPower = parseFloat(document.getElementById('ratedPower').value);
    const efficiency = ratedPower / (1000 * panelArea);
    const mower = getMowerParams();

    const useAllMonths = document.getElementById('useAllMonths').checked;

    fetch('/api/simulate-mower', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
            panelArea: panelArea,
            panelEff: efficiency,
            mower: mower,
            useAllMonths: useAllMonths
        })
    })
    .then(r => r.json())
    .then(result => {
        if (result.error) {
            showStatus('fileStatus', 'Error: ' + result.error, 'error');
        } else {
            drawMowerChart(result);
            drawDebtChart(result);
            updateMowerStats(result);
            drawCalendar(result);
        }
    })
    .catch(e => showStatus('fileStatus', 'Error: ' + e, 'error'));
}

function drawDebtChart(result) {
    document.getElementById('debtChartContainer').style.display = 'block';

    const canvas = document.getElementById('debtChart');
    if (debtChart) debtChart.destroy();

    const labels = result.labels;
    const pxPerPoint = 14;
    const scrollWrapper = document.getElementById('debtChartScrollWrapper');
    const minWidth = scrollWrapper.clientWidth;
    const chartHeight = 230;
    const computedWidth = Math.max(minWidth, labels.length * pxPerPoint);

    canvas.width = computedWidth;
    canvas.height = chartHeight;
    canvas.style.width = computedWidth + 'px';
    canvas.style.height = chartHeight + 'px';
    document.getElementById('debtChartWrapper').style.width = computedWidth + 'px';

    const ctx = canvas.getContext('2d');

    debtChart = new Chart(ctx, {
        type: 'line',
        data: {
            labels: labels,
            datasets: [
                {
                    label: 'Cumulative area missed (m²)',
                    data: result.debt,
                    borderColor: 'rgba(211, 47, 47, 1)',
                    backgroundColor: 'rgba(211, 47, 47, 0.12)',
                    borderWidth: 2,
                    stepped: true,
                    fill: true,
                    pointRadius: 0,
                    yAxisID: 'y',
                    order: 1
                }
            ]
        },
        options: {
            responsive: false,
            maintainAspectRatio: false,
            animation: false,
            plugins: {
                legend: { display: true, position: 'top' },
                tooltip: { backgroundColor: 'rgba(0,0,0,0.8)', padding: 12 },
                cycleBoundary: { cycles: result.cycles }
            },
            scales: {
                x: {
                    ticks: {
                        autoSkip: true,
                        font: { size: 11 },
                        maxRotation: 45,
                        minRotation: 0
                    }
                },
                y: {
                    position: 'left',
                    min: 0,
                    suggestedMax: Math.max(10, ...result.debt) * 1.15,
                    display: false,
                    title: { display: true, text: 'Cumulative area missed (m²)' },
                    ticks: { font: { size: 11 } }
                }
            }
        }
    });

    if (debtChartAxis) debtChartAxis.destroy();
    debtChartAxis = createAxisChart('debtChartAxis', chartHeight, debtChart, 'y');
}

function drawMowerChart(result) {
    document.getElementById('mowerChartContainer').style.display = 'block';

    const canvas = document.getElementById('mowerChart');
    if (mowerChart) mowerChart.destroy();

    const labels = result.labels;
    const pxPerPoint = 14;
    const scrollWrapper = document.getElementById('mowerChartScrollWrapper');
    const minWidth = scrollWrapper.clientWidth;
    const chartHeight = 550;
    const computedWidth = Math.max(minWidth, labels.length * pxPerPoint);

    canvas.width = computedWidth;
    canvas.height = chartHeight;
    canvas.style.width = computedWidth + 'px';
    canvas.style.height = chartHeight + 'px';
    document.getElementById('mowerChartWrapper').style.width = computedWidth + 'px';

    const ctx = canvas.getContext('2d');

    const socMaxLine = labels.map(() => result.soc_max_pct);
    const socMinLine = labels.map(() => result.soc_min_pct);

    mowerChart = new Chart(ctx, {
        type: 'line',
        data: {
            labels: labels,
            datasets: [
                {
                    label: 'SoC at hour start (%)',
                    data: result.hourly.map(h => h.soc_before_pct),
                    borderColor: 'rgba(33, 150, 243, 1)',
                    backgroundColor: 'rgba(33, 150, 243, 0.08)',
                    borderWidth: 2.5,
                    fill: true,
                    tension: 0,
                    pointRadius: 0,
                    yAxisID: 'y',
                    order: 1
                },
                {
                    label: 'SoC Max',
                    data: socMaxLine,
                    borderColor: 'rgba(33, 150, 243, 0.5)',
                    borderDash: [6, 4],
                    borderWidth: 1.5,
                    fill: false,
                    pointRadius: 0,
                    yAxisID: 'y',
                    order: 2
                },
                {
                    label: 'SoC Min',
                    data: socMinLine,
                    borderColor: 'rgba(244, 67, 54, 0.5)',
                    borderDash: [6, 4],
                    borderWidth: 1.5,
                    fill: false,
                    pointRadius: 0,
                    yAxisID: 'y',
                    order: 2
                },
                {
                    label: 'Mowing / Turning (1) / Charging (0)',
                    data: result.mowing,
                    borderColor: 'rgba(255, 140, 0, 1)',
                    backgroundColor: 'rgba(255, 140, 0, 0.15)',
                    borderWidth: 1.5,
                    stepped: true,
                    fill: true,
                    pointRadius: 0,
                    yAxisID: 'y1',
                    order: 3
                },
            ]
        },
        options: {
            responsive: false,
            maintainAspectRatio: false,
            animation: false,
            plugins: {
                legend: { display: true, position: 'top' },
                tooltip: { backgroundColor: 'rgba(0,0,0,0.8)', padding: 12 },
                cycleShading: { cycles: result.cycles },
                cycleBoundary: { cycles: result.cycles }
            },
            scales: {
                x: {
                    ticks: {
                        autoSkip: true,
                        font: { size: 11 },
                        maxRotation: 45,
                        minRotation: 0
                    }
                },
                y: {
                    position: 'left',
                    min: 0,
                    max: 100,
                    display: false,
                    title: { display: true, text: 'SoC (%)' },
                    ticks: { font: { size: 11 } }
                },
                y1: {
                    position: 'right',
                    min: 0,
                    max: 1,
                    grid: { drawOnChartArea: false },
                    ticks: {
                        stepSize: 0.25,
                        font: { size: 11 },
                        callback: v => (v === 1 ? 'Full hour' : v === 0 ? 'None' : Math.round(v * 100) + '%')
                    }
                }
            }
        }
    });

    if (mowerChartAxis) mowerChartAxis.destroy();
    mowerChartAxis = createAxisChart('mowerChartAxis', chartHeight, mowerChart, 'y');
}

function drawCalendar(result) {
    document.getElementById('calendarContainer').style.display = 'block';
    const container = document.getElementById('calendarMonths');
    container.innerHTML = '';

    // Cumulative failed-cycle count, indexed by cycle number (1-based).
    // cumulativeFailed[c] = total failed cycles among cycles 1..c.
    const cumulativeFailed = [0];
    result.cycles.forEach((c, idx) => {
        cumulativeFailed.push(cumulativeFailed[idx] + (c.success ? 0 : 1));
    });

    // Group hours by calendar date, keeping each date's cycle number
    // (every hour in a date shares the same cycle, since cycles are
    // exactly 48h and calendar-aligned).
    const dayInfo = {}; // 'YYYY-MM-DD' -> cycle_number
    result.hourly.forEach(h => {
        const date = h.datetime.slice(0, 10);
        if (!(date in dayInfo)) dayInfo[date] = h.cycle_number;
    });

    // Group dates by month 'YYYY-MM'
    const months = {}; // 'YYYY-MM' -> { daysInMonth, firstWeekday, dayInfo: {dayNum: cycle_number} }
    Object.keys(dayInfo).sort().forEach(dateStr => {
        const [y, mo, d] = dateStr.split('-').map(Number);
        const monthKey = `${y}-${String(mo).padStart(2, '0')}`;
        if (!months[monthKey]) {
            const firstOfMonth = new Date(y, mo - 1, 1);
            const daysInMonth = new Date(y, mo, 0).getDate();
            // Monday-first weekday index (0 = Monday ... 6 = Sunday)
            const firstWeekday = (firstOfMonth.getDay() + 6) % 7;
            months[monthKey] = { year: y, month: mo, daysInMonth, firstWeekday, days: {} };
        }
        months[monthKey].days[d] = dayInfo[dateStr];
    });

    const monthNames = ['January','February','March','April','May','June','July','August','September','October','November','December'];
    const weekdayLabels = ['Mo','Tu','We','Th','Fr','Sa','Su'];

    Object.keys(months).sort().forEach(monthKey => {
        const m = months[monthKey];
        const block = document.createElement('div');
        block.className = 'calendar-month';

        const title = document.createElement('div');
        title.className = 'calendar-month-title';
        title.textContent = `${monthNames[m.month - 1]} ${m.year}`;
        block.appendChild(title);

        const grid = document.createElement('div');
        grid.className = 'calendar-grid';

        weekdayLabels.forEach(wd => {
            const wdEl = document.createElement('div');
            wdEl.className = 'calendar-weekday';
            wdEl.textContent = wd;
            grid.appendChild(wdEl);
        });

        for (let i = 0; i < m.firstWeekday; i++) {
            const empty = document.createElement('div');
            empty.className = 'calendar-day empty';
            grid.appendChild(empty);
        }

        for (let day = 1; day <= m.daysInMonth; day++) {
            const cell = document.createElement('div');
            const cycleNum = m.days[day];
            if (cycleNum === undefined) {
                cell.className = 'calendar-day empty';
            } else {
                const cycle = result.cycles[cycleNum - 1];
                cell.className = 'calendar-day ' + (cycle.success ? 'ok' : 'failed');
                cell.title = `Cycle ${cycleNum}: ${cycle.success ? 'OK' : 'Failed'} (${cycle.area_cut} / ${cycle.target} m²)`;
                const numEl = document.createElement('div');
                numEl.className = 'day-num';
                numEl.textContent = day;
                cell.appendChild(numEl);
                const failed = cumulativeFailed[cycleNum];
                if (failed > 0 && !cycle.success) {
                    const badge = document.createElement('div');
                    badge.className = 'fail-badge';
                    badge.textContent = `${failed}/${cycleNum}`;
                    cell.appendChild(badge);
                }
                if (cycle.debt_after > 0) {
                    const debtBadge = document.createElement('div');
                    debtBadge.className = 'debt-badge';
                    debtBadge.textContent = Math.round(cycle.debt_after);
                    debtBadge.title = `Cumulative area missed after this cycle: ${cycle.debt_after} m²`;
                    cell.appendChild(debtBadge);
                }
            }
            grid.appendChild(cell);
        }

        block.appendChild(grid);
        container.appendChild(block);
    });
}

function updateMowerStats(result) {
    document.getElementById('mowerStatsBox').style.display = 'block';
    document.getElementById('totalCycles').textContent = result.stats.total_cycles;
    document.getElementById('successCycles').textContent = result.stats.success_cycles;
    document.getElementById('failedCycles').textContent = result.stats.failed_cycles;
    document.getElementById('totalMissedArea').textContent = result.stats.cumulative_shortfall_m2.toFixed(2);

    const breakdown = document.getElementById('cycleBreakdown');
    breakdown.innerHTML = '';
    result.cycles.forEach((c, i) => {
        const row = document.createElement('tr');
        const icon = c.success ? '✓ OK' : '✗ Failed';
        const color = c.success ? '#2e7d32' : '#c62828';
        const notes = c.incomplete ? 'Incomplete period' : '';
        row.style.color = color;
        row.innerHTML = `
            <td>${i + 1}</td>
            <td>${icon}</td>
            <td class="number">${c.area_cut}</td>
            <td class="number">${c.target}</td>
            <td class="number">${c.debt_before}</td>
            <td class="number">${c.debt_after}</td>
            <td>${notes}</td>
        `;
        breakdown.appendChild(row);
    });

    // Fill mower hourly details table
    document.getElementById('mowerTableContainer').style.display = 'block';
    const mowerTableBody = document.getElementById('mowerTableBody');
    mowerTableBody.innerHTML = '';

    for (let i = 0; i < result.hourly.length; i++) {
        const h = result.hourly[i];
        const row = document.createElement('tr');
        row.innerHTML = `
            <td>${h.datetime}</td>
            <td class="number">${h.irradiance.toFixed(2)}</td>
            <td class="number">${h.solar_wh.toFixed(2)}</td>
            <td class="number"><strong>${h.stored_solar_wh.toFixed(2)}</strong></td>
            <td class="number">${h.effective_cutting_draw.toFixed(2)}</td>
            <td class="number">${h.mowing_fraction.toFixed(3)}</td>
            <td class="number">${h.turning_fraction.toFixed(3)}</td>
            <td class="number">${h.area_cut_this_hour.toFixed(2)}</td>
            <td class="number">${h.area_in_cycle.toFixed(2)}</td>
            <td class="number">${h.cycle_number}</td>
            <td class="number">${h.soc_before_pct.toFixed(2)}</td>
            <td class="number">${h.soc_after_pct.toFixed(2)}</td>
            <td class="number"><strong>${h.net_change_wh.toFixed(2)}</strong></td>
        `;
        mowerTableBody.appendChild(row);
    }
}

window.addEventListener('load', () => {
    updateCuttingWidth();
    
    fetch('/api/status')
        .then(r => r.json())
        .then(result => {
            if (result.csv_file) {
                updateFileInfo(result.csv_file, result.records);
                visualize();
            }
        });
});
</script>

</body>
</html>
'''


@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)


@app.route('/api/status', methods=['GET'])
def status():
    """Return current CSV file status."""
    if current_csv:
        df = pd.read_csv(current_csv)
        return {'csv_file': current_csv, 'records': len(df)}
    return {'csv_file': None, 'records': 0}


@app.route('/api/get-csv-content', methods=['GET'])
def get_csv_content():
    """Return the raw text content of the currently loaded CSV, for project export."""
    try:
        if not current_csv or not os.path.exists(current_csv):
            return {'error': 'No CSV file loaded'}
        with open(current_csv, 'r', encoding='utf-8') as f:
            content = f.read()
        return {
            'csv_filename': os.path.basename(current_csv),
            'csv_content': content
        }
    except Exception as e:
        return {'error': str(e)}


@app.route('/api/get-grib-base64', methods=['GET'])
def get_grib_base64():
    """Return the current GRIB source file as base64, for optional project export."""
    try:
        if not current_grib_path or not os.path.exists(current_grib_path):
            return {'available': False}
        with open(current_grib_path, 'rb') as f:
            raw = f.read()
        encoded = base64.b64encode(raw).decode('ascii')
        return {
            'available': True,
            'grib_filename': current_grib_filename,
            'grib_base64': encoded,
            'size_bytes': len(raw)
        }
    except Exception as e:
        return {'error': str(e)}


@app.route('/api/import-project', methods=['POST'])
def import_project():
    """
    Restore a previously saved project: write the embedded CSV (and, if
    present, the embedded GRIB) back to disk and make the CSV the active
    data source. Settings themselves are applied client-side from the same
    project file — this endpoint only needs to restore the data files.
    """
    try:
        global current_csv, current_grib_path, current_grib_filename
        
        payload = request.get_json()
        csv_filename = payload.get('csv_filename', 'project_data.csv')
        csv_content = payload.get('csv_content')
        grib_filename = payload.get('grib_filename')
        grib_base64 = payload.get('grib_base64')
        
        if not csv_content:
            return {'error': 'Projektfilen saknar CSV-data'}
        
        # Always start fresh, same as any other load
        delete_old_csv_files()
        
        safe_csv_name = os.path.basename(csv_filename) or 'project_data.csv'
        with open(safe_csv_name, 'w', encoding='utf-8') as f:
            f.write(csv_content)
        
        current_csv = safe_csv_name
        current_grib_path = None
        current_grib_filename = None
        
        if grib_base64 and grib_filename:
            try:
                raw = base64.b64decode(grib_base64)
                safe_grib_name = os.path.basename(grib_filename)
                with open(safe_grib_name, 'wb') as f:
                    f.write(raw)
                current_grib_path = safe_grib_name
                current_grib_filename = safe_grib_name
                print(f"✓ Also restored the GRIB source file: {safe_grib_name}")
            except Exception as e:
                print(f"⚠️  Could not restore the GRIB file: {e}")
        
        df = pd.read_csv(current_csv)
        print(f"✓ Project loaded — CSV: {current_csv} ({len(df)} rows)")
        
        return {'csv_file': current_csv, 'records': len(df)}
    
    except Exception as e:
        print(f"❌ Error in /api/import-project: {str(e)}")
        return {'error': str(e)}


@app.route('/api/convert-grib', methods=['POST'])
def convert_grib():
    """Convert uploaded GRIB file to CSV. Always deletes old CSVs first."""
    try:
        if 'file' not in request.files:
            return {'error': 'No file provided'}
        
        file = request.files['file']
        
        # Delete old CSV files first so conversion starts fresh — but only when
        # requested (defaults to true for a lone manual upload). When uploading
        # several GRIB files as one batch, the frontend clears once before the
        # FIRST file and passes clearExisting=false for the rest, so each file
        # doesn't wipe out the ones already converted earlier in the same batch.
        clear_existing = request.form.get('clearExisting', 'true').lower() != 'false'
        if clear_existing:
            delete_old_csv_files()
        
        # Save temporarily — use Python's tempfile module instead of a
        # hardcoded Unix path ('/tmp/...'), which doesn't exist on Windows
        # and caused "No such file or directory" there.
        temp_path = os.path.join(tempfile.gettempdir(), os.path.basename(file.filename))
        file.save(temp_path)
        
        # Convert
        csv_filename = Path(file.filename).stem + '.csv'
        success, result = convert_grib_to_csv(temp_path, csv_filename)
        
        if success:
            global current_csv, current_grib_path, current_grib_filename
            current_csv = csv_filename
            current_grib_path = temp_path
            current_grib_filename = file.filename
            df = pd.read_csv(csv_filename)
            return {'csv_file': csv_filename, 'records': len(df)}
        else:
            return {'error': result}
    
    except Exception as e:
        return {'error': str(e)}


@app.route('/api/get-data', methods=['POST'])
def get_data():
    """Get chart data from CSV."""
    try:
        if not current_csv or not os.path.exists(current_csv):
            return {'error': 'No CSV file loaded'}
        
        payload = request.get_json()
        panel_area = payload['panelArea']
        panel_eff = payload['panelEff']
        rated_power = float(panel_area) * float(panel_eff) * 1000.0
        efficiency_percent = payload.get('efficiency', '?')
        mower = payload.get('mower', {})
        power_eff = float(mower.get('powerEff', 90)) / 100.0  # charging losses, see simulate_mower
        
        df = pd.read_csv(current_csv)
        df['datetime'] = pd.to_datetime(df['datetime'])
        df = df.sort_values('datetime')
        
        # Print parameters to console
        print("\n" + "="*60)
        print("📊 SOLAR PANEL ANALYZER - COMPUTED PARAMETERS")
        print("="*60)
        print(f"CSV File:              {current_csv}")
        print(f"Records:               {len(df)} hours")
        print(f"Date Range:            {df['datetime'].min().strftime('%Y-%m-%d')} to {df['datetime'].max().strftime('%Y-%m-%d')}")
        print(f"\nPanel Configuration:")
        print(f"  Area:                {panel_area:.4f} m²")
        print(f"  Efficiency:          {efficiency_percent} %")
        print(f"  Efficiency (factor): {panel_eff:.6f}")
        print(f"\nIrradiance Range:")
        irr_min = df['irradiance_wh_m2'].min()
        irr_max = df['irradiance_wh_m2'].max()
        irr_mean = df['irradiance_wh_m2'].mean()
        print(f"  Min:                 {irr_min:.2f} Wh/m²")
        print(f"  Max:                 {irr_max:.2f} Wh/m²")
        print(f"  Avg:                 {irr_mean:.2f} Wh/m²")
        if mower:
            print(f"\nRobotic Mower:")
            print(f"  Cutting Area:        {mower.get('mowArea')} m²")
            print(f"  Average Speed:       {mower.get('mowSpeed')} m/s")
            print(f"  Blade Disc:          {mower.get('bladeDisc')} m")
            print(f"  Overlap:             {mower.get('overlap')} m")
            print(f"  Cutting Width (disc-overlap): {mower.get('cuttingWidth'):.3f} m")
            print(f"  Cutting Power:       {mower.get('cuttingPower')} W")
            print(f"  Standby Power:       {mower.get('standbyPower')} W")
            print(f"  Battery Capacity:    {mower.get('batteryCapacity')} Wh")
            print(f"  SoC Max:             {mower.get('socMax')} %")
            print(f"  SoC Min:             {mower.get('socMin')} %")
            print(f"  Power Efficiency:    {mower.get('powerEff')} %")
            print(f"  Shade Percentage:    {mower.get('shadePct')} %")
            print(f"  Distance between turns: {mower.get('turnDistance', 10)} m")
            print(f"  Time per turn:          {mower.get('turnTime', 5)} s")
        print("="*60 + "\n")
        
        labels = []
        energy_values = []
        hourly_details = []
        
        current_date = None
        daily_accumulated = 0.0
        daily_accumulated_stored = 0.0
        
        for _, row in df.iterrows():
            dt = row['datetime']
            irradiance = row['irradiance_wh_m2']
            
            # Check if we crossed midnight (new day)
            if current_date is None:
                current_date = dt.date()
            elif dt.date() != current_date:
                # Day changed - reset accumulated energy
                daily_accumulated = 0.0
                daily_accumulated_stored = 0.0
                current_date = dt.date()
            
            # Harvested energy this hour (at the panel, before charging losses)
            energy_wh = pvwatts_hourly_energy(irradiance, rated_power)
            
            # Delta is the energy generated this hour (not cumulative difference)
            delta_wh = energy_wh
            
            # Energy actually stored in the battery after Power Efficiency losses
            stored_wh = energy_wh * power_eff
            
            # Accumulated for the day
            daily_accumulated += energy_wh
            daily_accumulated_stored += stored_wh
            
            label = dt.strftime('%Y-%m-%d %H:%M')
            labels.append(label)
            # For chart, show the delta (hourly generation, not cumulative)
            energy_values.append(delta_wh)
            
            # Store detailed hourly data
            hourly_details.append({
                'datetime': label,
                'irradiance': irradiance,
                'area': panel_area,
                'efficiency': panel_eff * 100,
                'energy': energy_wh,
                'delta': delta_wh,
                'stored_energy': stored_wh,
                'daily_accumulated': daily_accumulated,
                'daily_accumulated_stored': daily_accumulated_stored
            })
        
        stats = {
            'totalDays': len(df['datetime'].dt.date.unique()),
            'totalHours': len(df),
            'avgEnergy': sum(energy_values) / len(energy_values) if energy_values else 0,
            'maxEnergy': max(energy_values) if energy_values else 0,
            'minEnergy': min(energy_values) if energy_values else 0,
        }
        
        return {
            'labels': labels,
            'energy': energy_values,
            'stats': stats,
            'hourly': hourly_details
        }
    
    except Exception as e:
        print(f"❌ Error in /api/get-data: {str(e)}")
        return {'error': str(e)}


@app.route('/api/simulate-mower', methods=['POST'])
def simulate_mower():
    """
    Simulate the robotic mower against the loaded hourly solar data.

    Rules:
    - Simulation starts at midnight (first row) with SoC = SoC Max.
    - Operation only ever happens 08:00-19:59 (stops at 20:00, too dark).
    - Target: mow_area_target m² must be cut within every rolling 48h cycle.
    - The mower charges in place. If SoC reaches its minimum while mowing,
      it waits at standby power until SoC Max, then resumes mowing.
    - After each configured distance of productive mowing, the mower spends
      the configured time turning. Turning adds no cut area but uses the same
      battery draw and shade assumptions as mowing.
    - While mowing: battery drains by (effective cutting draw - available
      solar) net. Shade Percentage reduces the solar available while mowing
      (that % of the mowing time gets zero solar, as if fully shaded);
      the rest of the time (not spent in shade) behaves as plain sunlight.
    - While charging/idle: all solar power goes into the battery. The mower
      waits until SoC reaches SoC Max again before resuming mowing, if the
      cycle's area target isn't met yet.
    - A cycle's mowing is marked failed if mow_area_target isn't reached
      within the 48h window.
    - Power Efficiency (power_eff) models conversion losses: only a
      fraction of generated solar energy is actually stored, and cutting
      draws more from the battery than its nominal power to compensate for
      drivetrain losses. Standby power is left unaffected.
    """
    try:
        payload = request.get_json()
        use_all_months = bool(payload.get('useAllMonths', False))
        
        if use_all_months:
            df = load_combined_dataframe()
            if df is None or df.empty:
                return {'error': 'No CSV files available to combine'}
        else:
            if not current_csv or not os.path.exists(current_csv):
                return {'error': 'No CSV file loaded'}
            df = pd.read_csv(current_csv)
            df['datetime'] = pd.to_datetime(df['datetime'])
            df = df.sort_values('datetime').reset_index(drop=True)
        
        panel_area = payload['panelArea']
        panel_eff = payload['panelEff']
        rated_power = float(panel_area) * float(panel_eff) * 1000.0
        mower = payload['mower']
        
        mow_area_target = float(mower['mowArea'])
        mow_speed = float(mower['mowSpeed'])
        cutting_width = float(mower['cuttingWidth'])
        cutting_power = float(mower['cuttingPower'])
        standby_power = float(mower['standbyPower'])
        battery_capacity = float(mower['batteryCapacity'])
        soc_max_pct = float(mower['socMax'])
        soc_min_pct = float(mower['socMin'])
        power_eff_pct = float(mower.get('powerEff', 90))
        power_eff = power_eff_pct / 100.0  # e.g. 0.90 — losses in charging electronics/motor driver
        shade_pct = float(mower.get('shadePct', 30))
        shade_fraction = shade_pct / 100.0  # share of mowing time with zero solar (fully shaded)
        turn_distance_m = float(mower.get('turnDistance', 10))
        turn_time_s = float(mower.get('turnTime', 5))
        if turn_distance_m < 0 or turn_time_s < 0:
            return {'error': 'Turn distance and turn time must be non-negative'}
        turn_overhead_enabled = turn_distance_m > 0 and turn_time_s > 0
        
        soc_max_wh = battery_capacity * (soc_max_pct / 100.0)
        soc_min_wh = battery_capacity * (soc_min_pct / 100.0)
        
        # m²/s -> m²/hour while actively mowing a full hour
        area_rate_per_hour = mow_speed * cutting_width * 3600.0
        
        n = len(df)
        
        print("\n" + "="*60)
        print("🤖 MOWER SIMULATION")
        print("="*60)
        if use_all_months:
            print(f"Mode:                Combined — {n} hours ({n/24:.1f} days) across all available months")
        else:
            print(f"Mode:                Single file — {n} hours ({n/24:.1f} days)")
        print(f"Target:              {mow_area_target} m² per 48h cycle")
        print(f"Area rate (mowing):  {area_rate_per_hour:.2f} m²/h")
        print(f"SoC max:             {soc_max_wh:.2f} Wh ({soc_max_pct}%)")
        print(f"SoC min:             {soc_min_wh:.2f} Wh ({soc_min_pct}%)")
        print(f"Cutting power:       {cutting_power} W")
        print(f"Standby power:       {standby_power} W")
        print(f"Power efficiency:    {power_eff_pct}% (charging + cutting draw; standby unaffected)")
        print(f"Shade percentage:    {shade_pct}% (of mowing time, zero solar)")
        print(f"Turn pattern:        every {turn_distance_m:.2f} m, {turn_time_s:.2f} s per turn")
        print("-"*60)
        
        soc = soc_max_wh  # start at midnight with SoC max
        state = 'idle'  # 'mow' | 'idle'
        turn_remaining_h = 0.0
        distance_until_turn_m = turn_distance_m if turn_overhead_enabled else float('inf')
        
        cycle_length_hours = 48
        cycle_start_idx = 0
        area_in_cycle = 0.0
        
        cumulative_shortfall_m2 = 0.0
        cycle_target = mow_area_target
        
        labels = []
        soc_percent_arr = []
        mowing_arr = []
        debt_arr = []  # cumulative missed area from completed cycles
        cycle_boundary_arr = []  # 1 at the first hour of each new 48h cycle, else 0 — used to draw cycle-start markers
        hourly_details = []
        
        cycles = []
        
        for i in range(n):
            dt = df.loc[i, 'datetime']
            irradiance = df.loc[i, 'irradiance_wh_m2']
            hour_of_day = dt.hour
            solar_wh = pvwatts_hourly_energy(irradiance, rated_power)
            # Power Efficiency: losses in the power electronics.
            # - Charging: only a share (power_eff) of generated solar energy is actually stored.
            # - Cutting/Turning: the motor driver draws more from the battery than the
            #   nominal power to deliver it, so the actual battery draw is power / power_eff.
            # Standby is left unaffected (per Sebastian's request).
            stored_solar_wh = solar_wh * power_eff
            effective_cutting_draw = cutting_power / power_eff
            
            in_work_window = 8 <= hour_of_day < 20
            
            # Close out a finished 48h cycle
            hours_since_cycle_start = i - cycle_start_idx
            if hours_since_cycle_start >= cycle_length_hours:
                cycle_shortfall = max(0.0, mow_area_target - area_in_cycle)
                success = cycle_shortfall <= 1e-9
                cycle_debt_before = cumulative_shortfall_m2
                cumulative_shortfall_m2 += cycle_shortfall
                cycles.append({
                    'start_idx': cycle_start_idx,
                    'end_idx': i - 1,
                    'area_cut': round(area_in_cycle, 2),
                    'target': round(mow_area_target, 2),
                    'base_target': mow_area_target,
                    'debt_before': round(cycle_debt_before, 2),
                    'debt_after': round(cumulative_shortfall_m2, 2),
                    'shortfall': round(cycle_shortfall, 2),
                    'success': bool(success),
                    'incomplete': False
                })
                print(f"Cycle {len(cycles)}: {area_in_cycle:.1f} / {mow_area_target:.1f} m² "
                      f"{'✓ OK' if success else '✗ FAILED'} — cycle shortfall: {cycle_shortfall:.1f} m², "
                      f"cumulative missed: {cumulative_shortfall_m2:.1f} m²")
                cycle_start_idx = i
                area_in_cycle = 0.0
            
            cycle_boundary_arr.append(1 if i == cycle_start_idx else 0)
            debt_arr.append(round(cumulative_shortfall_m2, 2))
            
            # --- Sub-hour simulation ---
            # Rather than treating the whole hour as one atomic block (which lets
            # SoC overshoot past SoC Min/Max before the next hourly check), split
            # the hour into segments: mow/turn/charge until the exact moment SoC
            # hits its limit or the area target is met, then switch state
            # and continue simulating the REST of the same hour in the new state.
            EPS = 1e-9
            remaining_hour = 1.0
            mowing_time_this_hour = 0.0
            turning_time_this_hour = 0.0
            soc_before_hour = soc
            
            if not in_work_window:
                # Always standby outside the work window — no state switching possible
                state = 'idle'
                rate_net = stored_solar_wh - standby_power
                soc += rate_net * remaining_hour
                soc = max(0.0, min(soc, soc_max_wh))
            else:
                while remaining_hour > EPS:
                    area_left = cycle_target - area_in_cycle
                    
                    if state == 'mow':
                        if area_left <= EPS or soc <= soc_min_wh + EPS:
                            state = 'idle'
                            continue

                        if turn_remaining_h > EPS:
                            rate_net = stored_solar_wh * (1.0 - shade_fraction) - effective_cutting_draw
                            if rate_net < 0:
                                time_to_min = (soc - soc_min_wh) / (-rate_net)
                            else:
                                time_to_min = float('inf')
                            t = min(remaining_hour, turn_remaining_h, time_to_min)
                            t = max(t, 0.0)

                            soc += rate_net * t
                            soc = max(0.0, min(soc, soc_max_wh))
                            turn_remaining_h -= t
                            turning_time_this_hour += t
                            remaining_hour -= t
                            continue
                        
                        # Shade Percentage: that share of the mowing time gets zero
                        # solar (fully shaded); the rest behaves as plain sunlight.
                        rate_net = stored_solar_wh * (1.0 - shade_fraction) - effective_cutting_draw
                        time_to_area_target = area_left / area_rate_per_hour
                        if rate_net < 0:
                            time_to_min = (soc - soc_min_wh) / (-rate_net)
                        else:
                            time_to_min = float('inf')
                        
                        time_to_turn = (
                            distance_until_turn_m / (mow_speed * 3600.0)
                            if turn_overhead_enabled else float('inf')
                        )
                        t = min(remaining_hour, time_to_area_target, time_to_min, time_to_turn)
                        t = max(t, 0.0)
                        
                        soc += rate_net * t
                        soc = max(0.0, min(soc, soc_max_wh))
                        area_in_cycle += area_rate_per_hour * t
                        mowing_time_this_hour += t
                        if turn_overhead_enabled:
                            distance_until_turn_m -= mow_speed * 3600.0 * t
                        remaining_hour -= t

                        if turn_overhead_enabled and distance_until_turn_m <= EPS:
                            distance_until_turn_m = turn_distance_m
                            turn_remaining_h = turn_time_s / 3600.0
                        
                        if remaining_hour > EPS:
                            continue  # Re-check SoC, area target, or the next turn.
                    
                    else:  # idle / charging
                        if area_left <= EPS:
                            # Nothing left to mow this cycle — charge for the rest of the hour.
                            rate_net = stored_solar_wh - standby_power
                            soc += rate_net * remaining_hour
                            soc = max(0.0, min(soc, soc_max_wh))
                            remaining_hour = 0.0
                            continue
                        if soc >= soc_max_wh - EPS:
                            state = 'mow'
                            continue
                        
                        rate_net = stored_solar_wh - standby_power
                        if rate_net > 0:
                            time_to_max = (soc_max_wh - soc) / rate_net
                        else:
                            time_to_max = float('inf')
                        
                        t = min(remaining_hour, time_to_max)
                        t = max(t, 0.0)
                        
                        soc += rate_net * t
                        soc = max(0.0, min(soc, soc_max_wh))
                        remaining_hour -= t
                        
                        if remaining_hour > EPS:
                            continue
            
            labels.append(dt.strftime('%Y-%m-%d %H:%M'))
            soc_percent_arr.append(round((soc / battery_capacity) * 100, 2))
            # Operating time includes both productive mowing and turning.
            mowing_arr.append(round(mowing_time_this_hour + turning_time_this_hour, 3))
            
            area_cut_this_hour = area_rate_per_hour * mowing_time_this_hour
            hourly_details.append({
                'datetime': dt.strftime('%Y-%m-%d %H:%M'),
                'irradiance': round(float(irradiance), 2),
                'solar_wh': round(solar_wh, 2),
                'stored_solar_wh': round(stored_solar_wh, 2),
                'effective_cutting_draw': round(effective_cutting_draw, 2),
                'mowing_fraction': round(mowing_time_this_hour, 3),
                'turning_fraction': round(turning_time_this_hour, 3),
                'soc_before_pct': round((soc_before_hour / battery_capacity) * 100, 2),
                'soc_after_pct': round((soc / battery_capacity) * 100, 2),
                'net_change_wh': round(soc - soc_before_hour, 2),
                'area_cut_this_hour': round(area_cut_this_hour, 2),
                'area_in_cycle': round(area_in_cycle, 2),
                'cycle_target': round(cycle_target, 2),
                'cycle_number': len(cycles) + 1
            })
        
        # Final (possibly partial) cycle
        final_shortfall = max(0.0, mow_area_target - area_in_cycle)
        final_success = final_shortfall <= 1e-9
        final_debt_before = cumulative_shortfall_m2
        cumulative_shortfall_m2 += final_shortfall
        cycles.append({
            'start_idx': cycle_start_idx,
            'end_idx': n - 1,
            'area_cut': round(area_in_cycle, 2),
            'target': round(mow_area_target, 2),
            'base_target': mow_area_target,
            'debt_before': round(final_debt_before, 2),
            'debt_after': round(cumulative_shortfall_m2, 2),
            'shortfall': round(final_shortfall, 2),
            'success': bool(final_success),
            'incomplete': (n - cycle_start_idx) < cycle_length_hours
        })
        print(f"Cycle {len(cycles)}: {area_in_cycle:.1f} / {mow_area_target:.1f} m² "
              f"{'✓ OK' if final_success else '✗ FAILED'}"
              f"{' (incomplete period)' if cycles[-1]['incomplete'] else ''} — "
              f"cycle shortfall: {final_shortfall:.1f} m², "
              f"cumulative missed: {cumulative_shortfall_m2:.1f} m²")
        if debt_arr:
            debt_arr[-1] = round(cumulative_shortfall_m2, 2)
        
        total_cycles = len(cycles)
        failed_cycles = sum(1 for c in cycles if not c['success'])
        
        print("-"*60)
        print(f"Total cycles:        {total_cycles}")
        print(f"Successful:          {total_cycles - failed_cycles}")
        print(f"Failed:              {failed_cycles}")
        print(f"Total area missed:   {cumulative_shortfall_m2:.2f} m²")
        print("="*60 + "\n")
        
        return {
            'labels': labels,
            'soc_percent': soc_percent_arr,
            'mowing': mowing_arr,
            'debt': debt_arr,
            'cycle_boundary': cycle_boundary_arr,
            'cycles': cycles,
            'soc_max_pct': soc_max_pct,
            'soc_min_pct': soc_min_pct,
            'hourly': hourly_details,
            'stats': {
                'total_cycles': total_cycles,
                'failed_cycles': failed_cycles,
                'success_cycles': total_cycles - failed_cycles,
                'cumulative_shortfall_m2': round(cumulative_shortfall_m2, 2)
            }
        }
    
    except Exception as e:
        print(f"❌ Error in /api/simulate-mower: {str(e)}")
        return {'error': str(e)}


def delete_old_csv_files():
    """Delete all CSV files in the current directory so conversion always starts fresh."""
    csv_files = find_csv_files()
    for csv_file in csv_files:
        try:
            os.remove(csv_file)
            print(f"🗑️  Deleted old CSV: {csv_file}")
        except Exception as e:
            print(f"⚠️  Could not delete {csv_file}: {e}")


def main():
    """Initialize and start the application."""
    global current_csv, current_grib_path, current_grib_filename
    
    print("\n" + "="*60)
    print("☀️  SOLAR PANEL ANALYZER")
    print("="*60)
    print(f"Script folder: {SCRIPT_DIR}")
    
    # Always delete old CSV files first, then convert GRIB fresh.
    # This guarantees the data always reflects the current conversion
    # logic (e.g. de-accumulation fixes) instead of stale cached CSVs.
    delete_old_csv_files()
    
    grib_files = find_grib_files()
    converted_csvs = []
    if grib_files:
        print(f"\nFound {len(grib_files)} GRIB file(s):")
        for i, f in enumerate(grib_files, 1):
            print(f"  {i}. {f}")
        
        # Convert every GRIB file found — not just the first one.
        print()
        for grib_file in grib_files:
            print(f"Converting {grib_file}...")
            success, result = convert_grib_to_csv(grib_file)
            
            if success:
                df = pd.read_csv(result)
                print(f"✓ Converted to: {result}")
                print(f"  Records: {len(df)} hours\n")
                converted_csvs.append((grib_file, result))
            else:
                print(f"✗ Error converting {grib_file}: {result}\n")
        
        # Make the first successful conversion the active data source in
        # the web UI (can be changed manually via upload later).
        if converted_csvs:
            first_grib, first_csv = converted_csvs[0]
            current_csv = first_csv
            current_grib_path = first_grib
            current_grib_filename = os.path.basename(first_grib)
    
    if converted_csvs:
        print(f"📦 Converted {len(converted_csvs)} of {len(grib_files)} GRIB file(s) to CSV.")
        print(f"📊 Active data source: {current_csv}")
    elif current_csv:
        print(f"\n📊 Data file: {current_csv}")
    else:
        print("\n⚠️  No GRIB files found.")
        print("   Upload a GRIB file in the web app to get started.\n")
    
    print("="*60)
    print("🌐 Starting web interface...")
    print("   Open: http://localhost:5000")
    print("="*60 + "\n")
    app.run(debug=False, port=5000, use_reloader=False)


if __name__ == '__main__':
    main()
