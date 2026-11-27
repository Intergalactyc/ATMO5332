from dataclasses import dataclass
import load_observations, transform_meso, load_results, transform_tower, plotting, jets
import argparse
import datetime
import os
import pathlib
import numpy as np
import pandas as pd

_DEFAULT_SCHEMES = ["ysu", "mynn", "acm2"]
_DEFAULT_START_TIME = 4
_DEFAULT_END_TIME = 16
_RESTRICT_BOOMS = list(range(4, 11))  # booms to include in tower profile plots (4-10 inclusive)

def event_to_case(event: str) -> str:
    if event == "20131210":
        return "case1"
    if event == "20140125":
        return "case2"
    else:
        return event

class Results:
    def __init__(self, mesonet_obs, tower_obs, run_outputs: list[load_results.RunOutput]):
        self.mesonet = {"obs": mesonet_obs}
        self.tower = {"obs": tower_obs}
        for output in run_outputs:
            self.mesonet[output.scheme] = transform_meso.get_mesonet_model(output) if mesonet_obs is not None else None
            self.tower[output.scheme] = transform_tower.get_tower_model(output) if tower_obs is not None else None

    @staticmethod
    def from_event(event: str, schemes: list[str]=_DEFAULT_SCHEMES, need_mesonet: bool=True, need_tower: bool=True):
        mesonet_obs = transform_meso.get_mesonet_observations(load_observations.load_mesonet_data(event=event)) if need_mesonet else None
        tower_obs = load_observations.load_tower_data(event=event, keep_flagged=True) if need_tower else None

        run_outputs = [load_results.load_run(event, scheme) for scheme in schemes]
        return Results(mesonet_obs, tower_obs, run_outputs)

r"""
\begin{frame}{Jet wind profile characteristics: definitions}
	\begin{itemize}
		\item Start time: timestamp of first time window at which jet criteria are satisfied
		\item Duration: length of time period during which jet criteria are satisfied
		\item Jet height: mean height of nose (boom height where peak 10-minute mean wind speed observed) throughout event duration
		\item Jet average speed: mean nose speed throughout event duration
		\item Jet max speed: maximum 10-minute window mean nose speed observation
	\end{itemize} % TODO: if model results do not satisfy original identification criteria, consider relaxing them [at least for this characterization; if relaxing the original identification criteria need to update identification stats], just make sure to apply consistently between obs and model
\end{frame}
"""

def tower_profile_plots(results: Results, start_time: str, end_time: str, interpolate: bool, output_dir: pathlib.Path, case: str):
    min_ws = np.inf
    max_ws = -np.inf
    min_theta = np.inf
    max_theta = -np.inf
    min_vpt = np.inf
    max_vpt = -np.inf
    for scheme in results.tower.keys():
        candidate_min_ws = results.tower[scheme].profiles["ws"].min().min()
        min_ws = min(min_ws, candidate_min_ws)
        candidate_max_ws = results.tower[scheme].profiles["ws"].max().max()
        max_ws = max(max_ws, candidate_max_ws)
        candidate_min_theta = results.tower[scheme].profiles["theta"].min().min()
        min_theta = min(min_theta, candidate_min_theta)
        candidate_max_theta = results.tower[scheme].profiles["theta"].max().max()
        max_theta = max(max_theta, candidate_max_theta)
        candidate_min_vpt = results.tower[scheme].profiles["vpt"].min().min()
        min_vpt = min(min_vpt, candidate_min_vpt)
        candidate_max_vpt = results.tower[scheme].profiles["vpt"].max().max()
        max_vpt = max(max_vpt, candidate_max_vpt)
    for scheme in results.tower.keys():
        plotting.time_profile(results.tower[scheme], "ws", start_time, end_time, interpolate=interpolate, vmin=min_ws, vmax=max_ws, saveto=output_dir / f"{case}_tower_ws_{scheme}.pdf", booms=_RESTRICT_BOOMS)
        plotting.time_profile(results.tower[scheme], "theta", start_time, end_time, interpolate=interpolate, vmin=min_theta, vmax=max_theta, saveto=output_dir / f"{case}_tower_theta_{scheme}.pdf", booms=_RESTRICT_BOOMS)
        plotting.time_profile(results.tower[scheme], "vpt", start_time, end_time, interpolate=interpolate, vmin=min_vpt, vmax=max_vpt, saveto=output_dir / f"{case}_tower_vpt_{scheme}.pdf", booms=_RESTRICT_BOOMS)

_JET_ROWS = {"start": "Start time (UTC)",  # deltas in min
             "duration": "Duration (min)",
             "height": "Height (m)",
             "avg_speed": "Avg speed (m/s)",
             "max_speed": "Max speed (m/s)",
             "inversion": "Inversion strength (K)"}

def _jet_value(stats: jets.JetStats, key: str):
    # Table value of one characteristic: start as HH:MM, duration in minutes, the rest as is
    value = getattr(stats, key)
    if key == "start":
        return value.strftime("%H:%M") if pd.notna(value) else np.nan
    if key == "duration":
        return value / pd.Timedelta("1min") if pd.notna(value) else np.nan
    return value

def _jet_delta(model: jets.JetStats, obs: jets.JetStats, key: str):
    # model - obs, with start time differences in minutes
    if key in ("start", "duration"):
        delta = getattr(model, key) - getattr(obs, key)
        return delta / pd.Timedelta("1min") if pd.notna(delta) else np.nan
    return getattr(model, key) - getattr(obs, key)

def tower_jet_stats(results: Results, start_time: str, end_time: str, output_dir: pathlib.Path, case: str):
    stats = {source: jets.identify_llj(tower, start_time, end_time, booms=_RESTRICT_BOOMS)
             for source, tower in results.tower.items()}
    obs = stats["obs"]
    columns = {("", "Observed"): {key: _jet_value(obs, key) for key in _JET_ROWS}}
    for scheme, model in stats.items():
        if scheme == "obs":
            continue
        columns[(scheme.upper(), "Model")] = {key: _jet_value(model, key) for key in _JET_ROWS}
        columns[(scheme.upper(), "Delta")] = {key: _jet_delta(model, obs, key) for key in _JET_ROWS}
    table = pd.DataFrame(columns).rename(index=_JET_ROWS)
    table.columns.names = [None, "Variable"]
    table = table.map(lambda x: round(x, 2) if isinstance(x, float) else x)
    table.to_csv(output_dir / f"{case}_tower_jet_stats.csv", na_rep="--")

def mesonet_map_plots(results: Results, start_time: str, end_time: str, output_dir: pathlib.Path, case: str):
    pass

def mesonet_stats(results: Results, start_time: str, end_time: str, output_dir: pathlib.Path, case: str):
    pass

def parse():
    parser = argparse.ArgumentParser(description="Analyze model results and observations for a given event, generating plots and output tables.")
    parser.add_argument("event", type=str, help="Event tag (e.g. '20131210')")
    parser.add_argument("type", type=str, choices=["profiles", "maps", "jet", "stats", "all"], nargs="?",default="all", help=f"Type of analysis to perform (default: 'all')")
    parser.add_argument("--schemes", "-s", type=str, nargs="+", default=_DEFAULT_SCHEMES, help=f"List of schemes to analyze (default: {_DEFAULT_SCHEMES})")
    parser.add_argument("--start-time", type=int, default=_DEFAULT_START_TIME, help="Start time for analysis (Z time, integer hour; default: 6)")
    parser.add_argument("--end-time", type=int, default=_DEFAULT_END_TIME, help="End time for analysis (Z time, integer hour; default: 14)")
    parser.add_argument("--no-interpolate", action="store_true", help="Do not interpolate tower profiles in time for plots (default: interpolate)")
    parser.add_argument("--output-dir", "-o", type=str, default="./analysis", help="Directory to save output plots and tables (default: './analysis')")
    args = parser.parse_args()
    return args

def convert_z_time_to_str(event: str, z_time: int) -> str:
    event_date = datetime.datetime.strptime(event, "%Y%m%d")
    if z_time > 18:
        event_date -= datetime.timedelta(days=1)
    event_datetime = event_date + datetime.timedelta(hours=z_time)
    return event_datetime.strftime("%Y-%m-%d %H:%M:%S")

def main():
    args = parse()
    print("Loading results...")
    results = Results.from_event(args.event, args.schemes, need_mesonet=args.type in ["maps", "stats", "all"], need_tower=args.type in ["profiles", "jet", "all"])
    start_time = convert_z_time_to_str(args.event, args.start_time)
    end_time = convert_z_time_to_str(args.event, args.end_time)
    interpolate = not args.no_interpolate
    output_dir = pathlib.Path(args.output_dir) / args.event
    case = event_to_case(args.event)
    os.makedirs(output_dir, exist_ok=True)
    if args.type in ["profiles", "all"]:
        print("Generating tower profile plots...")
        tower_profile_plots(results, start_time, end_time, interpolate, output_dir, case)
    if args.type in ["jet", "all"]:
        print("Generating tower jet stats...")
        tower_jet_stats(results, start_time, end_time, output_dir, case)
    if args.type in ["maps", "all"]:
        print("Generating mesonet map plots...")
        mesonet_map_plots(results, start_time, end_time, output_dir, case)
    if args.type in ["stats", "all"]:
        print("Generating mesonet stats...")
        mesonet_stats(results, start_time, end_time, output_dir, case)
    print("Complete!")

if __name__ == "__main__":
    main()