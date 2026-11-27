import pathlib
import matplotlib.pyplot as plt
import cartopy
import structs
import numpy as np
from ttu_tower import constants as tower_constants

def time_profile(tower_data: structs.TowerData, variable: str, start_time: str|None=None, end_time: str|None=None,
                 interpolate: bool=False, booms: list[int]=tower_constants.BOOMS, vmin: float|None=None, vmax: float|None=None,
                 saveto: pathlib.Path|str|None=None, title: bool=False):
    # Plot the tower profile of a variable (e.g. ws, theta) in a heat-map format over time, between start_time and end_time
    # interpolate: fill each boom's interior gaps linearly in time (leading and trailing gaps stay empty)
    df_full = tower_data.profiles[variable]
    if interpolate:
        df_full = df_full.interpolate(method="time", limit_area="inside")
    # if (start_time is not None) or (end_time is not None) and not ((start_time is not None) and (end_time is not None)):
    #     raise Exception("Both start and end time must be specified, or neither.")
    df = df_full[(df_full.index >= start_time) & (df_full.index <= end_time)] if start_time is not None else df_full
    fig, ax = plt.subplots(figsize=(8, 4))
    c = ax.pcolormesh(df.index, booms, df[booms].T, shading="auto", cmap="viridis", vmin=vmin, vmax=vmax)
    ax.set_yticks(booms)
    ax.set_yticklabels([str(tower_constants.HEIGHTS[int(b)]) for b in booms])
    if title:
        ax.set_title(f"Tower Profile ({tower_data.source}) of {variable}" + (f" from {start_time} to {end_time}" if start_time is not None else ""))
    ax.set_xlabel("Time")
    ax.set_ylabel("Height (m)")
    fig.colorbar(c, ax=ax, label=structs.TOWER_UNITS.get(variable, ""))
    if saveto:
        plt.savefig(saveto, bbox_inches="tight", dpi=300)
    else:
        plt.show()
    return
