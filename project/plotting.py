import pathlib
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import matplotlib.colors as mcolors
import matplotlib.patheffects as patheffects
from matplotlib.ticker import MaxNLocator
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import structs
import numpy as np
import pandas as pd
from ttu_tower import constants as tower_constants

KNOTS = 1.943844  # kt per m/s, for barbs
_GEO = ccrs.PlateCarree()
_LEVELS = 21  # color levels between vmin and vmax
_BORDERS = {"states": (cfeature.STATES.with_scale("50m"), dict(linewidth=0.8, edgecolor="0.25")),
            "counties": (cfeature.NaturalEarthFeature("cultural", "admin_2_counties", "10m", facecolor="none"),
                         dict(linewidth=0.3, edgecolor="0.55"))}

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


# ---------------------------------------------------------------------------------------------------------------
# Mesonet maps: values interpolated between stations (Delaunay, within their hull) with the stations on top
# ---------------------------------------------------------------------------------------------------------------

def _map_axes(stations: pd.DataFrame, borders):
    proj = ccrs.LambertConformal(central_longitude=stations.longitude.mean(), central_latitude=stations.latitude.mean())
    fig = plt.figure(figsize=(5.5, 4.5), layout="constrained")
    ax = fig.add_subplot(projection=proj)
    pad = 0.2  # room for edge stations' barbs
    ax.set_extent([stations.longitude.min() - pad, stations.longitude.max() + pad,
                   stations.latitude.min() - pad, stations.latitude.max() + pad], crs=_GEO)
    for border in borders:
        feature, style = _BORDERS[border]
        ax.add_feature(feature, zorder=2, **style)
    gl = ax.gridlines(draw_labels=True, linewidth=0.4, color="0.7", linestyle=":", x_inline=False, y_inline=False,
                      rotate_labels=False)
    gl.top_labels = gl.right_labels = False
    return fig, ax


def _color_scale(fig, ax, label: str, cmap: str, vmin: float, vmax: float):
    levels = np.linspace(vmin, vmax, _LEVELS)
    norm = mcolors.BoundaryNorm(levels, plt.get_cmap(cmap).N, extend="both")
    fig.colorbar(plt.cm.ScalarMappable(norm, cmap), ax=ax, label=label, shrink=0.8, ticks=MaxNLocator(6))
    return levels, norm


def _draw(ax, stations: pd.DataFrame, values: pd.Series, cmap: str, levels, norm, wind=None) -> list:
    # Filled contours of values and colored station points (barbs from wind = (u, v) in m/s instead, if given)
    values = values.dropna()
    lon, lat = stations.longitude[values.index], stations.latitude[values.index]
    artists = []
    if len(values) >= 3:
        xy = ax.projection.transform_points(_GEO, lon.to_numpy(), lat.to_numpy())
        artists.append(ax.tricontourf(xy[:, 0], xy[:, 1], values, levels=levels, cmap=cmap, norm=norm, extend="both"))
    if wind is None:
        artists.append(ax.scatter(lon, lat, c=values, cmap=cmap, norm=norm, s=35, edgecolors="k", linewidths=0.6,
                                  transform=_GEO, zorder=3))
    else:
        u, v = (w.reindex(values.index) * KNOTS for w in wind)
        artists.append(ax.barbs(lon, lat, u, v, length=5.5, linewidth=0.8, transform=_GEO, zorder=3,
                                path_effects=[patheffects.withStroke(linewidth=2, foreground="w")]))
    return artists


def _save(fig, saveto):
    if saveto:
        fig.savefig(saveto, dpi=300)
        plt.close(fig)
    else:
        plt.show()


def station_map(values: pd.Series, stations: pd.DataFrame, label: str, cmap: str, vmin: float, vmax: float,
                wind: tuple[pd.Series, pd.Series] | None = None, title: str | None = None,
                saveto: pathlib.Path | str | None = None, borders=("states", "counties")):
    # One value per station (e.g. a time slot, or an error statistic), with barbs from wind = (u, v) if given
    # borders: any of "states", "counties"
    fig, ax = _map_axes(stations, borders)
    levels, norm = _color_scale(fig, ax, label, cmap, vmin, vmax)
    _draw(ax, stations, values, cmap, levels, norm, wind)
    ax.set_title(title)
    _save(fig, saveto)


def mesonet_map(points: structs.MesonetPoints, variable: str, time, barbs: bool = False, title: str | None = None,
                **kwargs):
    # One time slot of a variable; kwargs as station_map's
    time = pd.Timestamp(time)
    wind = (points["u"].loc[time], points["v"].loc[time]) if barbs else None
    station_map(points[variable].loc[time], points.stations, wind=wind,
                title=f"{title + '  ' if title else ''}{time:%H:%M} UTC", **kwargs)


def mesonet_animation(points: structs.MesonetPoints, variable: str, times: pd.DatetimeIndex, label: str, cmap: str,
                      vmin: float, vmax: float, barbs: bool = False, title: str = "",
                      saveto: pathlib.Path | str = "animation.gif", fps: int = 4, dpi: int = 150,
                      borders=("states", "counties")):
    # GIF of a variable over times, one frame per time
    fig, ax = _map_axes(points.stations, borders)
    levels, norm = _color_scale(fig, ax, label, cmap, vmin, vmax)
    artists = []

    def frame(time):
        for artist in artists:
            artist.remove()
        wind = (points["u"].loc[time], points["v"].loc[time]) if barbs else None
        artists[:] = _draw(ax, points.stations, points[variable].loc[time], cmap, levels, norm, wind)
        ax.set_title(f"{title}  {time:%H:%M} UTC")

    animation.FuncAnimation(fig, frame, frames=times).save(saveto, writer=animation.PillowWriter(fps=fps), dpi=dpi)
    plt.close(fig)


# Label offset (points) and alignment of the stations whose default label (upper right) collides with a neighbor's
_LABEL_NUDGE = {"REESE": ((-5, 3), "right"), "PALOD": ((0, 6), "center"), "QUITA": ((4, -9), "left")}


def station_locations_map(stations: pd.DataFrame, tower: tuple[float, float] | None = None,
                          title: str | None = "West Texas Mesonet stations", saveto: pathlib.Path | str | None = None,
                          borders=("states", "counties")):
    fig, ax = _map_axes(stations, borders)
    fig.set_size_inches(8, 6)
    halo = [patheffects.withStroke(linewidth=2.5, foreground="w")]
    geo = _GEO._as_mpl_transform(ax)
    ax.scatter(stations.longitude, stations.latitude, s=14, color="#2a5d9f", edgecolors="w", linewidths=0.6,
               transform=_GEO, zorder=3)
    for prefix, s in stations.iterrows():
        xytext, ha = _LABEL_NUDGE.get(prefix, ((4, 2), "left"))
        ax.annotate(prefix, (s.longitude, s.latitude), xycoords=geo, xytext=xytext, textcoords="offset points",
                    ha=ha, fontsize=8, color="0.15", path_effects=halo, zorder=4)
    if tower is not None:
        lat, lon = tower
        ax.scatter([lon], [lat], marker="*", s=170, facecolors="none", edgecolors="#c23b22", linewidths=1.2,
                   transform=_GEO, zorder=5)
        ax.annotate("TOWER", (lon, lat), xycoords=geo, xytext=(5, -9), textcoords="offset points", fontsize=8,
                    fontweight="bold", color="#c23b22", path_effects=halo, zorder=5)
    ax.set_title(title, fontsize=10)
    _save(fig, saveto)


if __name__ == "__main__":
    import prepare_runs
    import transform_meso
    _, _, tower_lat, tower_lon = prepare_runs.TOWER
    saveto = pathlib.Path(__file__).parent / "images" / "station_locations.png"
    station_locations_map(transform_meso.station_table(), tower=(tower_lat, tower_lon), saveto=saveto)
    print(saveto)
