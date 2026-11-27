import warnings
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

import structs

MIN_PEAK_SPEED = 7.5  # m/s
MIN_FALLOFF = 1.0  # m/s


@dataclass
class JetStats:
    start: pd.Timestamp  # start of the first slot satisfying the criteria
    duration: pd.Timedelta  # first satisfying slot start -> last satisfying slot end
    height: float  # mean nose height (m AGL) over the satisfying slots
    avg_speed: float  # mean nose speed (m/s) over the satisfying slots
    max_speed: float  # maximum nose speed (m/s)
    inversion: float  # mean theta(top boom) - theta(bottom boom) (K) over the satisfying slots
    slots: int  # number of satisfying slots

    def to_dict(self) -> dict:
        return asdict(self)


def nose_profile(tower_data: structs.TowerData, booms: list[int] | None = None, variable: str = "ws") -> pd.DataFrame:
    ws = tower_data[variable]
    ws = ws[booms] if booms is not None else ws
    values = ws.to_numpy(dtype=float)
    has_data = ~np.isnan(values).all(axis=1)

    peak_idx = np.zeros(len(values), dtype=int)
    peak_idx[has_data] = np.nanargmax(values[has_data], axis=1)
    peak = np.where(has_data, values[np.arange(len(values)), peak_idx], np.nan)

    # minimum speed above the nose (columns are in increasing height); NaN with nothing above it
    above = np.where(np.arange(values.shape[1]) > peak_idx[:, None], values, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN rows
        min_above = np.nanmin(above, axis=1)
    falloff = peak - min_above

    nose_boom = pd.Series(np.asarray(ws.columns)[peak_idx], index=ws.index).where(has_data)
    with np.errstate(invalid="ignore"):
        satisfied = (peak >= MIN_PEAK_SPEED) & (falloff >= MIN_FALLOFF)
    return pd.DataFrame({"nose_boom": nose_boom,
                         "height": nose_boom.map(structs.TOWER_HEIGHTS),
                         "speed": peak,
                         "falloff": falloff,
                         "satisfied": satisfied}, index=ws.index)


def identify_llj(tower_data: structs.TowerData, start_time=None, end_time=None, booms: list[int] | None = None,
                  variable: str = "ws") -> JetStats:
    nose = nose_profile(tower_data, booms, variable)
    if start_time is not None:
        nose = nose[nose.index >= pd.Timestamp(start_time)]
    if end_time is not None:
        nose = nose[nose.index < pd.Timestamp(end_time)]

    jet = nose["satisfied"]
    if not jet.any():
        return JetStats(start=pd.NaT, duration=pd.NaT, height=np.nan, avg_speed=np.nan, max_speed=np.nan,
                        inversion=np.nan, slots=0)

    times = nose.index[jet]
    theta = tower_data["theta"].loc[times]
    theta = theta[booms] if booms is not None else theta
    inversion = theta.iloc[:, -1] - theta.iloc[:, 0]
    speeds = nose.loc[jet, "speed"]
    return JetStats(start=times[0],
                    duration=times[-1] + structs.INTERVAL - times[0],
                    height=float(nose.loc[jet, "height"].mean()),
                    avg_speed=float(speeds.mean()),
                    max_speed=float(speeds.max()),
                    inversion=float(inversion.mean()),
                    slots=int(jet.sum()))
