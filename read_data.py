#!/usr/bin/env python
# coding: utf-8

# In[ ]:

def load_observed_data(path, observed_data):
    """
    Loads observed data, gets rid of the nans.
    Constructs the u and v components from wind speed (ws) and (wd).
    """
    import pandas as pd
    import numpy as np
    from DMUV import wswd2uv
    import warnings
    warnings.filterwarnings('ignore')

    df = pd.read_excel(path+observed_data, header=0,index_col=0)
    df = df.replace(r'^\s*$', np.nan, regex=True)
    df = df.dropna()
    df["u"], df["v"] = wswd2uv(df["ws"], df["wd"])
    return df

def load_era5(folder):
    """
    Loads ERA5 data takes yearly netCDF data and concatenates them into one xarray dataset.
    """
    import xarray as xr
    import pathlib
    
    files = sorted(pathlib.Path(folder).glob("*.nc"))
    ds = xr.open_mfdataset(
        files,
        combine="by_coords",
        parallel=True
    )
    ds = ds.sel(valid_time=~ds.indexes["valid_time"].duplicated())
    return ds      

def build_era5_dataframe(point):
    """
    Creates a dataframe for a selected ERA5 point.
    Constructs the wind speed (ws) and direction (wd) from the u and v components
    """
    import pandas as pd
    from DMUV import uv2wswd

    u = point["u10"].values
    v = point["v10"].values
    ws, wd = uv2wswd(u, v)

    df_era5 = pd.DataFrame(
        {"u": u, "v": v, "ws": ws, "wd": wd},
        index=pd.to_datetime(point.valid_time.values)
    )
    return df_era5