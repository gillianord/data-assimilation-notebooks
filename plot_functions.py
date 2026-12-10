#!/usr/bin/env python
# coding: utf-8

# In[ ]:

def haversine(lon1, lat1, lon2, lat2):
    """
    The shortest distance between two points on a sphere, calculated from their latitudes and longitudes.
    """
    import numpy as np
    
    R = 6371.0
    lon1, lat1, lon2, lat2 = map(np.radians, [lon1, lat1, lon2, lat2])
    dlon = lon2 - lon1
    dlat = lat2 - lat1

    a = (
        np.sin(dlat/2)**2
        + np.cos(lat1)
        * np.cos(lat2)
        * np.sin(dlon/2)**2
    )

    c = 2 * np.arctan2(
        np.sqrt(a),
        np.sqrt(1-a)
    )
    return R * c


def plot_observed_vs_era5(ds, gebco, obs_lon, obs_lat):
    """
    Figure finds the nearest ERA5 gridpoint to the observed data
    and plots a map and heatmap of the ERA5 wind speed for the last ERA5 timestamp
    """
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs
    from matplotlib.patches import Rectangle
    from matplotlib.colors import TwoSlopeNorm
    import cmocean
    import warnings
    warnings.filterwarnings('ignore')

    # Find nearest ERA5 point
    point = ds.sel(
        longitude=obs_lon,
        latitude=obs_lat,
        method="nearest"
    )

    era_lon = float(point.longitude)
    era_lat = float(point.latitude)

    # Grid spacing
    lon = ds.longitude.values
    lat = ds.latitude.values

    dlon = np.abs(np.diff(lon)).mean()
    dlat = np.abs(np.diff(lat)).mean()

    # Cell extent
    cell_lon_min = era_lon - dlon / 2
    cell_lat_min = era_lat - dlat / 2

    # Distance between station and ERA5 gridpoint
    distance_km = haversine(obs_lon, obs_lat, era_lon, era_lat)

    # ERA5 WS field
    ws_last = np.sqrt(ds.u10.isel(valid_time=-1)**2 + ds.v10.isel(valid_time=-1)**2)
    timestamp = pd.to_datetime(ds.valid_time.isel(valid_time=-1).values)

    # Domain extent
    lon_min = float(ds.longitude.min())
    lon_max = float(ds.longitude.max())

    lat_min = float(ds.latitude.min())
    lat_max = float(ds.latitude.max())

    pad_lon = 0.05 * (lon_max - lon_min)
    pad_lat = 0.05 * (lat_max - lat_min)

    extent = [
        lon_min - pad_lon,
        lon_max + pad_lon,
        lat_min - pad_lat,
        lat_max + pad_lat
    ]

    # Crop GEBCO
    gebco_sub = gebco.sel(
        lon=slice(extent[0], extent[1]),
        lat=slice(extent[2], extent[3])
    )

    elevation = gebco_sub["elevation"]

    # Grid point coordinates
    lon2d, lat2d = np.meshgrid(
        ds.longitude.values,
        ds.latitude.values
    )

    # Figure
    fig = plt.figure(figsize=(16, 8), constrained_layout=True)

    # LEFT PANEL
    ax1 = fig.add_subplot(1, 2, 1, projection=ccrs.PlateCarree())
    ax1.set_extent(extent)

    norm = TwoSlopeNorm(
        vmin=np.nanpercentile(elevation.values, 1),
        vcenter=0,
        vmax=np.nanpercentile(elevation.values, 99)
    )

    topo = ax1.pcolormesh(
        gebco_sub.lon,
        gebco_sub.lat,
        elevation,
        cmap=cmocean.cm.topo,
        norm=norm,
        shading="auto",
        transform=ccrs.PlateCarree()
    )

    # Bathymetry contours
    ax1.contour(
        gebco_sub.lon,
        gebco_sub.lat,
        elevation,
        levels=[-2000, -1000, -500, -200, -100, -50],
        colors="navy",
        linewidths=0.5,
        alpha=0.5,
        transform=ccrs.PlateCarree()
    )

    # Topographic contours
    ax1.contour(
        gebco_sub.lon,
        gebco_sub.lat,
        elevation,
        levels=[100, 500, 1000, 2000],
        colors="k",
        linewidths=0.5,
        alpha=0.4,
        transform=ccrs.PlateCarree()
    )

    gl = ax1.gridlines(draw_labels=True, lw=0.5, alpha=0.5)
    gl.top_labels = False
    gl.right_labels = False

    # ERA5 grid
    ax1.scatter(lon2d, lat2d, s=15, c='#F5CBF2', ec='k', lw=0.3,
        transform=ccrs.PlateCarree(), zorder=10)

    # Station
    ax1.scatter(obs_lon, obs_lat, marker='*', s=250, c='r', ec='k',
        transform=ccrs.PlateCarree(), zorder=20, label='Station')

    # ERA5 point
    ax1.scatter(era_lon, era_lat, s=50, c='#F5CBF2', ec='k',
        transform=ccrs.PlateCarree(), zorder=20, label='Selected ERA5')

    # Link
    ax1.plot(
        [obs_lon, era_lon],
        [obs_lat, era_lat],
        color='#F5CBF2',
        transform=ccrs.PlateCarree(),
        zorder=15
    )

    # Cell
    ax1.add_patch(
        Rectangle(
            (
                cell_lon_min,
                cell_lat_min
            ),
            dlon,
            dlat,
            fill=False,
            edgecolor='#F5CBF2',
            linewidth=3,
            transform=ccrs.PlateCarree(),
            zorder=25
        )
    )
    
    ax1.legend()

    cb1 = plt.colorbar(topo, ax=ax1, shrink=0.8)

    cb1.set_label("GEBCO elevation (m)")

    ax1.set_title(
        f"Topography & Bathymetry\n"
        f"Distance = {distance_km:.2f} km"
    )

    # RIGHT PANEL
    ax2 = fig.add_subplot(1, 2, 2, projection=ccrs.PlateCarree())
    ax2.set_extent(extent)

    pcm = ax2.pcolormesh(
        ds.longitude,
        ds.latitude,
        ws_last,
        shading='auto',
        cmap='PuRd',
        transform=ccrs.PlateCarree()
    )

    gl = ax2.gridlines(
        draw_labels=True,
        linewidth=0.5,
        alpha=0.5
    )

    gl.top_labels = False
    gl.right_labels = False

    ax2.scatter(lon2d, lat2d, s=15, c='#F5CBF2', ec='k', lw=0.3, 
                transform=ccrs.PlateCarree(), zorder=10)
    ax2.scatter(obs_lon, obs_lat, marker='*', s=150, c='r', ec='k', 
                transform=ccrs.PlateCarree(), zorder=20)
    ax2.scatter(era_lon, era_lat, s=50, c='#F5CBF2', ec='k', 
                transform=ccrs.PlateCarree(), zorder=20)
    ax2.add_patch(Rectangle((cell_lon_min, cell_lat_min), dlon, dlat, fill=False, ec='#F5CBF2', lw=3,
            transform=ccrs.PlateCarree(),
            zorder=20))
    
    cb2 = plt.colorbar(pcm, ax=ax2, shrink=0.8)
    cb2.set_label("Wind speed (m/s)")
    ax2.set_title(f"ERA5 Wind Speed\n" f"{timestamp:%Y-%m-%d %H:%M UTC}")

    plt.show()

    return fig, point

def plot_fitted_scatter(ax, x, y, xlabel, ylabel, title):
    import numpy as np
    from scipy.stats import gaussian_kde
    from scipy.stats import linregress
    from scipy.stats import gaussian_kde, linregress
    import matplotlib.pyplot as plt
    
    #fig, ax = plt.subplots(1, figsize=(7, 7))

    x = np.asarray(x)
    y = np.asarray(y)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    xy = np.vstack([x, y])
    z = gaussian_kde(xy)(xy)
    idx = z.argsort()
    x = x[idx]
    y = y[idx]
    z = z[idx]

    ax.scatter(x, y, c=z, s=2, cmap="plasma")
    slope, intercept, r, p, stderr = linregress(x, y)
    lim = [min(x.min(), y.min()), max(x.max(), y.max())]
    xx = np.linspace(lim[0]-5, lim[1]+5, 100)
    ax.plot(xx, slope * xx + intercept, "r", lw=2, label=f"y={slope:.2f}x+{intercept:.2f}")
    ax.plot(xx, xx, "--k", lw=1, label="1:1")
    rmse = np.sqrt(np.mean((y - x) ** 2))
    bias = np.mean(y - x)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(f"{title}\n" f"R²={r**2:.3f}  " f"RMSE={rmse:.2f}  " f"Bias={bias:.2f}")
    ax.grid(True)
    ax.margins(0)
    ax.set_xlim(lim[0], lim[1])
    ax.set_ylim(lim[0], lim[1])
    ax.legend()
    return ax #{"r2": r**2, "rmse": rmse, "bias": bias, "slope": slope, "intercept": intercept}

def monthly_hourly_climatology(ws0, u0, v0):
    import numpy as np
    import pandas as pd
    

    tmp = pd.DataFrame({
            "month": ws0.index.month,
            "hour": ws0.index.hour,
            "ws": ws0,
            "u": u0,
            "v": v0,
        }
    )

    grp = tmp.groupby(
        ["month", "hour"]
    ).mean()

    ws = grp["ws"].unstack()
    u = grp["u"].unstack()
    v = grp["v"].unstack()

    months = np.arange(1, 13)

    ws = ws.reindex(months)
    u = u.reindex(months)
    v = v.reindex(months)

    return ws, u, v

def plot_seasonal_diurnal_patterns(ws1, u1, v1, ws2, u2, v2, title1, title2):
    import numpy as np
    import matplotlib.pyplot as plt
    
    ws_obs, u_obs, v_obs = monthly_hourly_climatology(ws1, u1, v1)
    ws_era5, u_era5, v_era5 = monthly_hourly_climatology(ws2, u2, v2)
    vmax = np.nanmax([ws_obs.values.max(), ws_era5.values.max()])
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 7), constrained_layout=True)
    month_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    datasets = [(axes[0], ws_obs, u_obs, v_obs, title1), (axes[1], ws_era5, u_era5, v_era5, title2)]

    for ax, ws, u, v, title in datasets:

        im = ax.imshow(ws.values, origin="upper", aspect="auto", cmap="PuRd", vmin=0, vmax=vmax)

        x = np.arange(ws.shape[1])
        y = np.arange(ws.shape[0])
        X, Y = np.meshgrid(x, y)

        # normalize arrows so direction is emphasized
        mag = np.sqrt(u.values**2 + v.values**2)

        uq = u.values / np.where(mag == 0, 1, mag)
        vq = v.values / np.where(mag == 0, 1, mag)

        ax.quiver(X, Y, uq, vq, color="k", scale=25, width=0.003)

        ax.set_xticks(np.arange(24))
        ax.set_xticklabels(np.arange(24))

        ax.set_yticks(np.arange(12))
        ax.set_yticklabels(month_labels)

        ax.set_xlabel("Hour of Day")
        ax.set_ylabel("Month")

        ax.set_title(title)

    cbar = fig.colorbar(im, ax=axes, shrink=0.9)
    cbar.set_label("Mean Wind Speed (m/s)")
    fig.suptitle(f"Mean Wind Speed (m/s) {ws1.index[0].strftime("%Y/%m/%d")} - {ws1.index[-1].strftime("%Y/%m/%d")}")
    
def plot_roses(ws1, wd1, ws2, wd2, main_title, title1, title2, vel_bins):
    import numpy as np
    from windrose import WindroseAxes
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mtick
    import matplotlib.pyplot as plt
    
    fig = plt.figure(figsize=(10, 4), layout="constrained")
    
    ax = plt.subplot2grid((1, 2), (0, 0), colspan=1,projection='windrose')
    # Dummy axis gives curved ends to the windrose sectors
    rect = [0.1, 0.1, 0.8, 0.8]
    hist_ax = plt.Axes(fig,rect)
    hist_ax.bar(np.array([1]), np.array([1]))
    cm = plt.get_cmap('cool')
    
    ax.bar(wd1, ws1, normed=True, blowto=False, nsector=16, opening=1, bins=vel_bins, cmap=cm, edgecolor='white')
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax.set_xticklabels(['E','NE','N','NW','W','SW','S','SE'], fontsize=12)  
    ax.set_title(title1)
    
    legend = ax.set_legend(bbox_to_anchor=(-0.25, 0.5),loc='center', decimal_places=0)
    for text in legend.get_texts():
        text.set_fontsize(12)
    plt.subplots_adjust(left=0.05)  # Leave space on the left for the legend

    ax2 = plt.subplot2grid((1, 2), (0, 1), colspan=1,projection='windrose')
    hist_ax.bar(np.array([1]), np.array([1]))
    cm = plt.get_cmap('cool')
    ax2.bar(wd2, ws2, normed=True, blowto=False, nsector=16, opening=1, bins=vel_bins, cmap=cm, edgecolor='white')
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax2.set_xticklabels(['E','NE','N','NW','W','SW','S','SE'], fontsize=12) 
    ax2.set_title(title2)
    plt.suptitle(main_title)    

def plot_timeseries(datasets, title, cmap):
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors
    import numpy as np
    
    colors = iter(plt.get_cmap(cmap)(np.linspace(0, 1, len(datasets))))
    
    plt.figure(figsize=(12,3))
    for key in datasets.keys():
        c = next(colors)
        plt.plot(datasets[key], lw=0.7, c=c,label = key)
    plt.title(title)    
    plt.xlabel(title)    
    plt.margins(0)
    plt.grid()
    plt.legend()
    plt.show()