"""Section 27. Map check and target coordinates in DMS

Part of the Tarkwa one-class and positive-unlabelled workflow. Run through tarkwa_mpm.run(), which executes the sections
in order in one shared namespace, exactly as the cells of the original notebook were run.
"""

mc = pd.DataFrame(MAP_LOG).drop_duplicates("Figure", keep="last").reset_index(drop=True)
display(mc)
print(f"{int((mc['Maps with furniture'] > 0).sum())} figures contain maps, {int(mc['Maps with furniture'].sum())} map panels in total")

t14p = OUT / "tables" / "T14_exploration_targets.csv"
t14 = pd.read_csv(t14p)
if {"Latitude", "Longitude"} <= set(t14.columns):
    t14["Latitude (DMS)"] = [_dms(v, "lat", 1) for v in t14["Latitude"]]
    t14["Longitude (DMS)"] = [_dms(v, "lon", 1) for v in t14["Longitude"]]
    t14.to_csv(t14p, index=False)
    display(t14[["Target", "Tier", "Status", "Latitude (DMS)", "Longitude (DMS)"]])
