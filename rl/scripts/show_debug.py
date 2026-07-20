import pandas as pd

dbg = pd.read_json("debug_ilcho.jsonl", lines=True)

print("Total eventos:", len(dbg))

print("\nExecution reasons:")
print(dbg["execution_reason"].value_counts())

print("\nHOF por motivo:")
print(dbg[dbg["hof"] == True]["execution_reason"].value_counts())

print("\nOutage por motivo:")
print(dbg[dbg["outage"] == True]["execution_reason"].value_counts())

print("\nNo candidate por UE:")
print(dbg[dbg["no_candidate"] == True]["agent"].value_counts())

print("\nDesired HO aceitos vs falhos:")
print(
    dbg[dbg["desired_handover"] == True]
    .groupby(["execution_reason", "accepted", "hof", "outage"])
    .size()
)
cols = [
    "time_idx",
    "agent",
    "action",
    "selected_target",
    "serving_before",
    "prepared_before",
    "prepared_after_action",
    "execution_reason",
    "d_target_m",
    "d_serving_m",
    "accepted",
    "failed_capacity_or_target",
    "hof",
    "outage",
    "no_candidate",
    "serving_after",
]

print(dbg[dbg["hof"] == True][cols].head(30))