import os, sys, pandas as pd
os.makedirs("fig", exist_ok=True)
pd.read_excel(sys.argv[1]).to_pickle("raw.pkl")
