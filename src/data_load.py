import pandas as pd
# Market
vc_data=pd.read_csv("/Users/tomsailer/PycharmProjects/BT/data/raw/VC_list_money_raised.csv")
s_out_vc_raw=vc_data["money_raised"].values
ppd_data=pd.read_csv("/Users/tomsailer/PycharmProjects/BT/data/raw/ppd_data_latest.csv")
fiscal_year=ppd_data["fy"]
target_year=2022
pe_alloc=ppd_data["PETotal_Actl"]
net_market_assets=ppd_data["MktAssets_net"]
ppd_data["pe_investment_per_plan"]=pe_alloc * net_market_assets*1000
ppd_data_target=ppd_data[fiscal_year==target_year]
data_lean=ppd_data_target[["fy","PETotal_Actl","MktAssets_net","pe_investment_per_plan","PlanName"]]
data_lean_pensions=data_lean.dropna(subset=["pe_investment_per_plan"])
data_lean_pensions=data_lean_pensions[data_lean_pensions["pe_investment_per_plan"]>0]

print(f"data_lean_pensions:{len(data_lean_pensions)}")
print(f"data_lean_pensions: ${data_lean_pensions['pe_investment_per_plan'].sum()/1e9:.1f}B")
pension_sorted=data_lean_pensions.sort_values(by="pe_investment_per_plan",ascending=False).head(64)
print(f"pension_sorted: ${pension_sorted['pe_investment_per_plan'].sum()/1e9:.1f}B")
s_in_ppd=pension_sorted["pe_investment_per_plan"].values
print(f"vc_data: ${vc_data['money_raised'].sum()/1e9:.1f}B")

#Banks
import numpy as np
from pathlib import Path

# Loading data with sanity checks
bulk_dir = Path("/Users/tomsailer/PycharmProjects/BT/data/raw/FFIEC CDR Call Bulk All Schedules 12312022")
assert bulk_dir.exists(), f" Folder not found: {bulk_dir}"
print(f"Folder found: {bulk_dir.name}")

def load_schedule(filepath):
    return pd.read_csv(filepath, sep='\t', skiprows=[1],
                       encoding='latin-1', low_memory=False)

rc = load_schedule(bulk_dir / 'FFIEC CDR Call Schedule RC 12312022.txt')
print(f" Loaded RC: {rc.shape}")

# Per bank repo positions
def safe_get(df, code):
    if code in df.columns:
        return pd.to_numeric(df[code], errors='coerce').fillna(0)
    return pd.Series(0, index=df.index)

banks = pd.DataFrame({'IDRSSD': rc['IDRSSD'].unique()})
repo_codes = ['RCFDB989', 'RCONB989', 'RCFDB995', 'RCONB995']
available_codes = [c for c in repo_codes if c in rc.columns]
print(f"Available repo codes: {available_codes}")
banks = banks.merge(rc[['IDRSSD'] + available_codes], on='IDRSSD', how='left')

#Get banks net position
banks['ib_assets'] = (
    safe_get(banks, 'RCFDB989') + safe_get(banks, 'RCONB989')
)
banks['ib_liabilities'] = (
    safe_get(banks, 'RCFDB995') + safe_get(banks, 'RCONB995')
)
banks['net_position'] = banks['ib_assets'] - banks['ib_liabilities']

# Chekcs
print(f"Banks with reverse repos: {(banks['ib_assets'] > 0).sum()}")
print(f"Banks with repos: {(banks['ib_liabilities'] > 0).sum()}")
print(f"Banks with both: {((banks['ib_assets'] > 0) & (banks['ib_liabilities'] > 0)).sum()}")
print(f"Total reverse repos: ${banks['ib_assets'].sum() * 1000 / 1e9:.1f}B")
print(f"Total repos: ${banks['ib_liabilities'].sum() * 1000 / 1e9:.1f}B")
print(f"Asymmetry ratio: {banks['ib_liabilities'].sum() / banks['ib_assets'].sum():.3f}")


threshold = 1000
meaningful = banks[
    (banks['ib_assets'] + banks['ib_liabilities']) > threshold
]
print(f"\nBanks with > ${threshold/1000:.0f}M total repo activity: {len(meaningful)}")

#Splitting into net lender and net borrower
surplus_pool = meaningful[meaningful['net_position'] > 0].copy()
deficit_pool = meaningful[meaningful['net_position'] < 0].copy()

print(f"Surplus banks (net cash providers via reverse repo): {len(surplus_pool)}")
print(f"Deficit banks (net cash consumers via repo): {len(deficit_pool)}")

# Same n as in market
n_target = 64
n_skip_surplus = 4  #adjustable so someone acn skip as many as they want

surplus_sorted = surplus_pool.sort_values(by='net_position', ascending=False).reset_index(drop=True)
surplus_top = surplus_sorted.iloc[n_skip_surplus:n_skip_surplus + n_target].reset_index(drop=True)

n_deficit = min(n_target, len(deficit_pool))
deficit_top = deficit_pool.nsmallest(n_deficit, 'net_position').reset_index(drop=True)

print(f"Surplus banks taken: {len(surplus_top)} (skipped top {n_skip_surplus} from pool of {len(surplus_pool)})")
print(f"Deficit banks taken: {len(deficit_top)} (top by absolute deficit from pool of {len(deficit_pool)})")

print(f"\nSurplus total: ${surplus_top['net_position'].sum() * 1000 / 1e9:.1f}B")
print(f"Surplus range: ${surplus_top['net_position'].min() * 1000 / 1e6:.1f}M to ${surplus_top['net_position'].max() * 1000 / 1e9:.1f}B")
print(f"Deficit total (abs): ${abs(deficit_top['net_position'].sum()) * 1000 / 1e9:.1f}B")
print(f"Deficit range (abs): ${abs(deficit_top['net_position'].max()) * 1000 / 1e6:.0f}M to ${abs(deficit_top['net_position'].min()) * 1000 / 1e9:.1f}B")

#Final F-DCM vectors
s_out_bank = surplus_top['net_position'].values * 1000
s_in_bank = np.abs(deficit_top['net_position'].values) * 1000

print(f"\ns_out_bank: shape={s_out_bank.shape}, total=${s_out_bank.sum()/1e9:.1f}B")
print(f"s_in_bank:  shape={s_in_bank.shape}, total=${s_in_bank.sum()/1e9:.1f}B")
print(f"Ratio s_in/s_out: {s_in_bank.sum() / s_out_bank.sum():.3f}")