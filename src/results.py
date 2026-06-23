import numpy as np
import pandas as pd
from great_tables import GT, loc
from analysis import bank_results,market_results
from dcm_model import scale, s_in_bank,s_out_bank,s_out_vc,s_in_ppd

results_data={
    "Group": ["Size","Size","Size", "Size", "Concentration", "Structure", "Distribution",
              "Concentration", "Concentration"],
    "Metric":[r"number lenders",r"number borrowers",r"$\|B\|_F$ ($B)", r"$\sigma_1$ ($B)", r"$\sigma_1 / \|B\|_F$", r"Density", r"CV of edge weights", r"Median HHI (lenders)", r"Median HHI (borrowers)",],
    "Bank": [f"{len(s_out_bank)}",f"{len(s_in_bank)}",f"{np.mean(bank_results['frob']) / scale:.3f}({np.std(bank_results['frob']) / scale:.3f})",
               f"{np.mean(bank_results['sigma_1']) / scale:.3f}({np.std(bank_results['sigma_1']) / scale:.3f})",
               f"{np.mean(bank_results['sigma_1']) / np.mean(bank_results['frob']):.3f}", f"{np.mean(bank_results['density']):.3f}",
               f"{np.mean(bank_results['cv']):.3f}({np.std(bank_results['cv']):.3f})",
               f"{np.mean(bank_results['hhi_per_surplus']):.3f}", f"{np.mean(bank_results['hhi_per_deficit']):.3f}"],
    "Market": [f"{len(s_in_ppd)}",f"{len(s_out_vc)}",f"{np.mean(market_results['frob']) / scale:.3f}({np.std(market_results['frob']) / scale:.3f})",
               f"{np.mean(market_results['sigma_1']) / scale:.3f}({np.std(market_results['sigma_1']) / scale:.3f})",
               f"{np.mean(market_results['sigma_1']) / np.mean(market_results['frob']):.3f}", f"{np.mean(market_results['density']):.3f}",
               f"{np.mean(market_results['cv']):.3f}({np.std(market_results['cv']):.3f})",
               f"{np.mean(market_results['hhi_per_am']):.3f}", f"{np.mean(market_results['hhi_per_vc']):.3f}"],

}
df_results=pd.DataFrame(results_data)

gt_table = (GT(df_results,rowname_col="Metric", groupname_col="Group")
    .tab_header(
        title="Spectral Statistics of Reconstructed Bilateral Networks",
        subtitle="Mean (std) across 100 sampled networks from F-DCM ensemble"
        )
    .cols_label(**{"Bank": "Bank", "Market": "Market"}
                )
    .cols_align(align="right", columns=["Bank", "Market"]
                )
    .tab_source_note(
        source_note="Bank: FFIEC Call Reports Q4 2022 (US repo market). "
                    "Market: Public Plans Database (US public pension PE allocations) "
                    "and Crunchbase (top 64 US VCs, cumulative funds raised 2012-2022)."
        )
)
print(gt_table.as_latex())
