# Market
import numpy as np
from scipy.optimize import brentq
from data_load import s_out_vc_raw
from data_load import s_in_ppd
scale=1e9
s_out_vc_scaled=s_out_vc_raw/scale
s_in_ppd_scaled=s_in_ppd/scale
s_out_vc=s_out_vc_scaled*(s_in_ppd_scaled.sum()/s_out_vc_scaled.sum())
s_in_ppd_use=s_in_ppd_scaled
#Define fdcm function
def fdcm(s_out_vc,s_in_ppd,target_density):
    n_in=len(s_in_ppd)
    n_out=len(s_out_vc)
    links_target=target_density*n_in*n_out

    def density_equat(z):
        X=np.outer(s_out_vc,s_in_ppd)
        node_prob=(z*X)/(1+z*X)
        return node_prob.sum()-links_target

    z_star=brentq(density_equat,1e-25, 1e15)
    X=np.outer(s_out_vc,s_in_ppd)
    node_prob=(z_star*X)/(1+z_star*X)
    expected_weighted_matrix=X/s_in_ppd.sum()

    with np.errstate(divide='ignore', invalid='ignore'):
        conditional_weighted_matrix=np.where(node_prob>0,expected_weighted_matrix/node_prob,0)
    return node_prob, conditional_weighted_matrix, z_star
node_prob, conditional_weighted_matrix,z=fdcm(s_out_vc,s_in_ppd_use,target_density=0.15)
weighted_matrix_expected=node_prob*conditional_weighted_matrix
weighted_matrix_expected_usd = weighted_matrix_expected * scale
# Checks
print(f"Row sum check: {np.allclose(weighted_matrix_expected.sum(axis=1), s_out_vc, rtol=0.01)}")
print(f"Col sum check: {np.allclose(weighted_matrix_expected.sum(axis=0), s_in_ppd_use, rtol=0.01)}")
print(f"Avg p_ij: {node_prob.mean():.4f} (target: 0.10)")
print(f"Sum P: {node_prob.sum():.1f} (target: {0.1 * len(s_in_ppd_use) * len(s_out_vc):.1f})")
print(f"z_star: {z:.4e}")
print(f"Total reconstructed exposure: ${weighted_matrix_expected_usd.sum()/1e9:.1f}B")

#Bank
from data_load import s_in_bank, s_out_bank

s_out_b = s_out_bank / scale
s_in_b = s_in_bank / scale
s_in_b_balanced = s_in_b * (s_out_b.sum() / s_in_b.sum())

print(f"After balancing: s_out total = {s_out_b.sum():.1f}, s_in total = {s_in_b_balanced.sum():.1f}")

# Running fdcm
node_prob_b, cond_W_b, z_b = fdcm(s_out_b, s_in_b_balanced, target_density=0.05)

print(f"Bank z_star: {z_b:.4e}")
print(f"Bank avg p_ij: {node_prob_b.mean():.4f} (target: 0.05)")
print(f"Bank sum P: {node_prob_b.sum():.1f} (target: {0.05 * len(s_in_b_balanced) * len(s_out_b):.1f})")
