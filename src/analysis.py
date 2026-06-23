#Market
import numpy as np
from dcm_model import conditional_weighted_matrix, node_prob, scale

def sample_network(node_prob, conditional_weighted_matrix, rng=None):
    if rng is None:
        rng = np.random.default_rng()
    A = rng.binomial(1, node_prob)
    W = A * conditional_weighted_matrix
    return W


# Sample many networks and average spectral statistics
n_samples = 1000
rng = np.random.default_rng(seed=42)

market_results = {'frob': [], 'sigma_1': [], 'hhi_per_am': [],
                'hhi_per_vc': [], 'cv': [], 'density': []}

for _ in range(n_samples):
    W_sample = sample_network(node_prob, conditional_weighted_matrix, rng)
    W_sample_usd = W_sample * scale

    # Frobenius
    market_results["frob"].append(np.sqrt((W_sample_usd ** 2).sum()))

    # Dominant singular value
    market_results["sigma_1"].append(np.linalg.svd(W_sample_usd, compute_uv=False)[0])


    # HHI per AM
    col_sums = W_sample_usd.sum(axis=0)
    valid_cols = col_sums > 0
    if valid_cols.any():
        normalized = W_sample_usd[:, valid_cols] / col_sums[None, valid_cols]
        market_results["hhi_per_am"].append(np.median((normalized ** 2).sum(axis=0)))

    # HHI per VC
    row_sums = W_sample_usd.sum(axis=1)
    valid_rows = row_sums > 0
    if valid_rows.any():
        normalized = W_sample_usd[valid_rows, :] / row_sums[valid_rows, None]
        market_results["hhi_per_vc"].append(np.median((normalized ** 2).sum(axis=1)))

    # CV
    nonzero = W_sample_usd[W_sample_usd > 0]
    if len(nonzero) > 1:
        market_results["cv"].append(nonzero.std() / nonzero.mean())

    # Density
    market_results["density"].append((W_sample_usd > 0).mean())

#Checks
print(f"Averaged over {n_samples} sampled networks")
print(f"Density (actual): {np.mean(market_results["density"]):.2%} (target: 10.00%)")
print(f"Frobenius norm: ${np.mean(market_results["frob"]) / 1e9:.2f}B (std: ${np.std(market_results["frob"]) / 1e9:.2f}B)")
print(f"σ₁: ${np.mean(market_results["sigma_1"]) / 1e9:.2f}B (std: ${np.std(market_results["sigma_1"]) / 1e9:.2f}B)")
print(f"σ₁/Frobenius ratio: {np.mean(market_results["sigma_1"]) / np.mean(market_results["frob"]):.4f}")
print(f"Median per-AM HHI: {np.mean(market_results["hhi_per_am"]):.4f}")
print(f"Median per-VC HHI: {np.mean(market_results["hhi_per_vc"]):.4f}")
print(f"CV of edge weights: {np.mean(market_results["cv"]):.4f} (std: {np.std(market_results["cv"]):.4f})")

# Bank
from dcm_model import node_prob_b, cond_W_b, scale

#Sample again
def sample_network(node_prob, cond_W, rng=None):
    if rng is None:
        rng = np.random.default_rng()
    A = rng.binomial(1, node_prob)
    return A * cond_W


n_samples = 1000
rng = np.random.default_rng(seed=42)

bank_results = {'frob': [], 'sigma_1': [], 'hhi_per_surplus': [],
                'hhi_per_deficit': [], 'cv': [], 'density': []}

for _ in range(n_samples):
    W_sample = sample_network(node_prob_b, cond_W_b, rng)
    W_sample_usd = W_sample * scale

    #Frobenius
    bank_results['frob'].append(np.sqrt((W_sample_usd ** 2).sum()))
    #Dominant singular value
    bank_results['sigma_1'].append(np.linalg.svd(W_sample_usd, compute_uv=False)[0])

    #HHI for a surplus bank
    row_sums = W_sample_usd.sum(axis=1)
    valid_rows = row_sums > 0
    if valid_rows.any():
        normalized = W_sample_usd[valid_rows, :] / row_sums[valid_rows, None]
        bank_results['hhi_per_surplus'].append(np.median((normalized ** 2).sum(axis=1)))

    #HHi for a deficit bank
    col_sums = W_sample_usd.sum(axis=0)
    valid_cols = col_sums > 0
    if valid_cols.any():
        normalized = W_sample_usd[:, valid_cols] / col_sums[None, valid_cols]
        bank_results['hhi_per_deficit'].append(np.median((normalized ** 2).sum(axis=0)))

    #CV
    nonzero = W_sample_usd[W_sample_usd > 0]
    if len(nonzero) > 1:
        bank_results['cv'].append(nonzero.std() / nonzero.mean())

    #Density
    bank_results['density'].append((W_sample_usd > 0).mean())

#Checks
print(f"Bank network (54 surplus × 64 deficit, averaged over {n_samples} samples)")
print(f"Density: {np.mean(bank_results['density']):.2%} (target: 5%)")
print(f"Frobenius: ${np.mean(bank_results['frob']) / scale:.2f}B (std: ${np.std(bank_results['frob']) / scale:.2f}B)")
print(f"σ₁: ${np.mean(bank_results['sigma_1']) / scale:.2f}B (std: ${np.std(bank_results['sigma_1']) / scale:.2f}B)")
print(f"σ₁/Frobenius: {np.mean(bank_results['sigma_1']) / np.mean(bank_results['frob']):.4f}")
print(f"Median per-surplus HHI: {np.mean(bank_results['hhi_per_surplus']):.4f}")
print(f"Median per-deficit HHI: {np.mean(bank_results['hhi_per_deficit']):.4f}")
print(f"CV of edge weights: {np.mean(bank_results['cv']):.4f} (std: {np.std(bank_results['cv']):.4f})")