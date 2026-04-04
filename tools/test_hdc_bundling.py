import math
import torch
import torch.nn.functional as F


def kronecker_hadamard(dim, row_index):
    row = torch.ones(1)
    num_bits = dim.bit_length() - 1
    for bit in range(num_bits):
        if (row_index >> bit) & 1:
            row = torch.cat([row, -row])
        else:
            row = torch.cat([row, row])
    return row


def build_keys(dim, K):
    keys = torch.empty(K, dim)
    for i in range(K):
        keys[i] = kronecker_hadamard(dim, i)
    return keys


def bundle(vectors, keys):
    return (vectors * keys).sum(dim=0)


def run_bundling_tests():
    print("=" * 60)
    print("  TEST: HDC Bundling (bind multiple vectors, then sum)")
    print("=" * 60)

    dim = 256
    K_values = [1, 2, 3, 5, 10, 20]
    num_trials = 100

    for K in K_values:
        keys = build_keys(dim, K)
        cos_scores = []

        for trial in range(num_trials):
            vectors = torch.randn(K, dim)
            M = bundle(vectors, keys)

            for i in range(K):
                recovered = M * keys[i]
                cos = F.cosine_similarity(
                    vectors[i].unsqueeze(0), recovered.unsqueeze(0)
                ).item()
                cos_scores.append(cos)

        avg_cos = sum(cos_scores) / len(cos_scores)
        expected = 1.0 / math.sqrt(K) if K > 0 else 0.0
        diff = abs(avg_cos - expected)

        print("\n  K={:2d}: avg_cosine={:.4f}, theoretical~{:.4f}, diff={:.4f}".format(
            K, avg_cos, expected, diff
        ))

        if diff < 0.05:
            print("         [PASS]")
        else:
            print("         [WARNING] — deviates from theory")

    print("\n" + "=" * 60)
    print("  As K increases, recovered vectors get noisier.")
    print("  Cosine drops as 1/sqrt(K) — this is cross-talk noise.")
    print("=" * 60)


if __name__ == "__main__":
    run_bundling_tests()
