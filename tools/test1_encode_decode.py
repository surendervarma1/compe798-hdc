import numpy as np
import pickle

RAW_DIM = 10
NUM_VECTORS = 2
SEED = 42


def next_power_of_two(n: int) -> int:
    p = 1
    while p < n:
        p *= 2
    return p


def hadamard_row(n: int, row_index: int) -> np.ndarray:
  
    row = np.array([1], dtype=np.int8)
    bits = int(np.log2(n))
    for i in range(bits):
        if (row_index >> i) & 1:
            row = np.hstack((row, -row))
        else:
            row = np.hstack((row, row))
    return row


def bind(hv: np.ndarray, key_idx: int) -> np.ndarray:
    key = hadamard_row(hv.size, key_idx).astype(np.float64)
    return key * hv


def unbind(hv: np.ndarray, key_idx: int) -> np.ndarray:
    # self-inverse because key is ±1
    key = hadamard_row(hv.size, key_idx).astype(np.float64)
    return key * hv


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def pad_to(v: np.ndarray, n: int) -> np.ndarray:
    out = np.zeros(n, dtype=np.float64)
    out[: v.size] = v
    return out


def main():
    hv_dim = next_power_of_two(RAW_DIM)

    rng = np.random.default_rng(SEED)
    raw = rng.uniform(-1, 1, size=(NUM_VECTORS, RAW_DIM)).astype(np.float64)
    vecs = np.stack([pad_to(raw[i], hv_dim) for i in range(NUM_VECTORS)], axis=0)

    bundle = np.zeros(hv_dim, dtype=np.float64)
    for i in range(NUM_VECTORS):
        bundle += bind(vecs[i], i)

    with open("replay_buffer.pkl", "wb") as f:
        pickle.dump(
            {"bundle": bundle, "num_vectors": NUM_VECTORS, "hv_dim": hv_dim, "raw_dim": RAW_DIM},
            f,
        )

    print(f"RAW_DIM={RAW_DIM}, HV_DIM={hv_dim}, NUM_VECTORS={NUM_VECTORS}\n")
    print("Cosine Similarity (original vs recovered)")
  
    for i in range(NUM_VECTORS):
        recovered = unbind(bundle, i)
        sim = cosine_similarity(vecs[i], recovered)
        print(f"v{i} similarity = {sim:+.6f}")


if __name__ == "__main__":
    main()
