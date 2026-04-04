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


def bind(vector, key):
    return vector * key


def unbind(bound_vector, key):
    return bound_vector * key


def run_binding_tests():
    print("=" * 60)
    print("  TEST: HDC Binding / Unbinding (single key, no bundling)")
    print("=" * 60)

    dims_to_test = [16, 64, 256, 1024]
    all_passed = True

    for dim in dims_to_test:
        print("\n--- Dimension = {} ---".format(dim))

        for key_idx in range(min(4, dim)):
            original = torch.randn(dim)
            key = kronecker_hadamard(dim, key_idx)
            bound = bind(original, key)
            recovered = unbind(bound, key)

            mse = F.mse_loss(recovered, original).item()
            cos = F.cosine_similarity(
                original.unsqueeze(0), recovered.unsqueeze(0)
            ).item()

            passed = mse < 1e-10 and abs(cos - 1.0) < 1e-6
            status = "PASS" if passed else "FAIL"
            if not passed:
                all_passed = False

            print("  key_idx={}: cosine={:.4f}, MSE={:.8f} — [{}]".format(
                key_idx, cos, mse, status
            ))

    print("\n" + "=" * 60)
    if all_passed:
        print("  ALL BINDING TESTS PASSED")
    else:
        print("  SOME TESTS FAILED")
    print("=" * 60)


if __name__ == "__main__":
    run_binding_tests()
