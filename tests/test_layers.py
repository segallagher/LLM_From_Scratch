import torch

class TestSelfAttention:
    def test_values(self):
        from layers import MaskedSelfAttention

        # Batch size, sequence length, embedding dimension
        B, T, C = 2, 2, 4
        torch.manual_seed(0)
        x = torch.randn(B, T, C)
        print(x)
        print(x.shape)
        msa = MaskedSelfAttention(4,4)
        y: torch.Tensor = msa(x)
        expected_output = torch.tensor(
            [[[ 0.5547268390655518,  0.012144029140472412, -0.367070734500885, -0.20957273244857788],
            [-0.076657235622406, -0.6516340970993042, -0.7766428589820862, 0.13697892427444458]],

            [[0.4426724910736084, 0.3984992206096649, -0.4558366537094116, -0.22394150495529175],
            [0.2087894082069397, 0.3659602105617523, -0.6059616208076477, -0.2372320294380188]]],
        )
        
        assert x.shape == y.shape
        assert y.tolist() == expected_output.tolist()
