"""CPU regression for NVFP4 embedding conversion through the converter CLI."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


class EmbeddingConversion(unittest.TestCase):
    def test_global_scale_and_packing_across_chunks(self):
        torch.manual_seed(17)
        weight = torch.randn(1031, 2048, dtype=torch.bfloat16)
        weight[0].zero_()
        weight[-1, -1] = -128
        scale2 = 128 / (6 * 448)
        name = "model.language_model.embed_tokens"
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            src.mkdir()
            shard = "embedding.safetensors"
            ngram = "model.language_model.ple.ple_embedding.ngram_embedding.shard_0"
            save_file({name + ".weight": weight, ngram: torch.zeros(1)}, src / shard)
            (src / "model.safetensors.index.json").write_text(json.dumps({
                "weight_map": {name + ".weight": shard, ngram: shard}}))
            (src / "config.json").write_text(json.dumps({
                "quantization_config": {"quantized_layers": {}, "ignore": []}}))
            dst = Path(tmp) / "dst"
            script = Path(__file__).resolve().parents[1] / "scripts" / "convert_q4.py"
            subprocess.run([sys.executable, str(script), str(src), str(dst)], check=True)
            output = load_file(dst / shard)
        self.assertEqual(output[name + ".weight_scale_2"].item(), torch.tensor(scale2).item())
        levels = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6])
        for start in range(0, weight.shape[0], 31):
            part = slice(start, start + 31)
            w = weight[part].float().reshape(-1, 128, 16)
            scales = (w.abs().amax(-1) / 6 / scale2).clamp(max=448).to(torch.float8_e4m3fn)
            x = w / (scales.float() * scale2).clamp(min=1e-12).unsqueeze(-1)
            nearest = (x.abs().clamp(max=6).unsqueeze(-1) - levels).abs().argmin(-1)
            codes = (nearest | ((x < 0).long() << 3)).byte().reshape(-1, 2048)
            packed = codes[:, 0::2] | (codes[:, 1::2] << 4)
            self.assertTrue(torch.equal(output[name + ".weight"][part], packed))
            self.assertTrue(torch.equal(output[name + ".weight_scale"][part].view(torch.uint8),
                                        scales.view(torch.uint8)))


if __name__ == "__main__":
    unittest.main()
