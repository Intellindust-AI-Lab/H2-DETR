"""Regression tests for deployment-only decoder constants."""
import unittest

import torch
from torch import nn

from engine.h2detr.decoder import Integral, TransformerDecoder
from engine.h2detr.utils import weighting_function


class DeployBufferTests(unittest.TestCase):
    def make_decoder(self):
        return TransformerDecoder(
            hidden_dim=16, decoder_layer=nn.Identity(),
            decoder_layer_wide=nn.Identity(), segmentation_head=None,
            num_layers=1, num_head=1, reg_max=32, reg_scale=4.0,
            up=torch.tensor([0.5]),
        )

    def test_project_is_deploy_only_and_nonpersistent(self):
        decoder = self.make_decoder()
        self.assertFalse(hasattr(decoder, "project"))
        decoder.convert_to_deploy()
        self.assertIs(dict(decoder.named_buffers())["project"], decoder.project)
        self.assertNotIn("project", decoder.state_dict())
        expected = weighting_function(decoder.reg_max, decoder.up, decoder.reg_scale, deploy=True)
        torch.testing.assert_close(decoder.project, expected, rtol=0, atol=0)
        decoder.convert_to_deploy()
        self.assertIs(dict(decoder.named_buffers())["project"], decoder.project)
        self.assertNotIn("project", decoder.state_dict())

    def test_project_follows_module_device(self):
        decoder = self.make_decoder()
        decoder.convert_to_deploy()
        decoder.to("meta")
        self.assertEqual(decoder.project.device.type, "meta")

    def test_integral_output_is_unchanged_in_fp32(self):
        decoder = self.make_decoder()
        decoder.convert_to_deploy()
        project = weighting_function(decoder.reg_max, decoder.up, decoder.reg_scale, deploy=True)
        x = torch.linspace(-2.0, 2.0, 132, dtype=torch.float32).reshape(1, 1, 132)
        integral = Integral(32)
        torch.testing.assert_close(
            integral(x, decoder.project), integral(x, project), rtol=0, atol=0
        )


if __name__ == "__main__":
    unittest.main()
