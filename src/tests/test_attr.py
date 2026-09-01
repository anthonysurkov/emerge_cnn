import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from src.attr import (
    AttrModel,
    DEEPLIFT_CONVERGENCE_ATOL,
    _check_deeplift_convergence,
    attr_main,
    attr_kfolds,
    attr_one,
    do_modisco,
)
from src.blocks import ConvStack, OneHead, OneHotFeats
from src.model import build_model, config_conv2_onehead


class ModiscoInputTests(unittest.TestCase):
    def test_two_conv_one_head_attribution_wrapper(self):
        model = build_model(config_conv2_onehead(8, 3, 16, 2, 12))
        wrapped = AttrModel(model, output_name="mu")
        one_hot = torch.zeros((2, 4, 10), dtype=torch.float32)

        self.assertIs(type(model.encoder_block), OneHotFeats)
        self.assertIs(type(model.conv_block), ConvStack)
        self.assertEqual(len(model.conv_block.convolutions), 2)
        self.assertIs(type(model.heads_block), OneHead)
        self.assertEqual(wrapped(one_hot).shape, (2,))

    @patch("src.attr.save_hdf5")
    @patch("src.attr.tfmodisco_forward_only", return_value=(None, None))
    def test_adds_neutral_padding(
        self,
        mock_modisco,
        mock_save_hdf5
    ):
        ohe = torch.zeros((2, 4, 10), dtype=torch.float32)
        ohe[:, 0, :] = 1.0
        hypothetical = torch.arange(
            80,
            dtype=torch.float32
        ).reshape(2, 4, 10)

        do_modisco(
            ohe=ohe,
            hyp_contribs=hypothetical,
            outpath="test.h5",
            window_size=6,
            flank_size=2
        )

        call = mock_modisco.call_args.kwargs
        padded_ohe = call["one_hot"]
        padded_hypothetical = call["hypothetical_contribs"]

        self.assertEqual(padded_ohe.shape, (2, 14, 4))
        self.assertEqual(padded_hypothetical.shape, (2, 14, 4))
        np.testing.assert_array_equal(
            padded_ohe[:, 2:-2, :],
            ohe.permute(0, 2, 1).numpy()
        )
        np.testing.assert_array_equal(
            padded_hypothetical[:, 2:-2, :],
            hypothetical.permute(0, 2, 1).numpy()
        )
        np.testing.assert_array_equal(padded_ohe[:, :2, :], 0.25)
        np.testing.assert_array_equal(padded_ohe[:, -2:, :], 0.25)
        np.testing.assert_array_equal(padded_hypothetical[:, :2, :], 0.0)
        np.testing.assert_array_equal(padded_hypothetical[:, -2:, :], 0.0)
        self.assertEqual(call["flank_size"], 2)
        mock_save_hdf5.assert_called_once_with(
            "test.h5",
            None,
            None,
            window_size=10
        )

    def test_rejects_zero_flank(self):
        inputs = torch.zeros((1, 4, 10))

        with self.assertRaisesRegex(ValueError, "at least 1"):
            do_modisco(
                ohe=inputs,
                hyp_contribs=inputs,
                flank_size=0
            )


class AttributionPipelineTests(unittest.TestCase):
    @patch(
        "src.attr.attr_kfolds",
        return_value=(["positive"], ["negative-1", "negative-2"]),
    )
    @patch("builtins.print")
    def test_main_runs_kfold_attribution_with_cli_arguments(
        self,
        mock_print,
        mock_attr_kfolds,
    ):
        with TemporaryDirectory() as directory:
            outpath = Path(directory) / "results" / "motifs.h5"
            result = attr_main([
                "model.pt",
                "--outpath",
                str(outpath),
                "--screen-name",
                "test-screen",
                "--n-splits",
                "3",
                "--sequence-length",
                "12",
            ])

        self.assertEqual(result, (["positive"], ["negative-1", "negative-2"]))
        mock_attr_kfolds.assert_called_once_with(
            base_checkpoint_path=Path("model.pt"),
            base_out_path=outpath,
            screen_name="test-screen",
            n_splits=3,
            sequence_length=12,
        )
        mock_print.assert_any_call("Saved TF-MoDISco results to " + str(outpath))
        mock_print.assert_any_call(
            "Found 1 positive and 2 negative clusters"
        )

    def test_convergence_uses_observed_base_contributions(self):
        one_hot = torch.tensor([[[1.0], [0.0], [0.0], [0.0]]])
        baseline = torch.full_like(one_hot, 0.25)
        hypothetical = torch.tensor([[[0.3], [-0.1], [-0.1], [-0.1]]])
        deep_lift = SimpleNamespace(
            compute_convergence_delta=unittest.mock.Mock(
                return_value=torch.tensor([0.0])
            )
        )

        _check_deeplift_convergence(
            deep_lift=deep_lift,
            one_hot=one_hot,
            baseline=baseline,
            hyp_contribs=hypothetical
        )

        call = deep_lift.compute_convergence_delta.call_args.kwargs
        torch.testing.assert_close(
            call["attributions"],
            one_hot * hypothetical
        )
        self.assertIs(call["start_point"], baseline)
        self.assertIs(call["end_point"], one_hot)

    def test_rejects_large_deeplift_convergence_delta(self):
        one_hot = torch.ones((2, 4, 1))
        deep_lift = SimpleNamespace(
            compute_convergence_delta=unittest.mock.Mock(
                return_value=torch.tensor([
                    0.0,
                    DEEPLIFT_CONVERGENCE_ATOL * 2
                ])
            )
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "exceeded.*for 1 of 2 examples"
        ):
            _check_deeplift_convergence(
                deep_lift=deep_lift,
                one_hot=one_hot,
                baseline=torch.zeros_like(one_hot),
                hyp_contribs=torch.ones_like(one_hot)
            )

    def test_rejects_nonfinite_deeplift_convergence_delta(self):
        one_hot = torch.ones((1, 4, 1))
        deep_lift = SimpleNamespace(
            compute_convergence_delta=unittest.mock.Mock(
                return_value=torch.tensor([float("nan")])
            )
        )

        with self.assertRaisesRegex(RuntimeError, "non-finite"):
            _check_deeplift_convergence(
                deep_lift=deep_lift,
                one_hot=one_hot,
                baseline=torch.zeros_like(one_hot),
                hyp_contribs=torch.ones_like(one_hot)
            )

    def test_attr_one_runs_on_validation_data(self):
        val_df = pd.DataFrame({
            "5to3": ["ACGTACGTAC"],
            "n": [10],
            "k": [5],
            "mle": [0.5],
        })
        ohe = torch.zeros((1, 4, 10))
        hyp = torch.ones((1, 4, 10))

        with (
            patch("src.attr.EmergeCNNPaths"),
            patch("src.attr.load_train_val", return_value=(None, val_df)),
            patch(
                "src.attr.utils.load_model",
                return_value=("model", {"checkpoint": True}),
            ) as mock_load_model,
            patch(
                "src.attr.calc_hyp_batches",
                return_value=([ohe], [hyp]),
            ),
            patch(
                "src.attr.do_modisco",
                return_value=(["positive"], ["negative"]),
            ) as mock_do_modisco,
            patch(
                "src.attr.process_modisco_patterns",
                side_effect=(["pos-cluster"], ["neg-cluster"]),
            ),
        ):
            result = attr_one("model.pt", outpath="motifs.h5")

        self.assertEqual(result, (["pos-cluster"], ["neg-cluster"]))
        mock_load_model.assert_called_once_with("model.pt")
        call = mock_do_modisco.call_args.kwargs
        torch.testing.assert_close(call["ohe"], ohe)
        torch.testing.assert_close(call["hyp_contribs"], hyp)
        self.assertEqual(call["outpath"], "motifs.h5")

    def test_kfolds_stitches_raw_held_out_attributions(self):
        screen_df = pd.DataFrame({
            "5to3": ["ACGTACGTAC", "TGCATGCATG"],
            "n": [10, 20],
            "k": [5, 8],
            "mle": [0.5, 0.4],
        })
        ohe = torch.zeros((2, 4, 10))
        first_ohe = ohe[[0]]
        second_ohe = ohe[[1]]
        first_hyp = torch.full_like(first_ohe, 2.0)
        second_hyp = torch.full_like(second_ohe, 8.0)
        fold_paths = [Path("model-fold-1.pt"), Path("model-fold-2.pt")]
        folds = [
            (screen_df.iloc[[1]], screen_df.iloc[[0]]),
            (screen_df.iloc[[0]], screen_df.iloc[[1]]),
        ]

        with TemporaryDirectory() as directory:
            screen_path = Path(directory) / "screen.csv"
            screen_df.to_csv(screen_path, index=False)
            paths = SimpleNamespace(screen_path=screen_path)

            with (
                patch("src.attr.EmergeCNNPaths", return_value=paths),
                patch(
                    "src.attr.load_stratified_kfolds",
                    return_value=folds,
                ),
                patch(
                    "src.attr.fold_checkpoint_paths",
                    return_value=fold_paths,
                ),
                patch(
                    "src.attr.utils.load_model",
                    side_effect=[("model-1", {}), ("model-2", {})],
                ) as mock_load_model,
                patch(
                    "src.attr.get_attr_scores",
                    side_effect=[
                        (first_ohe, first_hyp),
                        (second_ohe, second_hyp),
                    ],
                ),
                patch(
                    "src.attr.do_modisco",
                    return_value=(["positive"], ["negative"]),
                ) as mock_do_modisco,
                patch(
                    "src.attr.process_modisco_patterns",
                    side_effect=(["pos-cluster"], ["neg-cluster"]),
                ),
            ):
                result = attr_kfolds(
                    base_checkpoint_path="model.pt",
                    base_out_path="motifs.h5",
                    n_splits=2,
                )

        self.assertEqual(result, (["pos-cluster"], ["neg-cluster"]))
        self.assertEqual(
            [call.args[0] for call in mock_load_model.call_args_list],
            fold_paths,
        )
        call = mock_do_modisco.call_args.kwargs
        torch.testing.assert_close(call["ohe"], ohe)
        torch.testing.assert_close(
            call["hyp_contribs"],
            torch.stack([
                torch.full_like(ohe[0], 2.0),
                torch.full_like(ohe[1], 8.0),
            ]),
        )
        self.assertEqual(call["outpath"], "motifs.h5")


if __name__ == "__main__":
    unittest.main()
