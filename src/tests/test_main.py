import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from src.main import _reset_model, scan_conv2_sharedmlp, scan_conv2_onehead
from src.model import build_model, config_conv2_sharedmlp, OneHeadSpec
from src.training import _train_spec, train_specs_in_subprocesses


class MainScanTests(unittest.TestCase):
    def test_resets_phi_raw_for_fresh_kfold_training(self):
        model = build_model(config_conv2_sharedmlp(8, 3, 16, 2, 12))
        with torch.no_grad():
            model.phi_raw.fill_(129.0)

        _reset_model(model)

        self.assertEqual(model.phi_raw.item(), 1.0)

    @patch("src.training.tqdm.write")
    @patch("src.training.set_seed")
    @patch("src.training.build_model")
    @patch("src.training.train_model")
    def test_worker_labels_terminal_progress(
        self,
        train_model,
        build_model,
        set_seed,
        tqdm_write
    ):
        train_model.return_value = [{"epoch": 1}, {"epoch": 2}]
        spec = config_conv2_sharedmlp(32, 3, 128, 2, 32)

        epochs = _train_spec(spec, Path("model.pt"), 0.5, agent_id=7)

        self.assertEqual(epochs, 2)
        set_seed.assert_called_once_with()
        train_model.assert_called_once_with(
            model=build_model.return_value,
            checkpoint_path=Path("model.pt"),
            alpha=0.5,
            progress_label="agent 7",
            progress_position=6
        )
        self.assertEqual(tqdm_write.call_count, 2)

    @patch("src.main.eval_main")
    @patch("src.main.train_specs_in_subprocesses")
    def test_trains_and_evaluates_full_parameter_grid(
        self,
        train_specs,
        eval_main
    ):
        train_specs.return_value = [1] * 8
        eval_main.return_value = {"val_loss": 0.5}

        with patch("src.main.DATA_DIR", Path("/tmp/cnn-main-test")):
            results = scan_conv2_sharedmlp(
                f1_range=[32],
                k1_range=[3, 4],
                f2_range=[128],
                k2_range=[2, 3, 4, 5],
                h_range=[32],
                alpha_range=[0.5],
                max_workers=3
            )

        self.assertEqual(len(results), 8)
        train_specs.assert_called_once()
        self.assertEqual(eval_main.call_count, 8)
        self.assertEqual(len({result["preset_id"] for result in results}), 8)
        self.assertTrue(all(result["epochs_trained"] == 1 for result in results))
        self.assertEqual(train_specs.call_args.kwargs["alphas"], [0.5] * 8)
        self.assertEqual(train_specs.call_args.kwargs["max_workers"], 3)
        specs = train_specs.call_args.kwargs["specs"]
        self.assertEqual(len(specs), 8)
        self.assertTrue(all(
            spec.preset_id.endswith("-alpha-0.5")
            for spec in specs
        ))
        self.assertTrue(all(result["alpha"] == 0.5 for result in results))
        for spec, path in zip(
            specs,
            train_specs.call_args.kwargs["checkpoint_paths"],
            strict=True,
        ):
            self.assertEqual(path.suffix, ".pt")
            self.assertEqual(path.stem, spec.preset_id)

    @patch("src.main.eval_main")
    @patch("src.main.train_specs_in_subprocesses")
    def test_trains_and_evaluates_two_conv_one_head_grid(
        self,
        train_specs,
        eval_main
    ):
        train_specs.return_value = [2] * 8
        eval_main.return_value = {"val_loss": 0.4}

        with patch("src.main.DATA_DIR", Path("/tmp/cnn-main-test")):
            results = scan_conv2_onehead(
                f1_range=[8, 16],
                k1_range=[3],
                f2_range=[32],
                k2_range=[2, 4],
                h_range=[12],
                alpha_range=[0.0, 0.5],
                max_workers=2,
            )

        specs = train_specs.call_args.kwargs["specs"]
        alphas = train_specs.call_args.kwargs["alphas"]
        checkpoint_paths = train_specs.call_args.kwargs["checkpoint_paths"]
        self.assertEqual(len(specs), 8)
        self.assertTrue(all(len(spec.conv_layers) == 2 for spec in specs))
        self.assertTrue(all(
            isinstance(spec.heads, OneHeadSpec)
            for spec in specs
        ))
        self.assertEqual(alphas, [0.0, 0.5] * 4)
        self.assertTrue(all(
            spec.preset_id.endswith(f"-alpha-{alpha!r}")
            for spec, alpha in zip(specs, alphas, strict=True)
        ))
        self.assertEqual(len(set(checkpoint_paths)), 8)
        self.assertTrue(all("-alpha-" in path.stem for path in checkpoint_paths))
        self.assertEqual(
            [path.stem for path in checkpoint_paths],
            [spec.preset_id for spec in specs],
        )
        self.assertEqual(eval_main.call_count, 8)
        self.assertEqual(len(results), 8)
        self.assertEqual(
            len({(result["preset_id"], result["alpha"]) for result in results}),
            8,
        )
        self.assertTrue(all(result["epochs_trained"] == 2 for result in results))

    def test_rejects_nonpositive_worker_count(self):
        with self.assertRaisesRegex(ValueError, "must be positive"):
            train_specs_in_subprocesses([], [], [], max_workers=0)

    def test_rejects_mismatched_run_lengths(self):
        spec = config_conv2_sharedmlp(8, 3, 16, 2, 12)

        with self.assertRaisesRegex(ValueError, "equal lengths"):
            train_specs_in_subprocesses(
                [spec],
                [Path("model.pt")],
                [],
                max_workers=1,
            )


if __name__ == "__main__":
    unittest.main()
