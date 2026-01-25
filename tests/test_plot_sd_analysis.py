import json
import sys
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import matplotlib
import numpy as np
import pandas as pd

import plot_sd_analysis as psa


matplotlib.use("Agg")


class DummyPdf:
    def __init__(self, *_args, **_kwargs):
        pass

    def savefig(self, *_args, **_kwargs):
        pass

    def close(self):
        pass


class PlotSdAnalysisTests(TestCase):
    def test_quant_window_wraps_midnight(self):
        df = pd.DataFrame(
            {
                "ZT_bin": [0, 1, 2, 3],
                "ZT": [22.0, 23.0, 0.0, 1.0],
                "Wake": [0.0, 0.0, 0.0, 0.0],
                "NREM": [10.0, 10.0, 10.0, 10.0],
                "REM": [0.0, 0.0, 0.0, 0.0],
                "Delta": [1.0, 2.0, 3.0, 4.0],
            }
        )

        mouse_df = pd.DataFrame(
            [
                {
                    "Device label": "Ch0",
                    "Mouse group": "WT",
                    "Mouse ID": "M1",
                    "DOB": "2024/01/01",
                    "Stats report": "Yes",
                    "Note": "",
                }
            ]
        )

        cfg = {
            "project_params": {
                "ld_cycle": "7/19",
                "epoch_len_sec": 8,
                "result_dir_name": "result",
                "exclude_mouse_list": [],
                "groups_to_compare": [],
                "control_group": "",
            },
            "sd_params": {
                "sd_start_zt": 6.0,
                "sd_end_zt": 12.0,
                "quant_windows": {
                    "DeltaWindow": {"stage": "Delta", "zt_start": 22.0, "zt_end": 2.0}
                },
            },
            "sessions": [
                {
                    "mode": "continuous",
                    "sd_start_datetime": "2024-01-02 07:00",
                    "data_dir_list": ["/fake/rec"],
                }
            ],
        }

        captured = {}

        def fake_draw_group_summary_page(**kwargs):
            captured["stats_data"] = kwargs["stats_data"]

        with TemporaryDirectory() as tmpdir:
            cfg_path = Path(tmpdir) / "cfg.json"
            output_path = Path(tmpdir) / "out.pdf"
            cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

            with patch.object(psa, "PdfPages", DummyPdf), patch.object(
                psa, "list_rec_dirs_from_data_dir_list", return_value=[Path("/fake/rec")]
            ), patch.object(
                psa, "read_metadata", return_value=(pd.Timestamp("2024-01-01").to_pydatetime(), 128, mouse_df)
            ), patch.object(
                psa, "load_and_process_mouse", return_value={"start_dt": None, "stages": [], "delta": [], "fs": 128}
            ), patch.object(
                psa, "align_and_bin", return_value=df
            ), patch.object(
                psa, "draw_group_summary_page", side_effect=fake_draw_group_summary_page
            ), patch.object(
                psa, "draw_mouse_page", return_value=None
            ), patch.object(
                psa, "plot_sd_period_stages_per_mouse", return_value=None
            ), patch.object(
                psa, "plot_sd_period_stages_group_mean", return_value=None
            ):
                argv = ["plot_sd_analysis.py", "--config", str(cfg_path), "--output", str(output_path)]
                with patch.object(sys, "argv", argv):
                    psa.main()

        stats_data = captured["stats_data"]
        self.assertGreater(
            len(stats_data["DeltaWindow"]["bl"]),
            0,
            "Expected wrap-around quant window to produce a baseline mean.",
        )

    def test_sd_duration_hours_uses_floor_for_fractional_hours(self):
        self.assertEqual(
            psa.sd_duration_hours(0.0, 1.5),
            1,
            "Expected fractional SD duration to floor to 1 hour.",
        )

    def test_group_summary_nan_sem_does_not_warn(self):
        ts_store = {
            "NREM": {"bl": [np.array([np.nan, np.nan])], "sd": [np.array([np.nan, np.nan])]},
            "Delta": {"bl": [np.array([np.nan, np.nan])], "sd": [np.array([np.nan, np.nan])]},
        }
        stats_data = {
            "NREM": {"bl": [np.nan], "sd": [np.nan]},
            "Delta": {"bl": [np.nan], "sd": [np.nan]},
        }

        with warnings.catch_warnings():
            warnings.filterwarnings("error")
            psa.draw_group_summary_page(
                pdf=DummyPdf(),
                ts_store=ts_store,
                zt_template=None,
                stats_data=stats_data,
                sd_start_zt=0.0,
                sd_end_zt=1.0,
                title="Group summary",
            )
