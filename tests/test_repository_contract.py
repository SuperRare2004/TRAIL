from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]


class RepositoryContractTests(unittest.TestCase):
    def test_public_luban_entrypoints_are_explicit(self):
        expected = {
            "luban_start_main_LPMC.sh",
            "luban_start_main_swissmetro.sh",
            "luban_start_sensitivity_LPMC.sh",
            "luban_start_sensitivity_swissmetro.sh",
            "luban_start_ablation_LPMC.sh",
            "luban_start_ablation_swissmetro.sh",
        }
        actual = {path.name for path in ROOT.glob("luban_start_*.sh")}
        self.assertEqual(actual, expected)

    def test_non_paper_and_legacy_launchers_are_absent(self):
        removed = {
            "luban_start_sweep_NHTS.sh",
            "luban_start_sweep_LPMC.sh",
            "luban_start_sweep_swissmetro.sh",
            "luban_start_step3.sh",
            "luban_start_step4.sh",
        }
        for name in removed:
            self.assertFalse((ROOT / name).exists(), name)

    def test_main_launchers_use_selected_paper_setting(self):
        for dataset in ("LPMC", "swissmetro"):
            text = (ROOT / f"luban_start_main_{dataset}.sh").read_text(
                encoding="utf-8"
            )
            self.assertIn('TRAIL_TOTAL_N_LIST="8000"', text)
            self.assertIn('TRAIL_INNER_LOOP_LIST="2"', text)
            self.assertIn('TRAIL_OUTER_LOOP_LIST="0 2"', text)
            self.assertIn('TRAIL_RUN_STEP3="true"', text)
            self.assertIn('TRAIL_RUN_STEP4="true"', text)
            self.assertIn("set -- 0 1 7 42", text)

    def test_main_and_sensitivity_share_the_same_runner(self):
        pairs = {
            "LPMC": "luban_start_sensitivity_LPMC.sh",
            "swissmetro": "luban_start_sensitivity_swissmetro.sh",
        }
        for dataset, runner in pairs.items():
            text = (ROOT / f"luban_start_main_{dataset}.sh").read_text(
                encoding="utf-8"
            )
            self.assertIn(runner, text)

    def test_runtime_compatibility_directories_remain(self):
        for path in (
            ROOT / "step3_iterative" / "main.py",
            ROOT / "step4_direct" / "main.py",
            ROOT / "llm" / "feature_skill.py",
            ROOT / "utils" / "data.py",
        ):
            self.assertTrue(path.is_file(), path)


if __name__ == "__main__":
    unittest.main()
