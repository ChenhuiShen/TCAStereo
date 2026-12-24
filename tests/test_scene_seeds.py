import tempfile
import unittest
from pathlib import Path
from shutil import copyfile

from scripts.verify_scene_seeds import DATA, _check_pdf, verify_scene_seeds


class SceneSeedTests(unittest.TestCase):
    def test_published_scores_and_paired_differences(self):
        report = verify_scene_seeds()
        self.assertEqual(report["seed_scores"], 420)
        self.assertEqual(report["five_seed_means"], 84)
        self.assertEqual(report["paired_differences"], 42)
        self.assertEqual(report["equal_scene_means_by_seed"]["b_epe_px"]["TCAStereo"],
                         [1.0726, 1.0389, 1.0801, 1.0824, 1.1260])
        self.assertNotIn("pdf_verified", report)

    def test_modified_scores_or_deltas(self):
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            seeds = directory / "scene_seed_scores.csv"
            paired = directory / "07_scene_deltas.csv"
            original = (DATA / seeds.name).read_text(encoding="utf-8")
            copyfile(DATA / paired.name, paired)
            for pattern, modified in (
                ("Duplicate", original + original.splitlines()[1] + "\n"),
                ("S01", original.replace("S01,", "S00,")),
                ("four decimals", original.replace("0.5482", "0.548")),
                ("Five-seed mean", original.replace("0.5482", "0.5483")),
                ("Per-seed scene means", original.replace("0.5482,0.5524", "0.5524,0.5482")),
            ):
                with self.subTest(pattern=pattern), self.assertRaisesRegex(ValueError, pattern):
                    seeds.write_text(modified, encoding="utf-8")
                    verify_scene_seeds(directory)
            seeds.write_text(original, encoding="utf-8")
            paired.write_text(paired.read_text(encoding="utf-8").replace("+0.0215", "-0.0215"),
                              encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Table 7 difference.*S08"):
                verify_scene_seeds(directory)

    def test_pdf_row_format_and_error_localization(self):
        rows = {"S01": ["0.5482 0.5524 0.5441 0.5493 0.5555 0.5499".split(),
                        "0.4895 0.5000 0.5132 0.5215 0.5148 0.5078".split()]}
        page = ("S01 S 0.5482 0.5524 0.5441 0.5493 0.5555 0.5499 −0.0421T "
                "0.4895 0.5000 0.5132 0.5215 0.5148 0.5078")
        _check_pdf(page, "epe_px", rows)
        for altered in (page * 2, page.replace("−", "+"), page.replace("0.5000", "0.500")):
            with self.assertRaisesRegex(ValueError, "R4.1 epe_px S01"):
                _check_pdf(altered, "epe_px", rows)
