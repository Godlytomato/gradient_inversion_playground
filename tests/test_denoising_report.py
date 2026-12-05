"""Write synthetic selected iterations through the observer and database logger."""
import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.denoising.evaluate import report
import torch
from database import connection
from database.setup import setup_database
from observer.observer import observer
from observer.logging.implementations.database import database_logger
from observer.metrics.implementations.mse import mse, denoised_mse
from run_def import (batch, run_desc, observer_description, resolved_observer, resolved_function,
                     best_selection_description, function_package)
from validation.implementations.attacks.dlg import dlg


def save(index, pre, ground_truth=True):
    attack = dlg()
    attack.preprocessing_gradients_policy = 'opening_closing' if pre else 'none'
    selected = best_selection_description('attack_loss')
    names = ['mse'] if pre else ['mse', 'denoised_mse']
    desc = run_desc(f'fixture_{index}', 'lenet5', batch('cifar10', 1, []), [], attack,
                    observer=observer_description(metrics=[function_package(n) for n in names],
                                                  best_selection=selected))
    truth = torch.full((1, 3, 32, 32), .25)
    config = resolved_observer([], [], [resolved_function(m, name=m.__name__) for m in
        ([mse] if pre else [mse, denoised_mse])],
        logging=resolved_function(database_logger, {'metrics': names}), best_selection=selected)
    obs = observer(config, run_id='fixture', description=desc, ground_truth=truth)
    obs.experiment_metadata = dict(dataset='cifar10', dataset_split='test', sample_indices=[index],
        protocol_version=2, experiment_seed=0, model_weights='random_initialization',
        model_state_sha256='c'*64, model_mode='eval', input_space='raw_pixels',
        stage_seeds=dict(model=1, data=index, defense=3, attack=4, auxiliary=5))
    image = torch.full_like(truth, .625 if pre else 0.)
    image[:, :, 16, 16] = .75 if pre else 1.
    obs.update(image, {'attack_loss': 1.})
    obs.update(truth, {'attack_loss': 2.})
    obs.outcome = 'failure'
    if not ground_truth:
        obs.ground_truth = None
    obs.close()


class ReportTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.db = Path(directory.name) / "fixture.db"
        self.out = self.db.parent / "report"
        self.enterContext(patch.object(connection, "DB_PATH", self.db))
        setup_database()

    def rows(self, name):
        with (self.out / name).open(newline="") as handle:
            return list(csv.DictReader(handle))

    def test_four_scores_and_missing_image(self):
        save(42, False)
        save(42, True)
        save(43, False)
        save(43, True, ground_truth=False)
        original = self.db.read_bytes()
        report(self.db, self.out)
        self.assertEqual(original, self.db.read_bytes())
        score, = self.rows("scores.csv")
        summary, = self.rows("summary.csv")
        # Direct pixel calculation: the post-filter removes one bright pixel per channel.
        for raw, filtered, background, spike in [
            ("neither", "post_only", 0., 1.), ("pre_only", "both", .625, .75)
        ]:
            expected = (1023 * (background - .25)**2 + (spike - .25)**2) / 1024
            for field, value in [(raw, expected), (filtered, (background - .25)**2)]:
                self.assertEqual(float(score[field]), value)
                self.assertEqual(float(summary[field]), value)
        self.assertEqual((score["off_step"], score["on_step"]), ("1", "1"))
        self.assertEqual((score["off_post_source"], score["on_post_source"]),
                         ("best_metrics", "selected_image"))
        self.assertEqual((summary["complete_pairs"], summary["incomplete_pairs"]), ("1", "1"))
        issue, = self.rows("incomplete.csv")
        self.assertIn("missing ground_truth", issue["reason"])

    def test_ambiguous_unmatched_and_distinct_conditions(self):
        save(42, False)
        save(42, True)
        save(43, False)
        save(44, False)
        # Recreate a duplicate experimental condition saved under a different name.
        with connection.get_connection() as db:
            db.execute("UPDATE runs SET summary=(SELECT summary FROM runs WHERE id=1) WHERE id=3")
        report(self.db, self.out)
        summary, = self.rows("summary.csv")
        self.assertEqual(summary["ambiguous_groups"], "1")
        self.assertEqual(summary["incomplete_pairs"], "1")
        self.assertEqual(summary["neither"], "")
        self.assertEqual(self.rows("ambiguous.csv")[0]["off_ids"], "1,3")
        self.assertIn("missing preprocessing-on", self.rows("incomplete.csv")[0]["reason"])

    def test_selected_log_and_missing_selected_hash(self):
        save(42, False)
        save(42, True)
        with connection.get_connection() as db:
            db.execute("""UPDATE runs SET summary=json_remove(summary, '$.best_metrics.denoised_mse')
                          WHERE id=1""")
        report(self.db, self.out)
        score, = self.rows("scores.csv")
        self.assertEqual(score["off_post_source"], "selected_step_log")
        self.assertEqual(float(score["post_only"]), .0625)
        with connection.get_connection() as db:
            db.execute("UPDATE runs SET best_reconstruction_hash=NULL WHERE id=1")
        report(self.db, self.out)
        self.assertIn("missing best_reconstruction", self.rows("incomplete.csv")[0]["reason"])
        self.assertEqual(self.rows("scores.csv"), [])

    def test_runtime_seed_and_model_fingerprint_must_match(self):
        save(42, False)
        save(42, True)
        for field, value in [("stage_seeds.attack", 8), ("model_state_sha256", "d" * 64)]:
            with self.subTest(field=field), connection.get_connection() as db:
                path = "$.experiment_metadata." + field
                db.execute("UPDATE runs SET summary=json_set(summary, ?, ?) WHERE id=2", (path, value))
                db.commit()
                report(self.db, self.out)
                self.assertEqual(len(self.rows("incomplete.csv")), 2)
                db.execute("""UPDATE runs SET summary=json_set(summary, ?,
                              (SELECT json_extract(summary, ?) FROM runs WHERE id=1)) WHERE id=2""",
                           (path, path))
