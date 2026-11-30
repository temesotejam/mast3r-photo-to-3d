"""Small regression checks for calibration, temporal gaps and provenance."""

import csv
import json
from pathlib import Path
import tempfile
import unittest

from score import ROOT, coverage, read_rows, read_intervals, sample, score_landmarks

ANCHORS = read_rows(ROOT/"score-anchors.csv", ("map_east_m","map_north_m"))


class ScoreTests(unittest.TestCase):
    def test_recover_known_similarity_and_one_heldout_error(self):
        truth = [complex(float(a["map_east_m"]), float(a["map_north_m"])) for a in ANCHORS]
        t = [float(a["time_s"]) for a in ANCHORS]
        # Initial-camera origin can be arbitrary. Translation+rotation+scale
        # must be fitted only to calibration. Perturb a held-out point by 10 m.
        z = [(x-(22-35j))/complex(-3,4) for x in truth]
        z[-1] += 10/complex(-3,4)
        meta, marks = score_landmarks("synthetic", t, z, ANCHORS)
        self.assertAlmostEqual(meta["fitted_scale_m"], 5.0)
        self.assertAlmostEqual(meta["held_out_max_m"],10.0)
        self.assertAlmostEqual(marks[-1]["horizontal_error_m"],10.0)
        self.assertAlmostEqual(meta["calibration_rmse_m"],0.)
        self.assertEqual(meta["held_out_available"],8)
        partial, tail=score_landmarks("partial",t[:-1],z[:-1],ANCHORS)
        self.assertEqual(partial["held_out_available"],7)
        self.assertIsNone(partial["held_out_median_m"])
        self.assertEqual(tail[-1]["status"],"pose_unavailable")
        empty,_ = score_landmarks("empty", [], [], ANCHORS)
        self.assertEqual(empty["calibration"],"calibration_pose_unavailable")
        self.assertIsNone(empty["held_out_max_m"])

    def test_no_crossing_gaps(self):
        t=[0, .2, .8, 1.0]
        z=list(map(complex,t))
        self.assertEqual(sample(t,z,.1),.1)
        self.assertIsNone(sample(t,z,.5))
        self.assertIsNone(sample(t,z,1.2))
        self.assertIsNone(sample(t,z,-.01))

    def test_clipping_and_unknown(self):
        data=[(90, 94,"observed","opt"),(94,105,"weak","dir"),(180,190,"inferred","prior")]
        s=coverage(data,[0,191])
        self.assertEqual(s["seconds"],{"observed":2,"weak":11,"inferred":9.25,"unknown":75})
        self.assertIsNone(coverage([],[])["observed_pct_of_window"])
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"bad.csv"
            path.write_text("start_s,end_s,status\n92,95,observed\n93,96,weak\n")
            with self.assertRaises(ValueError):
                read_intervals(path)


if __name__=="__main__":
    unittest.main()
