import unittest

import app


class AppUiTests(unittest.TestCase):
    def test_manual_values_outside_slider_range_do_not_replace_typed_value(self):
        self.assertEqual(app.slider_position(12, 0, 24), 12)
        self.assertEqual(app.slider_position(-1, 0, 24), 0)
        self.assertEqual(app.slider_position(2500000, 0, 2000000), 2000000)
        self.assertEqual(app.slider_position(None, 0, 24), app.gr.skip())

    def test_manual_number_boxes_and_bounded_sliders_are_both_available(self):
        config = app.demo.get_config_file()
        controls = {
            component["props"].get("label"): component
            for component in config["components"]
            if component["props"].get("label") in {
                "Study hours", "Attendance (%)", "Completed assignments",
                "Customer age", "Monthly spending (Rp)",
                "Adjust study hours", "Adjust attendance", "Adjust completed assignments",
                "Adjust customer age", "Adjust monthly spending",
            }
        }
        self.assertEqual(len(controls), 10)
        for label, slider_label, default, minimum, maximum, step in (
            ("Study hours", "Adjust study hours", 5, 0, 24, 1),
            ("Attendance (%)", "Adjust attendance", 80, 0, 100, 1),
            ("Completed assignments", "Adjust completed assignments", 5, 0, 20, 1),
            ("Customer age", "Adjust customer age", 30, 0, 100, 1),
            ("Monthly spending (Rp)", "Adjust monthly spending", 500000, 0, 2000000, 1000),
        ):
            with self.subTest(label=label):
                number, slider = controls[label], controls[slider_label]
                self.assertEqual(number["type"], "number")
                self.assertEqual(number["props"]["value"], default)
                self.assertEqual(slider["type"], "slider")
                self.assertEqual(slider["props"]["value"], default)
                self.assertEqual(slider["props"]["minimum"], minimum)
                self.assertEqual(slider["props"]["maximum"], maximum)
                self.assertEqual(slider["props"]["step"], step)
                self.assertTrue(any(
                    d["inputs"] == [number["id"]] and d["outputs"] == [slider["id"]]
                    for d in config["dependencies"]
                ))
                self.assertTrue(any(
                    d["inputs"] == [slider["id"]] and d["outputs"] == [number["id"]]
                    for d in config["dependencies"]
                ))

    def test_manual_number_input_keeps_original_prediction_source(self):
        config = app.demo.get_config_file()
        components = {component["id"]: component for component in config["components"]}
        for action, expected in (
            ("predict_status", ["Study hours", "Attendance (%)", "Completed assignments", "Prediction model"]),
            ("predict_customer_for_ui", ["Customer age", "Monthly spending (Rp)", "Number of clusters (K)"]),
        ):
            dependency = next(d for d in config["dependencies"] if d["api_name"] == action)
            self.assertEqual([components[i]["props"]["label"] for i in dependency["inputs"]], expected)


if __name__ == "__main__":
    unittest.main()
