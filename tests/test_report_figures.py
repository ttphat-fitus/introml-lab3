import unittest

from clip_lab.report_figures import display_name


class DisplayNameTest(unittest.TestCase):
    def test_standard_bird_names(self):
        cases = {
            "Chuck will Widow": "Chuck-will's-widow",
            "Whip poor Will": "Whip-poor-will",
            "Olive sided Flycatcher": "Olive-sided Flycatcher",
            "Western Wood Pewee": "Western Wood-Pewee",
            "Red cockaded Woodpecker": "Red-cockaded Woodpecker",
            "Black and white Warbler": "Black-and-white Warbler",
            "Baird Sparrow": "Baird's Sparrow",
            "Le Conte Sparrow": "Le Conte's Sparrow",
            "Field Sparrow": "Field Sparrow",
        }
        for stored, shown in cases.items():
            self.assertEqual(display_name(stored), shown)


if __name__ == "__main__":
    unittest.main()
