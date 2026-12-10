"""Source-only checks. These tests must never invoke a TeX/PDF compiler."""
import shutil
import tempfile
import unittest
from pathlib import Path

from clip_lab.config import repository_root
from clip_lab.ieee_report import validate_sources


class IEEEReportTests(unittest.TestCase):
    def setUp(self):
        self.root = repository_root()
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.draft = Path(self.temporary.name) / "draft"
        shutil.copytree(self.root / "docs/reports", self.draft)

    def test_portable_standalone_source(self):
        validate_sources(self.draft, self.root)
        self.assertTrue((self.draft / "references.bib").is_file())
        self.assertFalse(list(self.draft.rglob("*.pdf")))

    def test_missing_asset_is_rejected(self):
        (self.draft / "figures/fewshot_accuracy_curves.png").unlink()
        with self.assertRaisesRegex(ValueError, "Missing asset"):
            validate_sources(self.draft, self.root)

    def test_unresolved_citation_and_reference_are_rejected(self):
        path = self.draft / "sections/methods.tex"
        original = path.read_text()
        for command, message in ((r"\cite{not-a-source}", "Unknown citation"),
                                 (r"\ref{not-a-label}", "Unknown reference")):
            with self.subTest(command=command):
                path.write_text(original + command)
                with self.assertRaisesRegex(ValueError, message):
                    validate_sources(self.draft, self.root)

    def test_stale_numeric_table_is_rejected(self):
        path = self.draft / "tables/main-results.tex"
        path.write_text(path.read_text().replace("65.11", "99.99", 1))
        with self.assertRaisesRegex(ValueError, "Stale numeric table"):
            validate_sources(self.draft, self.root)

    def test_completed_khoa_contribution_cannot_have_a_placeholder(self):
        path = self.draft / "sections/application-reproduction.tex"
        path.write_text(path.read_text() + "\n" + r"\ownerplaceholder{Khoa}{Pending.}" + "\n")
        with self.assertRaisesRegex(ValueError, "Khoa contribution still has a placeholder"):
            validate_sources(self.draft, self.root)

    def test_completed_duc_contribution_cannot_have_a_placeholder(self):
        path = self.draft / "sections/datasets-execution.tex"
        path.write_text(path.read_text() + "\n" + r"\ownerplaceholder{Duc}{Pending.}" + "\n")
        with self.assertRaisesRegex(ValueError, "Duc contribution still has a placeholder"):
            validate_sources(self.draft, self.root)

    def test_macro_definition_can_end_and_begin_an_environment(self):
        path = self.draft / "sections/methods.tex"
        with path.open("a") as source:
            source.write("\n" + r"\newcommand{\demoswap}{\end{x}\begin{x}}" + "\n")
        validate_sources(self.draft, self.root)

    def test_parent_path_and_unbalanced_source_are_rejected(self):
        path = self.draft / "sections/methods.tex"
        original = path.read_text()
        for text, message in ((r"\input{../outside}", "Non-portable asset"),
                              (r"\begin{equation}x", "Unclosed environment")):
            with self.subTest(text=text):
                path.write_text(original + text)
                with self.assertRaisesRegex(ValueError, message):
                    validate_sources(self.draft, self.root)
