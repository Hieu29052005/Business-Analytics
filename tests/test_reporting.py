import pytest
from pptx import Presentation

from src.config import FIGURES_DIR, METRICS_DIR
from src.reporting import build_report, load_results, pilot_size, success_sensitivity
from src.slides import build_slides

needs_results = pytest.mark.skipif(not (METRICS_DIR / "monitoring.json").exists(), reason="run the pipeline first")
needs_figures = pytest.mark.skipif(  # figures are not committed
    not all((FIGURES_DIR / name).exists() for name in ("model_gains.png", "segment_churn.png")), reason="run the train stage first"
)


def test_pilot_size_and_sensitivity():
    # 50% vs 40%: 7.84 * (0.25 + 0.24) / 0.01 = 384.2
    assert pilot_size(0.5, 0.2) == 385
    row = {"contacted": 100, "churners_reached": 50}
    assert success_sensitivity(row, (0.2,))[0] == pytest.approx((0.2, 0.1875, 7_500))


@needs_results
@needs_figures
def test_report_is_a_pdf(tmp_path):
    path = build_report(tmp_path / "report.pdf")
    assert path.read_bytes().startswith(b"%PDF") and path.stat().st_size > 50_000


@needs_results
def test_slides_have_titles_notes_and_current_numbers(tmp_path):
    deck = Presentation(str(build_slides(tmp_path / "slides.pptx")))
    for slide in deck.slides:
        assert slide.shapes.title.text and slide.notes_slide.notes_text_frame.text
        for shape in slide.shapes:
            assert shape.left >= 0 and shape.left + shape.width <= deck.slide_width
            assert shape.top + shape.height <= deck.slide_height
    lift = load_results()["classification"]["test"]["lift_10"]
    assert f"{lift:.1f}x" in " ".join(s.text_frame.text for s in deck.slides[1].shapes if s.has_text_frame)
