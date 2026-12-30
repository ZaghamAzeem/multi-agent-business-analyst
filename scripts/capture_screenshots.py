"""Capture the README screenshots from a running app.

    streamlit run app.py            # in one terminal
    python scripts/capture_screenshots.py

Kept in the repository so the screenshots can be regenerated after a design
change rather than re-taken by hand, and so it is clear they are of the real
application rather than mock-ups.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "assets" / "screenshots"
APP_URL = "http://localhost:8512"

VIEWPORT = {"width": 1500, "height": 1000}
ANALYST_QUESTION = "Why did profit decline even though sales are growing?"
# A four-agent analysis on a rate-limited free tier waits out the provider's
# per-minute window repeatedly, so allow generously for it.
ANALYSIS_TIMEOUT = 1200

# (filename, sidebar page name, seconds to settle after navigating)
PAGES = [
    ("01-executive-overview", "Executive Overview", 4),
    ("04-sales-intelligence", "Sales Intelligence", 5),
    ("05-customer-intelligence", "Customer Intelligence", 5),
    ("06-financial-intelligence", "Financial Intelligence", 5),
    ("07-forecast", "Forecast", 5),
    ("08-recommendations", "Recommendations", 4),
    ("09-analysis-details", "Analysis Details", 4),
]


MAX_CAPTURE_HEIGHT = 5200


def _settle(page: Page, seconds: float) -> None:
    page.wait_for_timeout(int(seconds * 1000))
    # Let every Plotly figure finish drawing before the shutter opens.
    page.wait_for_function(
        "() => document.querySelectorAll('.js-plotly-plot').length === 0 || "
        "Array.from(document.querySelectorAll('.js-plotly-plot'))"
        ".every(node => node.querySelector('.main-svg'))",
        timeout=20_000,
    )
    # Icon fonts render as their ligature text until the font arrives, which
    # would otherwise put 'keyboard_double_arrow' in the corner of every shot.
    page.wait_for_function("() => document.fonts.status === 'loaded'", timeout=15_000)
    page.wait_for_timeout(900)


def _goto_page(page: Page, name: str, settle: float) -> None:
    page.set_viewport_size(VIEWPORT)
    page.get_by_text(name, exact=False).first.click()
    _settle(page, settle)


def _capture(page: Page, filename: str) -> None:
    """Screenshot the whole page.

    Streamlit scrolls an inner container rather than the document, so Playwright's
    full_page option captures only the viewport. Growing the viewport to the
    content height is what actually produces a full-page image.
    """
    height = page.evaluate(
        "() => { const main = document.querySelector('[data-testid=\"stMain\"]');"
        " return main ? main.scrollHeight : document.body.scrollHeight; }"
    )
    page.set_viewport_size(
        {"width": VIEWPORT["width"], "height": min(int(height) + 40, MAX_CAPTURE_HEIGHT)}
    )
    _settle(page, 1.5)

    target = OUTPUT_DIR / f"{filename}.png"
    page.screenshot(path=str(target))
    page.set_viewport_size(VIEWPORT)
    print(f"  saved {target.name} ({target.stat().st_size / 1024:.0f} KB)")


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as playwright:
        # Use the installed Chrome rather than downloading a browser.
        browser = playwright.chromium.launch(channel="chrome", headless=True)
        context = browser.new_context(viewport=VIEWPORT, device_scale_factor=2)
        page = context.new_page()

        print(f"Opening {APP_URL}")
        page.goto(APP_URL, wait_until="networkidle", timeout=60_000)
        page.wait_for_timeout(8000)

        # Streamlit's sidebar collapse control is an icon-font ligature. Until the
        # font arrives it renders as the literal text 'keyboard_double_arrow_left'
        # in the corner of the shot, so it is hidden for the capture only.
        page.add_style_tag(
            content='[data-testid="stSidebarCollapseButton"],'
            '[data-testid="stSidebarCollapsedControl"],'
            '[data-testid="stToolbar"] { display: none !important; }'
        )
        _settle(page, 2)

        for filename, name, settle in PAGES:
            print(f"{name}...")
            _goto_page(page, name, settle)
            _capture(page, filename)

        # The analyst page needs a real analysis, which takes a while.
        print("AI Business Analyst...")
        _goto_page(page, "AI Business Analyst", 3)
        _capture(page, "02-ai-business-analyst")

        print(f"  asking: {ANALYST_QUESTION}")
        page.get_by_role("button", name=ANALYST_QUESTION).first.click()

        # On a rate-limited free tier every call waits out the provider's window,
        # so a full four-agent analysis can take several minutes.
        started = time.time()
        finished = False
        while time.time() - started < ANALYSIS_TIMEOUT:
            page.wait_for_timeout(5000)
            if page.get_by_text("Analysis complete").count():
                finished = True
                print(f"  analysis finished in {time.time() - started:.0f}s")
                break
        if not finished:
            print(f"  warning: the analysis did not finish within {ANALYSIS_TIMEOUT}s")
        _settle(page, 4)

        # An unfinished or rate-limited run produces a perfectly valid but far
        # less interesting page. Capturing it would overwrite a good screenshot
        # with a degraded one, so check before writing anything.
        degraded = (
            not finished
            or bool(page.get_by_text("Nothing to verify").count())
            or bool(page.get_by_text("turned requests away").count())
        )
        if degraded:
            print(
                "  SKIPPED: the model provider rate-limited this run, so the agent pages\n"
                "  were left as they were. Re-run when quota is available."
            )
            context.close()
            browser.close()
            return 1

        _capture(page, "03-multi-agent-analysis")

        # The details page can now show the workings of that analysis.
        print("Analysis Details (with a completed analysis)...")
        _goto_page(page, "Analysis Details", 4)
        _capture(page, "09-analysis-details")

        print("Recommendations (with agent recommendations)...")
        _goto_page(page, "Recommendations", 4)
        _capture(page, "08-recommendations")

        context.close()
        browser.close()

    print(f"\nScreenshots written to {OUTPUT_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
