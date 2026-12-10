"""Capture the README screenshots from a running app (streamlit run app.py).

Uses Playwright with the locally installed Microsoft Edge (no browser download):
  pip install playwright
  python scripts/take_screenshots.py
"""

from pathlib import Path

from playwright.sync_api import Page, sync_playwright

APP_URL = "http://127.0.0.1:8501"
OUT_DIR = Path(__file__).resolve().parents[1] / "docs" / "screenshots"
ANSWER_TIMEOUT_MS = 90_000

QUESTIONS = (
    ("01_factual_answer_with_sources.png", "How many students are admitted to the Computer Engineering program?"),
    ("02_paraphrased_answer.png", "How many PCs does the smaller software lab have?"),
    ("03_out_of_dataset_refusal.png", "How much does summer school cost?"),
)


def ask(page: Page, question: str) -> None:
    answers_before = page.locator('[data-testid="stChatMessage"]').count()
    box = page.get_by_placeholder("Ask a question about the dataset…")
    box.fill(question)
    box.press("Enter")
    # Wait for the assistant message (user + assistant = 2 new messages) and the spinner to go.
    page.wait_for_function(
        "n => document.querySelectorAll('[data-testid=\"stChatMessage\"]').length >= n",
        arg=answers_before + 2,
        timeout=ANSWER_TIMEOUT_MS,
    )
    page.wait_for_selector('[data-testid="stSpinner"]', state="detached", timeout=ANSWER_TIMEOUT_MS)
    page.wait_for_timeout(1500)


def open_last_sources(page: Page) -> None:
    expanders = page.locator('[data-testid="stExpander"] summary')
    if expanders.count():
        expanders.last.click()
        page.wait_for_timeout(800)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page(viewport={"width": 1366, "height": 900}, device_scale_factor=2)
        page.goto(APP_URL)
        page.get_by_placeholder("Ask a question about the dataset…").wait_for(timeout=120_000)

        for file_name, question in QUESTIONS:
            ask(page, question)
            open_last_sources(page)
            page.screenshot(path=str(OUT_DIR / file_name), full_page=True)
            print("saved", file_name)

        page.goto(f"{APP_URL}/Evaluation")
        page.get_by_role("button", name="▶ Run evaluation").click()
        page.wait_for_selector('[data-testid="stDataFrame"]', timeout=300_000)
        page.wait_for_timeout(2000)
        page.screenshot(path=str(OUT_DIR / "04_evaluation_page.png"), full_page=True)
        print("saved 04_evaluation_page.png")
        browser.close()


if __name__ == "__main__":
    main()
