"""Can Google Maps reviews be scraped with a browser (Playwright) instead of SerpApi?

A one-off feasibility test, kept as evidence for docs/scraping-with-playwright.md.
It is not part of the pipeline. Playwright is not in requirements.txt:

    pip install playwright
    python -m playwright install chromium
    python experiments/playwright_feasibility.py

Two runs against the same place, signed out:
  A. Playwright's default (headless) browser: which tabs does Google show?
  B. A normal Chrome user agent: open Reviews, scroll to the end, click
     "See more reviews", and count how many review cards ever load.
Screenshots go to docs/img/. No review text is saved.
"""
import argparse
import re
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
# KFC Itis, Helsinki: the CID is the second half of the SerpApi data_id
# 0x46920fe83f431ac5:0x9645afeacf4bea1a, written in decimal.
CID = int("9645afeacf4bea1a", 16)
URL = f"https://www.google.com/maps?cid={CID}&hl=en"
NORMAL_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
             "(KHTML, like Gecko) Chrome/158.0.0.0 Safari/537.36")
CARD = "div.jftiEf[data-review-id]"


def open_place(browser, user_agent=None):
    page = browser.new_page(locale="en-US", user_agent=user_agent,
                            viewport={"width": 1280, "height": 900})
    page.goto(URL, wait_until="domcontentloaded", timeout=60000)
    if "consent." in page.url:  # EU cookie wall
        page.get_by_role("button", name="Reject all").first.click()
        page.wait_for_load_state("domcontentloaded")
    page.wait_for_timeout(4000)
    return page


def run_default(browser, img_dir):
    page = open_place(browser)
    tabs = page.get_by_role("tab").all_inner_texts()
    page.screenshot(path=str(img_dir / "playwright-default-browser-no-reviews-tab.png"),
                    clip={"x": 72, "y": 0, "width": 410, "height": 420})
    page.close()
    return tabs


def run_normal_ua(browser, img_dir, rounds=10):
    page = open_place(browser, NORMAL_UA)
    tabs = page.get_by_role("tab").all_inner_texts()
    total = re.search(r"(\d[\d,\xa0]*) reviews", page.locator('div[role="main"]').first.inner_text())
    page.get_by_role("tab", name="Reviews").click()
    page.wait_for_selector(CARD, timeout=30000)

    def scroll():
        for _ in range(rounds):
            page.locator(CARD).last.scroll_into_view_if_needed()
            page.mouse.move(250, 500)
            page.mouse.wheel(0, 5000)
            page.wait_for_timeout(1000)
        return page.locator(CARD).count()

    before = scroll()
    page.get_by_role("button", name="See more reviews").first.click()
    page.wait_for_timeout(3000)
    prompt = page.get_by_text("Sign-in to get the best of Google Maps")
    signin_wall = prompt.count() > 0
    if signin_wall:
        box = prompt.first.bounding_box()
        page.screenshot(path=str(img_dir / "playwright-sign-in-wall.png"),
                        clip={"x": box["x"] - 40, "y": box["y"] - 90,
                              "width": box["width"] + 80, "height": 330})
    after = scroll()
    page.close()
    return {"tabs": tabs, "place_total": int(re.sub(r"\D", "", total.group(1))) if total else None,
            "cards_before_click": before, "sign_in_wall": signin_wall, "cards_after_click": after}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--img-dir", type=Path, default=ROOT / "docs" / "img")
    args = parser.parse_args()
    args.img_dir.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        print("A. default browser, tabs shown:", run_default(browser, args.img_dir))
        for key, value in run_normal_ua(browser, args.img_dir).items():
            print(f"B. normal user agent, {key}: {value}")
        browser.close()


if __name__ == "__main__":
    main()
