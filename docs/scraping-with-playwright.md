# Why the reviews come from SerpApi and not from a browser scraper

*Tested on 14 November 2026.*

## The problem
The reviews are collected through SerpApi, a paid API. A free alternative would be to drive a real browser with [Playwright](https://playwright.dev/python/) and read the reviews straight from the Google Maps page. Before relying on SerpApi for good, I tested whether that alternative works for this branch (KFC Itis, Helsinki).

## What I tried
The test script is [`experiments/playwright_feasibility.py`](../experiments/playwright_feasibility.py). It runs signed out, as any scraper would.

1. **Open the place page.** Google first shows an EU cookie page; the script clicks "Reject all" and the place page loads.
2. **Default Playwright browser.** Google shows only two tabs, *Overview* and *About*. There is no *Reviews* tab, because the browser announces itself as headless.

   ![Default browser: no Reviews tab](img/playwright-default-browser-no-reviews-tab.png)

3. **Same browser with a normal Chrome user agent.** The *Reviews* tab appears and the page says the place has **1,439 reviews**.
4. **Scroll the review list to the end.** Only **5** reviews ever load. Below them Google says *"You're seeing a limited view of Google Maps"* and shows a *See more reviews (1,434)* button.
5. **Click "See more reviews".** Instead of more reviews, a sign-in dialog opens. Scrolling again still gives 5.

   ![Sign-in wall after "See more reviews"](img/playwright-sign-in-wall.png)

## Result
| Run | Tabs shown | Reviews loaded |
|---|---|---|
| Default Playwright browser | Overview, About | 0 (no Reviews tab) |
| Normal user agent | Overview, Reviews, About | 5 of 1,439, then a sign-in wall |

A signed-out browser cannot get past 5 reviews. The only way further is to sign in to a Google account from the script. I decided against that:
- Google often blocks automated sign-ins.
- Automated access is against Google's terms, so the account could be suspended.
- The scraper depends on page details (button labels, CSS classes) that change without notice.

## What I did instead
I kept SerpApi. It returns the reviews as structured JSON with page tokens, so the scraper in `src/kfc_absa/scraping.py` is a short loop with no browser, no login and no fragile page selectors. The cost is API credits, so the scrape is run once and the raw answer is saved.

## Open question this raised
Google lists 1,439 reviews for the branch, while the SerpApi run returned 225, all with text. The difference is likely star-only ratings without text, which carry no aspects to analyse anyway. This is not verified yet; a SerpApi run that also counts reviews without text would confirm it.
