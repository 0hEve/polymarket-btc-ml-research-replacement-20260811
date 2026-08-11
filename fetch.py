from playwright.sync_api import sync_playwright
import re


def get_price_to_beat(slug: str) -> float | None:
    url = f"https://polymarket.com/event/{slug}"

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(
            user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        )
        page = context.new_page()

        # Block heavy assets
        page.route("**/*.{png,jpg,jpeg,gif,svg,woff,woff2,mp4}", lambda r: r.abort())

        page.goto(url, wait_until="domcontentloaded", timeout=20000)

        # Wait specifically for the price to beat label
        try:
            page.wait_for_selector("text=Price to beat", timeout=12000)
        except:
            browser.close()
            return None

        # Get the element after the label
        try:
            # Find the label, then grab the sibling/child with the dollar amount
            price_el = page.locator("text=Price to beat").locator("..").locator("..")
            text = price_el.inner_text()
            browser.close()

            match = re.search(r'\$([\d,]+\.?\d*)', text)
            if match:
                return float(match.group(1).replace(",", ""))
        except:
            pass

        # Fallback: grab full body and regex near "Price to beat"
        try:
            body = page.inner_text("body")
            browser.close()
            match = re.search(
                r'Price to beat\s*\n?\s*\$([\d,]+\.?\d*)',
                body, re.IGNORECASE
            )
            if match:
                return float(match.group(1).replace(",", ""))
        except:
            browser.close()

        return None


if __name__ == "__main__":
    slugs = [
        "btc-updown-5m-1773785100",
    ]
    for slug in slugs:
        price = get_price_to_beat(slug)
        print(f"{slug}: ${price:,.2f}" if price else f"{slug}: NOT FOUND")