import re, requests
from typing import Optional
from bs4 import BeautifulSoup, Comment
from urllib.robotparser import RobotFileParser
from openai import OpenAI

# ---------- Optional dependencies (import if available) ----------
try:
    from readability import Document  # readability-lxml
except Exception:
    Document = None

try:
    import fitz  # PyMuPDF
except Exception:
    fitz = None

try:
    from pdfminer.high_level import extract_text as pdfminer_extract_text
except Exception:
    pdfminer_extract_text = None

# Playwright (optional, JS-rendered fallback)
try:
    from playwright.sync_api import sync_playwright
except Exception:
    sync_playwright = None

class Website:
    """
    Simplest robust webpage extractor.
    Uses Playwright to capture visible text and title (for JS-rendered pages),
    falls back to requests + BeautifulSoup for static HTML.
    """

    def __init__(self, url: str, *, timeout: int = 20, scroll_passes: int = 1):
        self.url = url
        self.timeout = timeout
        self.scroll_passes = scroll_passes
        extracted_data = self.extract()
        self.text: Optional[str] = extracted_data['text']
        self.title: Optional[str] = extracted_data['title']

    def extract(self) -> dict:
        """
        Extracts both the visible text and the page title.
        Returns a dictionary: {"title": str, "text": str}
        """
        try:
            from playwright.sync_api import sync_playwright
            with sync_playwright() as p:
                browser = p.chromium.launch(headless=True)
                context = browser.new_context(
                    user_agent=("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                                "AppleWebKit/537.36 (KHTML, like Gecko) "
                                "Chrome/124.0 Safari/537.36"),
                    locale="en-US",
                )
                page = context.new_page()
                page.goto(self.url, wait_until="networkidle", timeout=self.timeout * 1000)

                # Optional scroll to reveal lazy content
                for _ in range(max(0, self.scroll_passes)):
                    page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
                    page.wait_for_timeout(800)
                    page.wait_for_load_state("networkidle")

                # Capture visible text and title
                self.text = page.evaluate("document.body ? document.body.innerText : ''") or ""
                self.title = page.evaluate("document.title") or ""

                # Include visible text from iframes too
                iframe_texts = []
                for fr in page.frames:
                    if fr is not page.main_frame:
                        try:
                            iframe_texts.append(fr.evaluate("document.body ? document.body.innerText : ''") or "")
                        except Exception:
                            pass

                browser.close()
                context.close()

                all_text = "\n\n".join([self.text] + iframe_texts)
                self.text = self._clean_text(all_text)
                return {"title": self.title.strip(), "text": self.text}

        except Exception:
            # Fallback to static HTML parse
            headers = {
                "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                               "AppleWebKit/537.36 (KHTML, like Gecko) "
                               "Chrome/124.0 Safari/537.36"),
                "Accept-Language": "en-US,en;q=0.9",
            }
            r = requests.get(self.url, headers=headers, timeout=self.timeout)
            r.encoding = r.apparent_encoding or r.encoding
            soup = BeautifulSoup(r.text, "html.parser")

            # Remove non-content tags
            for tag in soup(["script", "style", "noscript", "template"]):
                tag.decompose()

            # Title
            self.title = ""
            if soup.title and soup.title.string:
                self.title = soup.title.string.strip()
            elif (meta := soup.find("meta", property="og:title")) and meta.get("content"):
                self.title = meta["content"].strip()
            else:
                self.title = self.url

            # Text
            self.text = self._clean_text(soup.get_text(separator="\n"))
            return {"title": self.title, "text": self.text}

    @staticmethod
    def _clean_text(raw: str) -> str:
        raw = re.sub(r"[ \t]+", " ", raw)
        lines = [ln.strip() for ln in raw.splitlines()]
        lines = [ln for ln in lines if ln]
        out, last = [], ""
        for ln in lines:
            if ln != last:
                out.append(ln)
                last = ln
        return "\n".join(out).strip()


class WebsiteSummarizerAgent:
    system_prompt = (
        "You are an assistant that analyzes the contents of a website "
        "and provides a short summary, ignoring text that might be navigation related. "
        "Respond in markdown."
    )

    def __init__(self, method="ollama", model="llama3.2"):
        self.model = model
        self.endpoint = None
        if method == "ollama":
            self.endpoint = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
        else:
            # Either raise or initialize other backends here
            raise ValueError(f"Unsupported method: {method}")

    def user_prompt_for(self, website: Website) -> str:
        user_prompt = f"You are looking at a website titled {website.title}\n"
        user_prompt += (
            "The contents of this website is as follows; please provide a short summary "
            "of this website in markdown. If it includes news or announcements, then "
            "summarize these too.\n\n"
        )
        user_prompt += website.text
        return user_prompt

    def prompt_messages_for_website(self, website: Website):
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": self.user_prompt_for(website)},
        ]

    def make_summary_request(self, messages):
        if self.endpoint is None:
            raise RuntimeError("No LLM endpoint configured. Pick a supported method.")
        response = self.endpoint.chat.completions.create(model=self.model, messages=messages)
        return response.choices[0].message.content

    def summarize(self, url: str) -> str:
        website = Website(url)
        site_prompt_messages = self.prompt_messages_for_website(website)
        return self.make_summary_request(site_prompt_messages)

