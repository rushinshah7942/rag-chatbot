"""
Generic web scraper — crawls any public URL via sitemap or link-following.
For authenticated sites, pass session_cookies from the browser.
"""

import re
import time
import logging
from dataclasses import dataclass, field
from typing import Optional
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

import config

logger = logging.getLogger(__name__)


@dataclass
class Page:
    url: str
    title: str
    text: str
    section: str = ""
    source_label: str = ""
    metadata: dict = field(default_factory=dict)


class WebScraper:
    def __init__(
        self,
        root_url: str,
        url_prefix: Optional[str] = None,
        source_label: str = "",
        session_cookies: Optional[dict] = None,
        extra_headers: Optional[dict] = None,
        max_pages: int = 200,
        delay: float = config.SCRAPE_DELAY,
    ):
        self.root_url   = root_url
        self.url_prefix = url_prefix or root_url
        self.source_label = source_label or urlparse(root_url).netloc
        self.max_pages  = max_pages
        self.delay      = delay
        self._visited: set[str] = set()

        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": (
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36"
            ),
            "Accept": "text/html,application/xhtml+xml",
        })
        if extra_headers:
            self.session.headers.update(extra_headers)
        if session_cookies:
            self.session.cookies.update(session_cookies)

    # ── public ──────────────────────────────────────────────────────────

    def scrape(self) -> list[Page]:
        pages: list[Page] = []
        sitemap_urls = self._try_sitemap()

        if sitemap_urls:
            logger.info(f"Sitemap: {len(sitemap_urls)} candidate URLs")
            queue = sitemap_urls
            use_sitemap = True
        else:
            queue = [self.root_url]
            use_sitemap = False

        while queue and len(pages) < self.max_pages:
            url = queue.pop(0)
            if url in self._visited:
                continue
            self._visited.add(url)

            raw, page = self._fetch(url)
            if page:
                pages.append(page)
                logger.info(f"[{len(pages)}] {url}")
                if not use_sitemap and raw:
                    for link in self._links(url, raw):
                        if link not in self._visited:
                            queue.append(link)

            time.sleep(self.delay)

        logger.info(f"Done: {len(pages)} pages from {self.root_url}")
        return pages

    def scrape_single(self, url: str) -> Optional[Page]:
        _, page = self._fetch(url)
        return page

    # ── internals ────────────────────────────────────────────────────────

    def _fetch(self, url: str) -> tuple[Optional[str], Optional[Page]]:
        try:
            r = self.session.get(url, timeout=config.SCRAPE_TIMEOUT)
            if r.status_code != 200:
                logger.warning(f"HTTP {r.status_code}: {url}")
                return None, None
            page = self._parse(url, r.text)
            return r.text, page
        except Exception as e:
            logger.warning(f"Fetch error {url}: {e}")
            return None, None

    def _parse(self, url: str, html: str) -> Optional[Page]:
        soup = BeautifulSoup(html, "html.parser")

        for tag in soup.find_all(["nav", "footer", "script", "style", "noscript"]):
            tag.decompose()
        for tag in soup.find_all(class_=re.compile(r"nav|sidebar|breadcrumb|toc|cookie|banner|header", re.I)):
            tag.decompose()

        title = ""
        if soup.title:
            title = soup.title.get_text(strip=True)
        if not title and (h1 := soup.find("h1")):
            title = h1.get_text(strip=True)

        body = (
            soup.find("main")
            or soup.find("article")
            or soup.find(class_=re.compile(r"content|article|doc|body", re.I))
            or soup.body
        )
        if not body:
            return None

        text = body.get_text(separator="\n", strip=True)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        if len(text) < 100:
            return None

        section = self._section(url)
        return Page(
            url=url,
            title=title,
            text=text,
            section=section,
            source_label=self.source_label,
            metadata={"url": url, "title": title, "section": section, "source": self.source_label},
        )

    def _links(self, base: str, html: str) -> list[str]:
        soup = BeautifulSoup(html, "html.parser")
        seen: set[str] = set()
        links: list[str] = []
        for a in soup.find_all("a", href=True):
            href = urljoin(base, a["href"]).split("#")[0].split("?")[0]
            if href.startswith(self.url_prefix) and href not in seen:
                seen.add(href)
                links.append(href)
        return links

    def _try_sitemap(self) -> list[str]:
        parsed = urlparse(self.root_url)
        base = f"{parsed.scheme}://{parsed.netloc}"
        for candidate in [f"{base}/sitemap.xml", f"{base}/sitemap_index.xml"]:
            try:
                r = self.session.get(candidate, timeout=config.SCRAPE_TIMEOUT)
                if r.status_code == 200 and "<loc>" in r.text:
                    return self._parse_sitemap(r.text)
            except Exception:
                continue
        return []

    def _parse_sitemap(self, xml: str) -> list[str]:
        soup = BeautifulSoup(xml, "xml")
        urls: list[str] = []
        for sitemap in soup.find_all("sitemap"):
            loc = sitemap.find("loc")
            if loc:
                try:
                    r = self.session.get(loc.text.strip(), timeout=config.SCRAPE_TIMEOUT)
                    if r.status_code == 200:
                        urls.extend(self._parse_sitemap(r.text))
                except Exception:
                    pass
        for loc in soup.find_all("loc"):
            u = loc.text.strip()
            if u.startswith(self.url_prefix):
                urls.append(u)
        return urls

    def _section(self, url: str) -> str:
        parts = [p for p in urlparse(url).path.split("/") if p]
        return parts[-2] if len(parts) >= 2 else (parts[-1] if parts else "")
