"""Add the verified public arXiv link once, preserving unrelated README edits."""

import base64
import json
import os
import re
import subprocess
from collections import defaultdict
from html.parser import HTMLParser
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

SITE = "https://hea1or.github.io/PER/"
SOURCE = "https://raw.githubusercontent.com/HEA1OR/HEA1OR.github.io/master/PER/index.html"
README = "repos/HEA1OR/PER/contents/README.md"
TITLE = "PER: Learning Active Perception for Bimanual Manipulation via Role and Viewpoint Prediction"
AUTHORS = ["Wenjiang Xu", "Yanan Hao", "Pengfei Yi", "Yingjie Ma", "Wanting Li"]
PROJECT = f"**[Project page]({SITE})**"
PAPER = f"**[Paper (PDF)]({SITE}PER.pdf)**"
ARXIV = re.compile(r"https://arxiv\.org/abs/[0-9]{2}(?:0[1-9]|1[0-2])\.[0-9]{5}")


class Page(HTMLParser):
    def __init__(self, url):
        super().__init__()
        self.links = set()
        self.meta = defaultdict(list)
        request = Request(url, headers={"User-Agent": f"PER-Link-Checker/1.0 (+{SITE})"})
        with urlopen(request, timeout=25) as response:
            if response.status != 200 or response.geturl() != url:
                raise ValueError("Unexpected publication URL or response")
            self.feed(response.read().decode("utf-8"))
        self.close()

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "a" and ARXIV.fullmatch(attrs.get("href") or ""):
            self.links.add(attrs["href"])
        if tag == "meta" and attrs.get("name"):
            self.meta[attrs["name"]].append(" ".join((attrs.get("content") or "").split()))


def publication():
    links = set()
    for url in (SITE, SOURCE):
        try:
            links.update(Page(url).links)
        except (URLError, TimeoutError) as error:
            print(f"Could not reach {url}: {error}")
            if url == SOURCE and not links:
                raise
    if not links:
        return None
    if len(links) != 1:
        raise ValueError("Multiple candidate papers on the project page")
    url = links.pop()
    meta = Page(url).meta
    authors = [" ".join(reversed(name.split(", "))) for name in meta["citation_author"]]
    if meta["citation_title"] != [TITLE] or authors != AUTHORS:
        raise ValueError("The public title or author list does not match PER")
    return url


def readme():
    data = json.loads(subprocess.check_output(["gh", "api", README + "?ref=main"]))
    return data["sha"], base64.b64decode(data["content"]).decode("utf-8")


def update():
    url = publication()
    sha, current = readme()
    nav = f"{PROJECT} · {PAPER}"
    if not url:
        if current.count(nav) != 1:
            raise ValueError("Unexpected README navigation")
        return "Verified the project and PDF links. Waiting for the public arXiv link."

    linked = f"{PROJECT} · **[arXiv]({url})** · {PAPER}"
    if linked not in current:
        if current.count(nav) != 1 or url in current or "[arxiv]" in current.lower():
            raise ValueError("README navigation changed. Review before updating.")
        payload = {
            "message": "Link the PER preprint on arXiv",
            "content": base64.b64encode(current.replace(nav, linked).encode()).decode(),
            "sha": sha,
            "branch": "main",
        }
        subprocess.run(["gh", "api", "-X", "PUT", README, "--input", "-", "--silent"],
                       input=json.dumps(payload).encode(), check=True)
    _, remote = readme()
    if remote.count(linked) != 1 or remote.count(url) != 1:
        raise ValueError("Could not verify the published README")
    with Path(os.environ["GITHUB_OUTPUT"]).open("a") as output:
        print("verified=true", file=output)
    return f"Verified [PER on arXiv]({url}) in the [README](https://github.com/HEA1OR/PER#readme)."


if __name__ == "__main__":
    summary = update()
    print(summary)
    Path(os.environ["GITHUB_STEP_SUMMARY"]).write_text(summary + "\n", encoding="utf-8")
