"""
Browser Research Agent v2 — mit Playwright
LangGraph + Pydantic + DuckDuckGo + Playwright (JS-Rendering)

Verbesserungen gegenüber v1:
- Playwright rendert JavaScript → Stepstone, LinkedIn lesbar
- Query-Optimierung: Agent verbessert die Suchanfrage zuerst
- Universell einsetzbar: Jobs, Recherche, Marktanalyse, Neuigkeiten
- Bessere Content-Extraktion mit Fallback

Vergleich mit kommerziellen Tools:
- Perplexity AI: ähnliches Konzept, aber Cloud/closed-source
- Manus: autonomer Agent, teuer, US-Cloud
- Tavily: such-API für LLMs, kostenpflichtig
- Dieser Agent: lokal, DSGVO-konform, anpassbar
"""

import json
import re
import time
from typing import Optional, List
from typing_extensions import TypedDict
from pydantic import BaseModel, Field
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, END
from ddgs import DDGS
from bs4 import BeautifulSoup
from playwright.sync_api import sync_playwright
import requests


# ── Pydantic Output-Schemas ───────────────────────────────────────────────────

class ResearchReport(BaseModel):
    thema: str
    optimierte_suchanfrage: str = Field(description="Wie der Agent die Suche optimiert hat")
    zusammenfassung: str = Field(description="3-5 Sätze Kernaussagen")
    kernpunkte: List[str] = Field(description="5-8 wichtigste Punkte")
    quellen: List[str] = Field(description="Verwendete URLs")
    confidence: str = Field(description="hoch | mittel | niedrig")


# ── Agent State ───────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    query: str
    optimized_query: str
    search_results: List[dict]
    selected_urls: List[str]
    page_contents: List[str]
    report: Optional[dict]
    error: Optional[str]
    status_log: List[str]


# ── Tools ─────────────────────────────────────────────────────────────────────

def web_search(query: str, max_results: int = 10) -> List[dict]:
    """DuckDuckGo — kein API-Key nötig."""
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))
        return [{"title": r.get("title", ""), "url": r.get("href", ""),
                 "snippet": r.get("body", "")} for r in results]
    except Exception:
        return []


def fetch_with_playwright(url: str, max_chars: int = 4000) -> str:
    """Playwright — rendert JavaScript, liest dynamische Seiten."""
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            ctx = browser.new_context(
                user_agent="Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                           "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
            )
            page = ctx.new_page()
            page.goto(url, wait_until="domcontentloaded", timeout=15000)
            time.sleep(2)  # JS rendern lassen
            html = page.content()
            browser.close()

        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header",
                          "aside", "iframe", "noscript"]):
            tag.decompose()

        # Hauptinhalt bevorzugen
        main = soup.find("main") or soup.find("article") or \
               soup.find(id=re.compile(r"content|main|article", re.I)) or \
               soup.find(class_=re.compile(r"content|main|article|post|job", re.I))
        text_source = main if main else soup

        text = " ".join(text_source.get_text(separator=" ").split())
        return text[:max_chars]

    except Exception as e:
        # Fallback: einfaches requests
        try:
            r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=8)
            soup = BeautifulSoup(r.text, "html.parser")
            for tag in soup(["script", "style", "nav", "footer"]):
                tag.decompose()
            return " ".join(soup.get_text(separator=" ").split())[:max_chars]
        except Exception as e2:
            return f"[Nicht ladbar: {e2}]"


# ── Nodes ─────────────────────────────────────────────────────────────────────

def optimize_query(state: AgentState) -> AgentState:
    """Node 1: Agent optimiert die Suchanfrage für bessere Ergebnisse."""
    log = state.get("status_log", [])
    log.append(f"💭 Optimiere Suchanfrage...")

    llm = ChatOllama(model="llama3.2", temperature=0)

    prompt = f"""Du bist ein Search-Optimierungs-Agent. Konvertiere diese natürlichsprachliche Anfrage
in eine optimierte Suchanfrage für DuckDuckGo (max. 8-10 Wörter, auf Deutsch oder Englisch je nach Kontext):

Anfrage: "{state['query']}"

Antworte NUR mit der optimierten Suchanfrage als einfachen Text, keine Erklärungen.
Beispiel: 'Data Scientist KI Jobs Berlin remote 2025 site:stepstone.de OR site:linkedin.com'"""

    response = llm.invoke([HumanMessage(content=prompt)])
    optimized = response.content.strip().strip('"').strip("'")

    log.append(f"   → Optimiert zu: '{optimized}'")
    return {**state, "optimized_query": optimized, "status_log": log}


def search_and_select(state: AgentState) -> AgentState:
    """Node 2: Suchen + Agent wählt relevante URLs aus."""
    log = state.get("status_log", [])
    query = state.get("optimized_query") or state["query"]
    log.append(f"🔍 Suche: '{query}'")

    results = web_search(query, max_results=10)
    log.append(f"   → {len(results)} Ergebnisse")

    if not results:
        return {**state, "error": "Keine Suchergebnisse", "status_log": log}

    llm = ChatOllama(model="llama3.2", temperature=0)
    results_text = "\n".join(
        [f"{i+1}. {r['title']}\n   {r['url']}\n   {r['snippet'][:150]}"
         for i, r in enumerate(results)]
    )

    prompt = f"""Du bist ein Research-Agent. Wähle die 3-4 besten URLs für:
"{state['query']}"

Ergebnisse:
{results_text}

Kriterien:
- Direkter Inhalt zum Thema (keine Startseiten)
- Keine Login-Pflicht-Seiten (vermeide direkte Login-URLs)
- Bevorzuge bekannte, seriöse Quellen

Antworte NUR mit einer JSON-Liste der Nummern, z.B.: [1, 3, 7]"""

    response = llm.invoke([HumanMessage(content=prompt)])
    raw = response.content.strip()

    try:
        numbers = json.loads(re.search(r'\[[\d,\s]+\]', raw).group())
        selected = [results[n-1]["url"] for n in numbers if 1 <= n <= len(results)]
    except Exception:
        selected = [r["url"] for r in results[:3]]

    log.append(f"🤖 Agent wählt {len(selected)} URLs:")
    for url in selected:
        log.append(f"   → {url[:70]}...")

    return {**state, "search_results": results, "selected_urls": selected, "status_log": log}


def fetch_pages(state: AgentState) -> AgentState:
    """Node 3: Seiten laden — Playwright für JS-Rendering."""
    if state.get("error"):
        return state

    log = state.get("status_log", [])
    contents = []

    for url in state["selected_urls"]:
        log.append(f"📄 Playwright lädt: {url[:60]}...")
        content = fetch_with_playwright(url)
        char_count = len(content)
        if char_count < 200:
            log.append(f"   ⚠️ Wenig Inhalt ({char_count} Zeichen) — möglicherweise blockiert")
        else:
            log.append(f"   ✅ {char_count} Zeichen extrahiert")
        contents.append(f"Quelle: {url}\n\n{content}")

    return {**state, "page_contents": contents, "status_log": log}


def synthesize(state: AgentState) -> AgentState:
    """Node 4: Synthese — Agent erstellt strukturierten Report."""
    if state.get("error"):
        return state

    log = state.get("status_log", [])
    log.append("🧠 Synthesiere Ergebnisse...")

    llm = ChatOllama(model="llama3.2", temperature=0)
    combined = "\n\n---\n\n".join(state["page_contents"])

    prompt = f"""Du bist ein Research-Agent. Erstelle einen Report zum Thema:
"{state['query']}"

Quellen:
{combined[:7000]}

Antworte NUR mit validem JSON (kein Markdown):
{{
  "thema": "{state['query'][:100]}",
  "optimierte_suchanfrage": "{state.get('optimized_query', state['query'])[:100]}",
  "zusammenfassung": "3-5 konkrete Sätze zu den wichtigsten Erkenntnissen aus den Quellen",
  "kernpunkte": [
    "Erster wichtiger Fakt aus den gelesenen Quellen",
    "Zweiter wichtiger Fakt",
    "Dritter Fakt",
    "Vierter Fakt",
    "Fünfter Fakt"
  ],
  "quellen": {json.dumps(state['selected_urls'])},
  "confidence": "hoch"
}}

Wähle für confidence NUR EINES: hoch, mittel oder niedrig.
Schreibe die Kernpunkte als konkrete Fakten aus den Quellen, nicht als Beschreibungen.

JSON:"""

    response = llm.invoke([HumanMessage(content=prompt)])
    raw = response.content.strip()
    if "```" in raw:
        m = re.search(r'\{[\s\S]*\}', raw)
        raw = m.group() if m else raw

    try:
        data = json.loads(raw)
        validated = ResearchReport(**data)
        log.append(f"✅ Report erstellt (confidence: {validated.confidence})")
        return {**state, "report": validated.model_dump(), "status_log": log}
    except Exception as e:
        log.append(f"⚠️ Validierungsfehler: {e} — verwende Rohtext")
        return {**state, "report": {"thema": state["query"],
                "zusammenfassung": "Extraktion fehlgeschlagen",
                "kernpunkte": [], "quellen": state["selected_urls"],
                "confidence": "niedrig", "optimierte_suchanfrage": "",
                "raw": raw}, "status_log": log}


# ── Graph ─────────────────────────────────────────────────────────────────────

def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("optimize_query", optimize_query)
    graph.add_node("search_and_select", search_and_select)
    graph.add_node("fetch_pages", fetch_pages)
    graph.add_node("synthesize", synthesize)

    graph.set_entry_point("optimize_query")
    graph.add_edge("optimize_query", "search_and_select")
    graph.add_edge("search_and_select", "fetch_pages")
    graph.add_edge("fetch_pages", "synthesize")
    graph.add_edge("synthesize", END)
    return graph.compile()


def run_agent(query: str) -> AgentState:
    app = build_graph()
    return app.invoke({
        "query": query, "optimized_query": "", "search_results": [],
        "selected_urls": [], "page_contents": [], "report": None,
        "error": None, "status_log": [],
    })


if __name__ == "__main__":
    import sys
    query = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "KI Jobs Berlin remote"
    result = run_agent(query)
    print("\n".join(result["status_log"]))
    if result.get("report"):
        r = result["report"]
        print(f"\n{'='*60}\n📋 {r['thema']}\n{'='*60}")
        print(f"🔎 Suchanfrage optimiert zu: {r.get('optimierte_suchanfrage','')}")
        print(f"\n💬 {r['zusammenfassung']}")
        print("\n🔑 Kernpunkte:")
        for p in r.get("kernpunkte", []):
            print(f"   • {p}")
        print(f"\n🔗 Quellen: {len(r['quellen'])} · 🎯 Konfidenz: {r['confidence']}")
