"""
Browser Research Agent v2 — Streamlit UI mit Playwright
"""
import streamlit as st
from agent import run_agent

st.set_page_config(page_title="Browser Research Agent", page_icon="🔍", layout="wide")

st.title("🔍 Browser Research Agent")
st.markdown("**KI-Agent mit 4 Entscheidungs-Nodes: Query optimieren → Suchen → Seiten laden (Playwright) → Report**")
st.markdown("---")

with st.sidebar:
    st.header("🤖 Agent-Architektur")
    st.markdown("""
**4 Nodes (LangGraph):**

1. 💭 **optimize_query**
   Agent verbessert die Suchanfrage

2. 🔍 **search_and_select**
   Sucht + wählt URLs aus (Entscheidung!)

3. 📄 **fetch_pages**
   Playwright rendert JavaScript

4. 🧠 **synthesize**
   Report mit Pydantic-Validierung

---
**vs. kommerziell:**
- Perplexity AI → ähnlich, Cloud
- Manus → autonomer, teuer
- ChatGPT Browse → Bing-abhängig
- **Dieser Agent → lokal, DSGVO ✅**

---
**Grenzen:**
- Glassdoor/LinkedIn blocken auch Playwright
- Für Job-Alerts: n8n-Workflow besser
- Für Recherche: dieser Agent ✅
    """)

# Eingabe
col1, col2 = st.columns([4, 1])
with col1:
    query = st.text_input(
        "Suchanfrage",
        placeholder="z.B. 'LangGraph Tutorials Deutsch 2025' oder 'DSGVO KI Pflichten Unternehmen'",
        label_visibility="collapsed"
    )
with col2:
    start = st.button("🚀 Starten", type="primary", use_container_width=True)

# Beispiele nach Kategorien
tab1, tab2, tab3 = st.tabs(["💼 Jobs & Karriere", "🔬 Technologie", "📋 Recherche"])

with tab1:
    cols = st.columns(2)
    examples_jobs = [
        "Data Scientist Jobs Berlin remote 2025",
        "KI Automatisierer Freelance Deutschland",
        "LangGraph Entwickler Stellenangebote",
        "AI Engineer Gehalt Deutschland 2025",
    ]
    for i, ex in enumerate(examples_jobs):
        if cols[i % 2].button(ex, key=f"job_{i}", use_container_width=True):
            query = ex; start = True

with tab2:
    cols = st.columns(2)
    examples_tech = [
        "LangGraph vs n8n Vergleich Automatisierung",
        "Flowise Ollama RAG Tutorial Deutsch",
        "Pydantic AI structured outputs LLM",
        "Claude Computer Use Agentic Desktop",
    ]
    for i, ex in enumerate(examples_tech):
        if cols[i % 2].button(ex, key=f"tech_{i}", use_container_width=True):
            query = ex; start = True

with tab3:
    cols = st.columns(2)
    examples_research = [
        "DSGVO EU AI Act Compliance Pflichten 2025",
        "Firmengründung Nordzypern Vorteile Steuern",
        "Freelance Data Scientist Tagessatz Deutschland",
        "KI Weiterbildung QCG Fördermittel 2025",
    ]
    for i, ex in enumerate(examples_research):
        if cols[i % 2].button(ex, key=f"res_{i}", use_container_width=True):
            query = ex; start = True

st.markdown("---")

if start and query:
    status_placeholder = st.empty()
    status_placeholder.info(f"🤖 Starte Agent für: *{query}*")

    with st.spinner("Agent arbeitet — Playwright lädt Seiten mit JavaScript..."):
        result = run_agent(query)

    status_placeholder.empty()

    # Agent-Protokoll
    if result.get("status_log"):
        with st.expander("📋 Agent-Entscheidungsprotokoll", expanded=True):
            for line in result["status_log"]:
                if "🤖" in line:
                    st.markdown(f"**{line}**")
                elif "⚠️" in line:
                    st.warning(line)
                elif "✅" in line:
                    st.success(line)
                else:
                    st.markdown(f"&nbsp;&nbsp;&nbsp;{line}")

    if result.get("error") and not result.get("report"):
        st.error(f"❌ {result['error']}")
    elif result.get("report"):
        r = result["report"]
        st.success("✅ Recherche abgeschlossen")

        # Optimierte Suchanfrage anzeigen
        if r.get("optimierte_suchanfrage") and r["optimierte_suchanfrage"] != query:
            st.info(f"💭 **Suchanfrage optimiert zu:** *{r['optimierte_suchanfrage']}*")

        st.subheader(f"📋 {r['thema']}")
        st.info(f"💬 **Zusammenfassung:** {r['zusammenfassung']}")

        if r.get("kernpunkte"):
            st.markdown("**🔑 Kernpunkte:**")
            for punkt in r["kernpunkte"]:
                st.markdown(f"- {punkt}")

        col_a, col_b = st.columns(2)
        col_a.metric("Quellen gelesen", len(r.get("quellen", [])))
        col_b.metric("Konfidenz", r.get("confidence", "—"))

        with st.expander("🔗 Verwendete Quellen"):
            for url in r.get("quellen", []):
                st.markdown(f"- [{url[:80]}...]({url})")

        with st.expander("⚠️ Grenzen dieses Agents"):
            st.markdown("""
- **Glassdoor / LinkedIn:** Blockieren auch Playwright (Anti-Bot-Schutz)
- **Job-Alerts:** Besser mit n8n + E-Mail-Workflow (kein Scraping nötig)
- **Eignung:** Gut für offene Webseiten, Blogs, Dokumentationen, News
- **Kosten:** Nur lokale Rechenleistung, kein API-Key
            """)

        with st.expander("🔧 JSON-Rohdaten (Pydantic)"):
            st.json(r)
