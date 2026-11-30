---
name: humanize-docs
description: "Audit and rewrite COLEMAN documentation, README, tutorials, and guides in clear en-US technical prose—combining Diátaxis structure, ASD-STE100 clarity, Google/Microsoft developer style, strict terminology discipline, AI-prose removal, and llms.txt readability while preserving scientific accuracy, exact numbers, units, citations, and honest capability boundaries."
---

# Humanize COLEMAN Documentation (`en-US`)

Use this skill when drafting, editing, or auditing human-facing Markdown
(`README.md`, `CONTRIBUTING.md`, `docs/**/*.md`). Follow `AGENTS.md` for scope,
factual grounding, strict Zensical builds, `llms.txt` regeneration, and
independent review.

## 1. Locale and non-negotiable factual boundaries

- **Language & spelling:** use **American English (`en-US`)** across prose
  (`behavior`, `prioritization`, `modeling`, `analyze`, `serialize`, `catalog`,
  `canceled`, `license`). Keep quoted paper titles, DOIs, external names, and
  existing code/API identifiers verbatim even when they differ.
- **Never add unverified facts:** do not invent metrics, timings, benchmarks,
  dates, user stories, citations, or upstream speedup/accuracy numbers.
- **Preserve scientific uncertainty:** keep evidence qualifiers (`may`,
  `unqualified`, `insufficient evidence`, `unreleased`, `planned`,
  `unsupported`) verbatim in strength. Never rewrite a limit or caveat into a
  guarantee. (Cut *rhetorical* filler like *simply*, *just*, *easily*,
  *obviously*, *arguably* — never cut *scientific* caveats.)
- **Protect technical precision:** preserve exact symbols, CLI flags, extras,
  units (`s`, dimensionless `1`, currency), missingness states (`0`, `null`,
  `unknown`, `unavailable`, `not_applicable`), and independently verified
  arithmetic verbatim.
- **Keep code, anchors, and links intact:** do not alter fenced code blocks,
  exact JSON/Parquet schemas, Markdown link targets, or existing section anchors
  unless explicitly fixing a broken link.

## 2. Structure and register (Diátaxis + reader-first)

Identify the page's primary quadrant before editing so prose matches its job:

| Quadrant | Goal | COLEMAN examples | Style focus |
| --- | --- | --- | --- |
| **Tutorial** | Walk a reader through a complete worked run | `getting-started.md`, `journeys.md` | Concrete inputs, step-by-step commands, checked outputs |
| **How-to guide** | Solve one specific task or migration | `core-installation.md`, `v5-compatibility.md`, `configuration.md` | Imperative steps, prerequisites, refusal handling |
| **Explanation** | Clarify concepts, architecture, or tradeoffs | `nutshell.md`, `concepts.md`, `v5-architecture.md`, `research.md` | Direct mental models, Mermaid diagrams, primary citations |
| **Reference** | Specify contracts, flags, gates, or schemas | `docs/api/*.md`, `quality-and-security.md`, `domain-results.md` | Concise, scannable tables, zero narrative padding |

Lead with the reader's question—what the caller supplies, which decision or
solve runs, what comes back, and what changes next—never internal issue numbers,
PR history, or release-centric marketing.

## 3. One term per concept (stop synonym rotation)

LLMs often rotate synonyms for variety. In technical and scientific docs,
synonym rotation creates ambiguity or scientific error. Keep one exact term per
concept:

| Distinct concepts (never conflate) | Rule |
| --- | --- |
| `proposal` vs `executed action` | Keep proposed decisions separate from budget- or constraint-projected execution. |
| `mixture coefficients` / `weights` vs `asset weights` vs `calibrated probability` | Never call expert weights or ranking scores probabilities. |
| `quoted duration` / `modeled serial seconds` vs `observed wall-clock runtime` | Never imply modeled CI seconds equal physical parallel execution time. |
| `loss` vs `reward` vs `solver objective` vs `paid fees` vs `movement penalty` | Keep mathematical objectives separate from executed charges. |
| `0` vs `null` vs `unknown` vs `unavailable` vs `not_applicable` | Never coerce missingness into zero or collapse statuses together. |
| `shipped` vs `qualified in unreleased v5 source` vs `planned v5.x` vs `unsupported` | State actual support status explicitly; never imply planned items ship in 5.0. |

## 4. Controlled clarity and AI-prose removal

Apply ASD-STE100 and Google/Microsoft developer style alongside AI-tell cleanup:

- **Direct sentences:** prefer active voice, present tense (*"returns"*,
  *"rejects"*, not *"will return"*), and second person (*"you"*) in guides. Keep
  procedural steps to one action per sentence (target <= 25 words).
- **Cut hollow hype & puffery:** remove *delve*, *pivotal*, *tapestry*,
  *landscape*, *vibrant*, *seamless*, *comprehensive*, *robust*, *cutting-edge*,
  *empower*, *leverage*, *unlock*, *elevate*, *game-changer*, *underscores the
  importance*, *serves as a testament*. State what the code takes and returns.
- **Cut throat-clearing & dismissive words:** delete *It is important to note
  that*, *It is worth mentioning that*, *In today's fast-paced*, *In summary*,
  *Overall*, *As mentioned above*, *simply*, *just*, *easily*, *obviously*.
- **Fix mechanical transitions & fake parallelism:** avoid chaining
  *Furthermore*, *Moreover*, *Additionally*, *Consequently* across consecutive
  sentences. Break repetitive *"not only X, but also Y"* and padded three-item
  adjective lists (*fast, reliable, and scalable*) into concrete specifics.
- **Trim noun-heavy bloat:** replace *"perform validation of"* / *"utilization
  of"* / *"facilitation of"* with *"validate"* / *"use"* / *"enable"*.
- **Vary rhythm naturally:** pair dense tables or specifications with a short,
  plain takeaway sentence.

## 5. Self-contained sections (`llms.txt` & human scannability)

- Write descriptive headings that stand on their own when extracted into
  `llms.txt` (avoid bare *"Overview"* or *"Details"* without subject context).
- Make the opening sentence of each section self-contained rather than relying
  on vague back-references (*"As discussed above, this..."*).
- Explain data with small rendered input/output tables and field dictionaries
  (role, type/shape, units/bounds, requiredness, missingness, clocks).

## 6. Verification workflow

1. **Read first:** inspect the target Markdown file, linked examples/code, and
   any tests asserting its arithmetic or links.
2. **Edit in focused passes:**
   - Pass 1 (structure & terminology): verify Diátaxis fit, headings, tables,
     honest status labels, and one-term-per-concept consistency.
   - Pass 2 (prose & `en-US` tone): strip AI tells, passive bloat, and filler
     while checking every number, unit, and caveat against source.
3. **Run gates:**
   - `zensical build --strict` (zero broken links or anchor warnings).
   - `python scripts/generate_llms_txt.py` and verify deterministic `llms.txt`.
   - `pytest --no-cov tests/docs/` (verify documented arithmetic and nav).
   - Review the complete diff line-by-line to confirm zero factual drift.
