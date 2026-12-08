# GraphRAG layer 2: relation schema derived from disclosure requirements

Derives the layer 2 relation types (`graphrag_layer2_spec.md` §3) from the rules that decide what a 10-K/10-Q/8-K must contain, instead of from examples. Sources checked 2026-12-07.

## 1. Method

**Premise 1.** Mandated filing content comes from a list that can be enumerated: Form 10-K / 10-Q item lists, which point to Regulation S-K items (17 CFR 229) and Regulation S-X (17 CFR 210, financial statements); Form 8-K Items 1.01–9.01; US GAAP (FASB ASC) note disclosures.
**Premise 2.** Layer 2 stores only *relations*: a link between the filer and another identifiable entity (or a taxonomy node such as a risk category). It skips anything layer 1 already holds in structured form (`docs/data/graph_rag_model.md`: XBRL members of 10 key axes incl. `MajorCustomersAxis`, `BusinessAcquisitionAxis`, equity-method investee, `LegalEntityAxis`, `IndividualAxis`, `LitigationCaseAxis`, `CounterpartyNameAxis`; 8-K item codes; exhibit index references; SEC header co-registrants). Silver also holds DEI cover/auditor facts that layer 1 does not turn into edges yet (`L1-cand`).

Per requirement:
- **Q1** Does it describe a link between the filer and another identifiable entity? No → attribute, excluded. Yes → note **naming**: `M` = the text requires the other party's identity, `P` = the link is required but naming it is optional (yield depends on filer practice).
- **Q2** Is the link already structured in layer 1? `L1` = yes; `L1-part` = only for XBRL-tagged members (layer 2 adds names/links found only in text); `L1-cand` = can be built deterministically (no LLM), not built yet; `no`.
- **Q3** Other end's type and the filer's role → triple (subject type, predicate, object type).

**Merge rule.** Requirements that give the same triple (same role, same end types) become one relation type; differences go into qualifiers (`kind`, `status`, dates, amounts).

**What this guarantees.** Non-overlap: every relation type comes from a different (role, range) pair after merging, and links routed to L1 are excluded. Completeness: holds only for *mandated* links, and only because every row of the enumerated requirement list is visible in §2 (rows that are excluded or routed to L1 included). Voluntary text (8-K 7.01/8.01, press releases, extra MD&A narrative) is not covered by any requirement. It is tested by measurement, not proof: the share of hand-annotated links that fit no relation type (`OTHER` rate in the recall set, spec §6).

**Verification column (V).** `V` = requirement text fetched and read (eCFR versioner API, 2026-12-03 edition; SEC form PDFs). `S` = secondary source only (Big-4 guide or search summary; ASC text is behind a login). `U` = not verified, from general knowledge: treat as open. The human eCFR pages (links below) redirect bots to a captcha, so the text was read through `https://www.ecfr.gov/api/versioner/v1/full/2026-12-03/title-17.xml?part=229&section=229.N`.

## 2. Derivation table

Columns: id, requirement, source, Q1 (naming), Q2, Q3 triple, relation, V. `Filer` = the registrant; `Org` = Company node incl. government bodies, banks, funds, audit firms.

### 2.1 Regulation S-K (10-K/10-Q via form items)

| id | Requirement (paraphrase) | Src | Q1 | Q2 | Q3 | Relation | V |
|---|---|---|---|---|---|---|---|
| K101a | General development: material bankruptcy, merger, acquisition/disposition of assets outside ordinary course (101(a)(1)(ii)–(iv)) | [k101] | Y (P) | L1-part (acquisitions axis) | Filer → acquired/divested Company/Segment/Product | ACQUIRED, DIVESTED | V |
| K101c1i-a | Products/services, revenue activities | [k101] | Y (M: own products) | L1-part (`ProductOrServiceAxis`) | Filer → Product | OFFERS | V |
| K101c1i-b | Dependence on key customers incl. governmental customers | [k101] | Y (P) | L1-part (customer axis, often anonymous) | Org → Filer, buyer | CUSTOMER_OF | V |
| K101c1ii | Development status, market trends, competitive conditions | [k101] | Y (P) | no | Filer ↔ Company | COMPETES_WITH | V |
| K101c1iiiA | Sources and availability of raw materials | [k101] | Y (P) | no | Company → Filer, seller | SUPPLIER_OF | V |
| K101c1iiiB | Patents, trademarks, licenses, franchises, concessions held | [k101] | Y (P; own patents = attribute) | no | Filer → Agreement (license/franchise/concession; counterparty party too) | PARTY_TO | V |
| K101c1iv | Business subject to renegotiation/termination at the Government's election | [k101] | Y (P) | no | Org (gov.) → Filer, buyer | CUSTOMER_OF (kind=government) | V |
| K101c1v | Seasonality | [k101] | N | – | – | excluded | V |
| K101c2i | Effects of government regulation incl. environmental | [k101] | N (laws, not counterparties; regulators may be named) | – | Org (gov.) → Filer when named | EXPOSED_TO (regulatory codes); REGULATED_BY when a regulator is named (O4) | V |
| K101c2ii | Human capital | [k101] | N | – | – | excluded | V |
| K101e | Available information, website | [k101] | N | – | – | excluded | V |
| K102 | Location and character of principal properties, segment using them, how held | [k102] | Y (M: location) | L1-part (geographic axis = revenue/assets, not properties) | Filer → Geography | OPERATES_IN (kind=property) | V |
| K103a | Material pending legal proceedings: court, date, principal parties, facts, relief | [k103] | Y (M) | L1-part (`LitigationCaseAxis`) | Filer/Org/Person → LegalCase, role | PARTY_TO | V |
| K103c1 | Bankruptcy/receivership of filer or significant subsidiary | [k103] | Y (M) | no | Filer → LegalCase | PARTY_TO (kind=bankruptcy) | V |
| K103c2 | Proceedings where a director, officer, affiliate or >5% holder is adverse | [k103] | Y (M) | no | Person/Org → LegalCase (adverse) | PARTY_TO | V |
| K103c3 | Environmental proceedings (gov. party, ≥ $300k threshold option) | [k103] | Y (M) | no | Filer, Org (gov.) → LegalCase | PARTY_TO (kind=environmental) | V |
| K104 | Mine safety (Exhibit 95) | [k104] | N (violation counts per mine) | – | – | excluded | V |
| K105 | Risk factors under subcaptions | [k105] | Y (taxonomy node, not an entity) | no | Filer → RiskCategory | EXPOSED_TO | V |
| K106b | Cyber risk processes; *whether* third-party assessors used; third-party provider risk | [k106] | N (asks whether, not who) | – | – | EXPOSED_TO (cyber) | V |
| K201a | Market for common equity, exchange | [k201] | Y (M: exchange) | L1-cand (DEI `SecurityExchangeName`) | Filer → Org (exchange) | layer 1 | V (DEI tag U) |
| K201d | Equity compensation plan table | [k201] | N | – | – | excluded | V |
| K201e | Performance graph vs. peer issuers (identity of peers required) | [k201] | Y (M) | no | Filer ↔ Company | not in corpus: Instr. 7, required only in annual report to holders | V |
| K202b10 | Debt securities: name of trustee, material relationship (10-K Ex. 4(vi)) | [k202] | Y (M) | no | Org (trustee) → Agreement (indenture) | PARTY_TO (role=trustee) | V |
| K303 | MD&A: liquidity, capital resources, off-balance-sheet financing, arrangements with unconsolidated entities | [k303] | Y (P) | no | Org → Filer (lender); Filer → Company (unconsolidated) | LENDER_TO, INVESTS_IN, GUARANTEES | V |
| K304 | Changes in / disagreements with accountants (also 8-K 4.01) | [k304] | Y (M) | L1-cand (DEI `AuditorName`, current auditor) | Org (auditor) → Filer | layer 1 (AUDITED_BY) | V |
| K305 | Market risk (rates, FX, commodities) | [k305] | N (no counterparties required) | – | – | EXPOSED_TO (market codes) | V |
| K308 | ICFR report, auditor attestation | [k308] | Y (M via audit report) | L1-cand (DEI auditor tags) | Org → Filer | layer 1 (AUDITED_BY) | V |
| K401ab | Directors, executive officers: names, positions, term | [k401] | Y (M) | L1-part (`IndividualAxis`, no titles) | Person → Filer | DIRECTOR_OF, OFFICER_OF | V |
| K401d | Family relationships among directors/officers | [k401] | Y (M; usually "none") | no | Person ↔ Person | FAMILY_OF (see O2) | V |
| K401e1 | 5-year business experience: named employers, whether parent/subsidiary/affiliate | [k401] | Y (M) | no | Person → Company (past role) | OFFICER_OF (status=past; role) | V |
| K401e2 | Other public-company directorships (5 years) | [k401] | Y (M) | no | Person → Company | DIRECTOR_OF | V |
| K402 | Executive compensation; (b)(2)(xiv) benchmark component companies | [k402] | Y (M: NEOs; P: peers) | no | Person → Filer; Filer ↔ Company | OFFICER_OF; peers not in corpus (proxy) | V |
| K403 | >5% beneficial owners (name, shares, %); management ownership | [k403] | Y (M) | no | Org/Person → Filer, holder | INVESTS_IN (kind=beneficial_owner) | V |
| K404a | Related-person transactions > $120k: name, basis, interest, amount | [k404] | Y (M) | no | Person/Org → Filer | RELATED_PARTY_OF | V |
| K405 | Delinquent Section 16(a) reports | [k405] | N (person attribute) | – | – | excluded | V |
| K406 | Code of ethics | [k406] | N | – | – | excluded | V |
| K407a,c3,d4-5 | Director independence, committee members, audit committee financial expert | [k407] | Y (M) | no | Person → Filer | DIRECTOR_OF (qualifiers: independent, committee) | V |
| K407e3iii | Compensation consultants' role | [k407] | Y (M) | no | Org → Filer | not in corpus: not in 10-K Items 10/11 | V |
| K407e4 | Compensation committee interlocks | [k407] | Y (M) | no | Person → Company | DIRECTOR_OF / OFFICER_OF | V |
| K408a | Director/officer adopted or terminated 10b5-1 plan: name, title (10-Q II.5, 10-K 9B) | [k408] | Y (M) | no | Person → Filer | OFFICER_OF / DIRECTOR_OF (title) | V |
| K601b2 | Plan of acquisition/reorganization exhibit | [k601] | Y (M in exhibit title) | L1-part (exhibit index text in Silver `exhibits`, not graph) | Filer → Company | ACQUIRED, DIVESTED | V |
| K601b4 | Indentures, instruments defining holders' rights | [k601] | Y (M: trustee) | L1-part (exhibit index) | Org → Agreement | PARTY_TO | V |
| K601b10 | Material contracts: (ii)(A) with directors/officers; (B) contracts the business depends on (major sale/purchase, license); (C) PP&E > 15%; (D) material leases; (iii) compensation plans | [k601] | Y (M: parties in contract) | L1-part (exhibit index) | Filer/Org/Person → Agreement; typed: CUSTOMER_OF, SUPPLIER_OF, LENDER_TO | PARTY_TO (+ typed) | V |
| K601b21 | Subsidiaries list, jurisdiction, DBA names (Exhibit 21) | [k601] | Y (M) | L1-part (`LegalEntityAxis`); L1-cand (parse EX-21, not ingested) | Company → Filer | SUBSIDIARY_OF | V |
| K601b22 | Subsidiary guarantors/issuers of guaranteed securities | [k601] | Y (M) | L1-cand (Exhibit 22 table) | Company → Agreement (security), guarantor | GUARANTEES | V |
| K701 | Unregistered sales: principal underwriters; purchasers or class (10-Q II.2) | [k701] | Y (M underwriters; purchasers named *or* class) | no | Org → Filer equity; Org → Agreement | INVESTS_IN (kind=private_placement), PARTY_TO (role=underwriter) | V |
| K703 | Issuer repurchases | [f10q] | N | – | – | excluded | V |
| K1200 | Oil and gas (1201–1208): reserves, properties, acreage | [k1201] | Y (location) | no | Filer → Geography | OPERATES_IN | V (headings 1201, 1202, 1208 only) |
| K1300 | Mining properties (1300–1305): location, rights, previous operators | [k1304] | Y (M location; previous operators "insofar as known") | no | Filer → Geography | OPERATES_IN | V |
| K1400 | Bank holding companies (1401–1406): balances, loans, deposits | [k1401] | N | – | – | excluded | V (headings) |
| K1500 | Climate disclosure | – | – | – | – | not in eCFR 2026-12-03 (API 404 for 229.1500–1502) | V |
| K1100 | Regulation AB (asset-backed issuers) | [k1100] | – | – | – | out of scope (no S&P 500 operating filer) | V |

### 2.2 Form 10-K / 10-Q items without their own S-K row

| id | Requirement | Src | Q1 | Q2 | Q3 | Relation | V |
|---|---|---|---|---|---|---|---|
| F10K-1B | Unresolved staff comments | [f10k] | N | – | – | excluded | V |
| F10K-9B / F10Q-II5a | Any 8-K information not yet reported | [f10k] | inherits 8-K rows | – | – | as 8-K rows | V |
| F10K-9C | Foreign jurisdictions preventing PCAOB inspection | [f10k] | N | – | – | excluded | V |
| F10K-14 | Principal accountant fees (Schedule 14A 9(e)) | [f10k] | Y (M) | L1-cand (DEI auditor) | Org → Filer | layer 1 (AUDITED_BY, fees = qualifier) | V |
| F10K-GI-D | 10-K signed by principal officers and at least a majority of the board (names typed) | [f10k] | Y (M) | no | Person → Filer | DIRECTOR_OF, OFFICER_OF | V |
| F10K-GI-G3 | Part III (Items 10–14 = S-K 401–404, 407) may be incorporated from the proxy; executive officers (401) may sit in Part I | [f10k] | – | – | – | caveat on K401–K407 rows | V |
| F10Q-I1 | Interim financial statements (S-X 10-01) | [f10q] | via ASC rows | – | – | as ASC rows | V |
| F10Q-II3 | Defaults upon senior securities > 5% of assets: identify indebtedness | [f10q] | Y (P: lender) | no | Org → Filer | LENDER_TO (status=default) | V |

### 2.3 Form 8-K

| id | Requirement | Src | Q1 | Q2 | Q3 | Relation | V |
|---|---|---|---|---|---|---|---|
| 8K-1.01 | Material definitive agreement: date, identity of parties, material relationships, terms | [f8k] | Y (M) | L1 (item code only) | Filer/Org → Agreement; typed when kind is credit/supply/merger | PARTY_TO (+ LENDER_TO, SUPPLIER_OF, CUSTOMER_OF, ACQUIRED status=pending) | V |
| 8K-1.02 | Termination of material definitive agreement: identity of parties | [f8k] | Y (M) | L1 (code) | as 1.01 | PARTY_TO (status=terminated) | V |
| 8K-1.03 | Bankruptcy/receivership of filer or parent: proceeding, court | [f8k] | Y (M) | L1 (code) | Filer → LegalCase | PARTY_TO | V |
| 8K-1.04 | Mine safety shutdowns | [f8k] | N | – | – | excluded | V |
| 8K-1.05 | Material cybersecurity incident: nature, scope, timing, impact | [f8k] | N (no counterparty required) | L1 (code) | – | EXPOSED_TO (cyber, event) | V |
| 8K-2.01 | Completed acquisition/disposition: assets, identity of seller/buyer, relationships, consideration | [f8k] | Y (M) | L1-part (code + acquisitions axis) | Filer → Company/Segment/Product; counterparty qualifier | ACQUIRED, DIVESTED | V |
| 8K-2.02 | Results of operations | [f8k] | N | L1 (metrics) | – | excluded | V |
| 8K-2.03a | Direct financial obligation: transaction/agreement, amount, terms | [f8k] | Y (P: lender not required by text) | L1 (code) | Org → Filer | LENDER_TO | V |
| 8K-2.03b | Off-balance-sheet arrangement obligation | [f8k] | Y (P) | L1 (code) | Filer → Agreement/Company | GUARANTEES | V |
| 8K-2.04 | Triggering events accelerating an obligation | [f8k] | Y (P) | L1 (code) | Org → Filer | LENDER_TO (status=accelerated) | V |
| 8K-2.05/2.06 | Exit costs; impairments | [f8k] | N | – | – | excluded | V |
| 8K-3.01 | Delisting notice / listing transfer | [f8k] | Y (M: exchange) | L1-cand (DEI exchange) | Filer → Org | layer 1 | V |
| 8K-3.02 | Unregistered equity sales: S-K 701(a),(c)–(e), *not* (b) | [f8k] | N (purchasers/underwriters not required) | L1 (code) | – | excluded (INVESTS_IN only if voluntarily named) | V |
| 8K-3.03 | Material modification of holders' rights | [f8k] | N | – | – | excluded | V |
| 8K-4.01 | Change of certifying accountant (S-K 304) | [f8k] | Y (M) | L1 (code) + L1-cand (DEI) | Org → Filer | layer 1 (AUDITED_BY); see O5 | V |
| 8K-4.02 | Non-reliance on prior financials | [f8k] | N | – | – | excluded | V |
| 8K-5.01 | Change in control: identity of acquirer, % owned, source of funds | [f8k] | Y (M) | L1 (code) | Org/Person → Filer | INVESTS_IN (kind=control) | V |
| 8K-5.02b | Departure of PEO/PFO/PAO/NEO/director: fact and date | [f8k] | Y (M) | L1 (code), L1-part (`IndividualAxis`) | Person → Filer | OFFICER_OF / DIRECTOR_OF (end date) | V |
| 8K-5.02c | New officer: name, position, date, S-K 401(b),(d),(e) + 404(a) | [f8k] | Y (M) | L1 (code) | Person → Filer; Person → past employers; related party | OFFICER_OF, RELATED_PARTY_OF, FAMILY_OF | V |
| 8K-5.02d | New director: name, arrangement naming persons who selected them, committees, 404(a) | [f8k] | Y (M) | L1 (code) | Person → Filer; Org → Agreement (cooperation/nomination) | DIRECTOR_OF, PARTY_TO, RELATED_PARTY_OF | V |
| 8K-5.02e | Compensatory arrangements of PEO/PFO/NEO | [f8k] | N (person attribute) | – | – | excluded | V |
| 8K-5.03–5.06 | Bylaws/fiscal year, benefit plan blackout, code waivers, shell status | [f8k] | N | – | – | excluded | V |
| 8K-5.07 | Votes: directors elected, other matters (often auditor ratification) | [f8k] | Y (M directors; P auditor) | L1 (code) | Person → Filer | DIRECTOR_OF | V |
| 8K-5.08 | Shareholder director nomination deadline | [f8k] | N | – | – | excluded | V |
| 8K-6.0x | Asset-backed securities items | [f8k] | – | – | – | out of scope | V |
| 8K-7.01/8.01 | Reg FD; other events (voluntary) | [f8k] | voluntary | L1 (code) | any | OTHER-rate test | V |
| 8K-9.01 | Financial statements of acquired business (S-X 3-05), exhibits | [f8k] [sx305] | Y (M) | L1 (exhibit index) | Filer → Company | ACQUIRED | V |

### 2.4 Regulation S-X and DEI

| id | Requirement | Src | Q1 | Q2 | Q3 | Relation | V |
|---|---|---|---|---|---|---|---|
| SX3-05 | Financial statements of businesses acquired or to be acquired | [sx305] | Y (M) | no | Filer → Company | ACQUIRED | V (heading) |
| SX3-09 | Separate financial statements of significant unconsolidated subsidiaries / ≤50% investees | [sx309] | Y (M) | L1-part (investee axis) | Filer → Company | INVESTS_IN | V (heading) |
| SX4-08k | Related-party amounts on the face of statements | [sx408] | Y (P) | no | Org/Person → Filer | RELATED_PARTY_OF | V |
| SX13-01 | Guaranteed securities: description of issuers and guarantors, terms of guarantees | [sx1301] | Y (M) | no | Company (subsidiary) → Agreement (security) | GUARANTEES | V |
| DEI-aud | `AuditorName`, `AuditorFirmId`, `AuditorLocation`, required in 10-K for periods ending after 2021-12-15 | [dei] | Y (M) | L1-cand (Silver `xbrl_facts`) | Org → Filer | layer 1 (AUDITED_BY) | S |

### 2.5 US GAAP (ASC) note disclosures

| id | Requirement | Src | Q1 | Q2 | Q3 | Relation | V |
|---|---|---|---|---|---|---|---|
| A205-20-50-1 | Discontinued operations: facts and circumstances, expected manner and timing of disposal | [a205] | Y (P: buyer) | no | Filer → Segment/Company | DIVESTED | S |
| A205-20-50-4A | Continuing involvement with a disposed operation | [a205] | Y (P) | no | Company ↔ Filer (supply/sale after disposal) | CUSTOMER_OF / SUPPLIER_OF | S |
| A275-10-50-18 | Concentrations: volume with a specific customer, supplier or lender; sources of supply; markets/geographic areas | [a275] | Y (P: "general nature of the risk") | L1-part (customer axis) | Org → Filer (customer/supplier/lender); Filer → Geography | CUSTOMER_OF, SUPPLIER_OF, LENDER_TO, OPERATES_IN | S |
| A280-10-50-42 | Major customers ≥ 10% of revenue: fact, amount, segment; identity *not* required | [a280] | Y (P) | L1-part (`MajorCustomersAxis`) | Org → Filer | CUSTOMER_OF (qualifier: revenue share) | S |
| A280 segments, 50-41 geography | Reportable segments; revenue/assets by country | [a280] | Y (M) | L1 (`HAS_SEGMENT`, `OPERATES_IN`) | – | layer 1 | S |
| A323-10-50-3 | Equity method: name of each investee and % ownership | [a323] | Y (M) | L1-part (investee axis `INVESTS_IN`) | Filer → Company | INVESTS_IN (kind=equity_method, %) | S |
| A440 | Unconditional purchase obligations: nature, term | – | Y (P) | no | Company → Filer | SUPPLIER_OF | U |
| A450-20-50 | Loss contingencies: nature, estimate of possible loss | [a450] | Y (P: parties) | L1-part (`LitigationCaseAxis`) | Filer → LegalCase | PARTY_TO | S |
| A460-10-50-4 | Guarantees: nature (term, origin, trigger events, status), maximum potential payments; naming the guaranteed party not listed | [a460] | Y (P) | no | Filer → Agreement/Company | GUARANTEES | S |
| A470 | Debt: terms, maturities, covenants (lender naming not required) | – | Y (P) | L1-part (`CounterpartyNameAxis` when tagged) | Org → Filer | LENDER_TO | U |
| A606 | Revenue: disaggregation, contract balances | – | N (no counterparties) | L1 (product/geography members) | – | excluded | U |
| A715-80-50 | Multiemployer plans: legal plan name + EIN for individually significant plans | [a715] | Y (M) | no | Filer → plan | see O3 | S (paragraph number U) |
| A740 | Income taxes: jurisdictions, open years | – | N (jurisdiction = attribute) | – | – | excluded | U |
| A805-10-50-2 | Business combination: name and description of acquiree, date, % voting interests, reasons | [a805] | Y (M) | L1-part (acquisitions axis) | Filer → Company | ACQUIRED | S |
| A808-10-50-1 | Collaborative arrangements: nature and purpose, rights and obligations | [a808] | Y (P) | no | Filer, Company → Agreement (collaboration) | PARTY_TO (kind=collaboration) | U (text not fetched) |
| A810-10-50 | VIEs: nature, purpose, size, activities, financing; primary beneficiary | [a810] | Y (P) | L1-part (`LegalEntityAxis`) | Filer → Company | INVESTS_IN (kind=vie) / SUBSIDIARY_OF (consolidated) | S |
| A815 | Derivatives (counterparties not required) | – | N | – | – | excluded | U |
| A842-20-50-3 | Lessee: general description of leases, residual value guarantees, covenants | [a842] | N (lessors not required) | – | – | excluded (related-party leases → A850) | S |
| A850-10-50-1 | Related parties: nature of relationship, transactions, amounts, balances due | [a850] | Y (P under GAAP; M via K404 for persons) | no | Org/Person → Filer | RELATED_PARTY_OF | S |

## 3. Resulting relation schema

| Relation | Domain → range | Required qualifiers (in quote) | Generating rows | vs. hypothesis |
|---|---|---|---|---|
| `CUSTOMER_OF` | Company → Company(filer) | kind (commercial/government), revenue share if stated | K101c1i-b, K101c1iv, K601b10, 8K-1.01, A275, A280, A205-4A | keep |
| `SUPPLIER_OF` | Company → Company(filer) | what is supplied | K101c1iiiA, K601b10, 8K-1.01, A275, A440, A205-4A | keep |
| `COMPETES_WITH` | Company ↔ Company | market if stated | K101c1ii only, naming P | keep; yield purely voluntary |
| `ACQUIRED` | Company → Company/Segment/Product | date, amount, seller, status (pending/completed) | K101a, K601b2, 8K-1.01, 8K-2.01, 8K-9.01, SX3-05, A805 | keep (L1-part for tagged acquirees) |
| `DIVESTED` | Company → Company/Segment/Product | date, amount, buyer | K101a, K601b2, 8K-2.01, A205-20 | keep |
| `SUBSIDIARY_OF` | Company → Company | jurisdiction, kind (vie) | K601b21, A810 | keep; best source is deterministic EX-21 parse (L1-cand), LLM only for text mentions |
| `LENDER_TO` | Company → Company | facility, amount, status (active/default/accelerated) | 8K-1.01, 8K-2.03a, 8K-2.04, K303, K601b10, F10Q-II3, A275, A470 | keep; no rule requires naming the lender except 1.01 "identity of the parties" |
| `OFFICER_OF` | Person → Company | title, start/end, status (current/past) | K401ab, K401e1, K402, K407e4, K408a, F10K-GI-D, 8K-5.02b/c | keep; range widened to any Company (prior employers) |
| `DIRECTOR_OF` | Person → Company | start/end, committee, independent | K401ab, K401e2, K407, K408a, F10K-GI-D, 8K-5.02b/d, 8K-5.07 | keep; range any Company |
| `OFFERS` | Company → Product | – | K101c1i-a | keep (L1-part) |
| `OPERATES_IN` | Company → Geography | kind (property/operations/reserves) | K102, K1200, K1300, A275 | keep; **drop the Segment range**: filer segments are L1 `HAS_SEGMENT` |
| `PARTY_TO` | Company/Person → Agreement/LegalCase | role (party, plaintiff, defendant, trustee, underwriter…), kind, status | K101c1iiiB, K103*, K202b10, K601b4, K601b10, K701, 8K-1.01/1.02/1.03, 8K-5.02d, A450, A808 | keep |
| `EXPOSED_TO` | Company → RiskCategory | taxonomy code | K105, K101c2i, K106b, K305, 8K-1.05 | keep |
| `RELATED_PARTY_OF` | Person/Company → Company(filer) | basis (director, officer, family, >5% holder, investee), transaction, amount | K404a, SX4-08k, A850, 8K-5.02c/d | **add (confirmed)**: K404(a)(1) requires the name; A850 alone does not |
| `GUARANTEES` | Company → Agreement/Company | obligation, max amount | SX13-01, K601b22, A460, 8K-2.03b, K303 | **add (confirmed, with caveat)**: naming is mandatory only for subsidiary guarantors of the filer's own securities (SX13-01, Ex. 22), mostly intra-group; ASC 460 does not require naming the guaranteed party |
| `INVESTS_IN` | Company/Person → Company | kind (equity_method, beneficial_owner, control, vie, private_placement), % | A323, SX3-09, K403, 8K-5.01, K701, A810, K303 | **add (confirmed, widened)**: also holds >5% owners of the filer (K403, 5.01); L1 already has it for tagged investees |
| `FAMILY_OF` | Person ↔ Person | relationship | K401d, 8K-5.02c | derived; see O2 |
| `REGULATED_BY` | Company → Company(gov. body) | kind (rule, license, investigation, designation) | K101c2i, K103a, K103c3 | **add (probe 2026-12-08, O4)**: regulators named as acting on the filer were the largest real gap in the OTHER sample |
| ~~`PARTNER_OF`~~ | – | – | none | **drop (confirmed)**: no requirement has "partner" as its own role; JV = `INVESTS_IN` (A323), alliance/license/collaboration = `PARTY_TO` Agreement with `kind` (K101c1iiiB, K601b10, A808) |
| ~~`AUDITED_BY`~~ | Company → Company | – | K304, K308, F10K-14, 8K-4.01, DEI-aud | **layer 1 (confirmed)**: DEI auditor tags exist; not built in L1 yet (L1-cand) |

Not kept (other end found only outside the corpus): peer issuers (K201e, K402b2xiv) and compensation consultants (K407e3iii): proxy / annual report to holders only.

**Proxy caveat.** S-K 401–404 and 407 feed 10-K Part III, which General Instruction G(3) lets filers incorporate from the DEF 14A (not in the corpus). What remains extractable from 10-K/10-Q/8-K text: officers (Part I "executive officers" section, allowed by G(3)), directors (10-K signature page, majority of the board; 8-K 5.02/5.07), 10b5-1 adopters (K408a, every 10-Q/10-K), and related-party and family facts for *new* officers and directors (8-K 5.02(c)/(d) require 404(a)). Lost: >5% holders (K403), the full related-party list (K404), NEO compensation (K402), unless a filer includes Part III. So `INVESTS_IN` kind=beneficial_owner and `RELATED_PARTY_OF` will have low recall from this corpus.

## 4. Node types (ranges of kept relations)

| Node | From | Notes |
|---|---|---|
| Company | all Company-ranged relations | Any organization: issuers, private firms, government agencies (K101c1iv, K103c3), banks/trustees, funds (K403), audit firms (L1). CIK when public. Consider renaming to `Organization` (O1) |
| Person | OFFICER_OF, DIRECTOR_OF, RELATED_PARTY_OF, INVESTS_IN, FAMILY_OF, PARTY_TO | |
| Product | OFFERS, ACQUIRED, DIVESTED | |
| Geography | OPERATES_IN | shared with L1 `geo:*` IDs |
| RiskCategory | EXPOSED_TO | taxonomy node, not an entity |
| Agreement | PARTY_TO, GUARANTEES | kinds: credit, indenture, supply, license, merger, collaboration, cooperation, employment |
| LegalCase | PARTY_TO | court, date (K103a) as attributes |
| Segment | ACQUIRED/DIVESTED range only | IDs from L1 members; layer 2 never creates Segment nodes |

## 5. Open questions / uncertain rows

- **O1** Government bodies as customers (K101c1iv) and litigants (K103c3): keep them as `Company`, or add an `Organization` super-type? No requirement needs a separate type, so the merge rule says one type.
- **O2** `FAMILY_OF` (K401d) is required to be stated, but almost always as "no family relationships". Keep it (requirement-forced) or drop it as near-zero yield? Decide from the pilot counts.
- **O3** Multiemployer plans (A715-80) are named by rule (legal name + EIN): they would need a new node type (`BenefitPlan`) with `PARTY_TO`-style participation. Low RAG value; proposal: exclude and record as a deliberate gap. ASC paragraph number not verified (secondary sources only).
- **O4** Regulators (FDA, FERC, FCC…) are named often but no row *requires* a filer–regulator link (K101c2i covers laws). Candidate `REGULATED_BY`: test with the OTHER rate before adding. **Resolved 2026-12-08: added.** Schema probe (303 units, 5 pilot filers): OTHER 39.9% with the first mapping prompt, 15.7% once relations in either direction and layer-1 facts were mapped; reading all 97 OTHER rows by hand, ~35 were schema relations mislabelled, ~45 not entity relations, ~12 real gaps: regulators acting on the filer (~8: U.S. government export licences, European Commission DMA designation) and strategic partners (~4, kept out: PARTNER_OF stays dropped).
- **O5** Auditor changes (8-K 4.01) give former and new auditor names in text; DEI gives only the current auditor per 10-K. Is the history worth a layer 2 extraction, or does the per-year DEI series suffice?
- **O6** Rows marked `U` (A440, A470, A606, A740, A808, A815): codification text not fetched; naming status from general knowledge. A808 is the main one: if it requires naming partners, it would still map to `PARTY_TO`, not `PARTNER_OF`.
- **O7** Rows marked `S` rest on Big-4 summaries (Deloitte DART pages render with JS and could not be fetched; PwC Viewpoint pages were). A850 naming: no fetched source says ASC 850 requires names; names come from K404.
- **O8** `DEI SecurityExchangeName` (K201a, 8K-3.01) not verified against the DEI taxonomy here.
- **O9** S-K 101(c) no longer has an explicit "name the 10% customer" clause; the 2020 release (33-10825) folded the former (c)(1)(vii) into (c)(1)(i). The exact former wording was not checked.
- **O10** EX-21 and EX-22 tables are in Bronze/Silver `documents` but not parsed into blocks: `SUBSIDIARY_OF` and subsidiary `GUARANTEES` should come from a deterministic Silver stage (L1-cand), not the LLM pipeline.

## References

[k101]: https://www.ecfr.gov/current/title-17/chapter-II/part-229/section-229.101
[k102]: https://www.ecfr.gov/current/title-17/chapter-II/part-229/section-229.102
[k103]: https://www.ecfr.gov/current/title-17/chapter-II/part-229/section-229.103
[k104]: https://www.ecfr.gov/current/title-17/chapter-II/part-229/section-229.104
[k105]: https://www.ecfr.gov/current/title-17/chapter-II/part-229/section-229.105
[k106]: https://www.ecfr.gov/current/title-17/chapter-II/part-229/section-229.106
[k201]: https://www.ecfr.gov/current/title-17/chapter-II/part-229/section-229.201
[k202]: https://www.ecfr.gov/current/title-17/chapter-II/part-229/section-229.202
[k303]: https://www.ecfr.gov/current/title-17/chapter-II/part-229/section-229.303
[k304]: https://www.ecfr.gov/current/title-17/chapter-II/part-229/section-229.304
[k305]: https://www.ecfr.gov/current/title-17/chapter-II/part-229/section-229.305
[k308]: https://www.ecfr.gov/current/title-17/chapter-II/part-229/section-229.308
[k401]: https://www.ecfr.gov/current/title-17/chapter-II/part-229/section-229.401
[k402]: https://www.ecfr.gov/current/title-17/chapter-II/part-229/section-229.402
[k403]: https://www.ecfr.gov/current/title-17/chapter-II/part-229/section-229.403
[k404]: https://www.ecfr.gov/current/title-17/chapter-II/part-229/section-229.404
[k405]: https://www.ecfr.gov/current/title-17/chapter-II/part-229/section-229.405
[k406]: https://www.ecfr.gov/current/title-17/chapter-II/part-229/section-229.406
[k407]: https://www.ecfr.gov/current/title-17/chapter-II/part-229/section-229.407
[k408]: https://www.ecfr.gov/current/title-17/chapter-II/part-229/section-229.408
[k601]: https://www.ecfr.gov/current/title-17/chapter-II/part-229/section-229.601
[k701]: https://www.ecfr.gov/current/title-17/chapter-II/part-229/section-229.701
[k1100]: https://www.ecfr.gov/current/title-17/chapter-II/part-229/section-229.1100
[k1201]: https://www.ecfr.gov/current/title-17/chapter-II/part-229/section-229.1201
[k1304]: https://www.ecfr.gov/current/title-17/chapter-II/part-229/section-229.1304
[k1401]: https://www.ecfr.gov/current/title-17/chapter-II/part-229/section-229.1401
[sx305]: https://www.ecfr.gov/current/title-17/chapter-II/part-210/section-210.3-05
[sx309]: https://www.ecfr.gov/current/title-17/chapter-II/part-210/section-210.3-09
[sx408]: https://www.ecfr.gov/current/title-17/chapter-II/part-210/section-210.4-08
[sx1301]: https://www.ecfr.gov/current/title-17/chapter-II/part-210/section-210.13-01
[f8k]: https://www.sec.gov/files/form8-k.pdf
[f10k]: https://www.sec.gov/files/form10-k.pdf
[f10q]: https://www.sec.gov/files/form10-q.pdf
[dei]: https://www.sec.gov/structureddata/announcement/010722-taxonomy-compatibility
[a205]: https://dart.deloitte.com/USDART/home/codification/presentation/asc205-20/roadmap-disposals-long-lived-assets-discontinued-operations/chapter-7-presentation-disclosure-requirements-for/7-6-disclosures-that-apply-all
[a275]: https://viewpoint.pwc.com/dt/us/en/pwc/accounting_guides/financial_statement_/financial_statement___18_US/chapter_24_risks_and_US/243_disclosure_US.html
[a280]: https://dart.deloitte.com/USDART/home/codification/presentation/asc280-10/roadmap-segment-reporting/chapter-5-entity-wide-disclosures/5-7-information-about-major-customers
[a323]: https://dart.deloitte.com/USDART/home/codification/assets/32x/asc323-10/roadmap-equity-method-investments-jv/chapter-6-presentation-disclosure/6-3-disclosures
[a450]: https://dart.deloitte.com/USDART/home/codification/liabilities/asc450-10/deloitte-s-roadmap-contingencies-loss-recoveries/chapter-2-loss-contingencies-commitments/2-8-disclosures
[a460]: https://viewpoint.pwc.com/dt/us/en/pwc/accounting_guides/financial_statement_/financial_statement___18_US/chapter_23_commitmen_US/236_guarantees_US.html
[a715]: https://www.journalofaccountancy.com/news/2011/sep/20114606/
[a805]: https://dart.deloitte.com/USDART/home/codification/broad-transactions/asc805-10/roadmap-business-combinations/chapter-7-disclosure/7-2-general-information-be-disclosed
[a808]: https://dart.deloitte.com/USDART/tree/vsid/490080
[a810]: https://dart.deloitte.com/USDART/home/codification/broad-transactions/asc810-10/roadmap-consolidation/chapter-11-presentation-disclosures/11-2-disclosures-for-vies
[a842]: https://dart.deloitte.com/USDART/home/codification/broad-transactions/asc842-10/roadmap-leasing/chapter-15-disclosure/15-2-lessee-disclosure-requirements
[a850]: https://dart.deloitte.com/USDART/home/codification/broad-transactions/asc850

FASB ASC primary text: https://asc.fasb.org (free basic view needs an account; not fetched).
